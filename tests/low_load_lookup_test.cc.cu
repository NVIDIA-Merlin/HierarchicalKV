/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "merlin_hashtable.cuh"

namespace {
using nv::merlin::EvictStrategy;
using nv::merlin::HashTableOptions;
constexpr size_t kLargeCapacity = size_t{1} << 27;
constexpr float kCanary = -7.5f;
template <class K = uint64_t, int Strategy = EvictStrategy::kLru,
          class S = uint64_t>
using Table = nv::merlin::HashTable<K, float, S, Strategy>;

unsigned InputSeed() {
  const char* value = std::getenv("HKV_TEST_SEED");
  if (value) {
    char* end = nullptr;
    auto seed = std::strtoul(value, &end, 10);
    if (*value == 0 || *end || seed == 0 || seed > UINT32_MAX)
      throw std::invalid_argument("HKV_TEST_SEED must be a nonzero uint32");
    return static_cast<unsigned>(seed);
  }
  unsigned seed = ::testing::GTEST_FLAG(random_seed);
  return seed ? seed : 42;
}
uint32_t Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
float FromBits(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
bool SameValues(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (Bits(a[i]) != Bits(b[i])) return false;
  return true;
}

template <class T>
struct DeviceBuffer {
  T* p = nullptr;
  explicit DeviceBuffer(size_t n) {
    if (n) CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  }
  ~DeviceBuffer() {
    if (p) CUDA_CHECK(cudaFree(p));
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct CacheState {
  cudaStreamAttrValue window{};
  size_t budget = 0;
  CacheState() {
    CUDA_CHECK(cudaStreamGetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                      &window));
    CUDA_CHECK(cudaDeviceGetLimit(&budget, cudaLimitPersistingL2CacheSize));
  }
  void ExpectUnchanged() const {
    CacheState current;
    EXPECT_EQ(current.budget, budget);
    EXPECT_EQ(current.window.accessPolicyWindow.base_ptr,
              window.accessPolicyWindow.base_ptr);
    EXPECT_EQ(current.window.accessPolicyWindow.num_bytes,
              window.accessPolicyWindow.num_bytes);
    EXPECT_EQ(current.window.accessPolicyWindow.hitRatio,
              window.accessPolicyWindow.hitRatio);
    EXPECT_EQ(current.window.accessPolicyWindow.hitProp,
              window.accessPolicyWindow.hitProp);
    EXPECT_EQ(current.window.accessPolicyWindow.missProp,
              window.accessPolicyWindow.missProp);
  }
};
struct RestoreWindow {
  cudaStreamAttrValue saved{};
  explicit RestoreWindow(const cudaStreamAttrValue* target = nullptr) {
    if (target)
      saved = *target;
    else
      CUDA_CHECK(cudaStreamGetAttribute(
          0, cudaStreamAttributeAccessPolicyWindow, &saved));
  }
  ~RestoreWindow() {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                      &saved));
  }
};

HashTableOptions Options(size_t cap = 4096, size_t dim = 32) {
  HashTableOptions o;
  o.init_capacity = o.max_capacity = cap;
  o.dim = dim;
  o.max_hbm_for_vectors = cap * dim * sizeof(float);
  o.optimize_low_load_find = true;
  o.optimize_low_load_metadata = true;
  o.api_lock = true;
  // Correctness does not depend on the metadata allocation grouping.
  o.num_of_buckets_per_alloc = cap == kLargeCapacity ? 128 : 1;
  return o;
}
struct MetadataContext {
  std::unique_ptr<CacheState> saved;
  bool supported = false;
  bool ready = false;
  bool owned = false;
  explicit MetadataContext(size_t required_free = size_t{20} << 30) {
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 11 ||    \
     (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
    int device = 0;
    cudaDeviceProp prop{};
    size_t free = 0, total = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    constexpr size_t bytes = size_t{1} << 23;
    supported = prop.major >= 8 &&
                size_t(prop.persistingL2CacheMaxSize) >= bytes &&
                size_t(prop.accessPolicyMaxWindowSize) >= bytes;
    if (!supported || free < required_free) return;
    saved = std::make_unique<CacheState>();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                                  std::max(saved->budget, bytes)));
    owned = true;
    cudaStreamAttrValue empty{};
    try {
      CUDA_CHECK(cudaStreamSetAttribute(
          0, cudaStreamAttributeAccessPolicyWindow, &empty));
    } catch (...) {
      cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                             &saved->window);
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, saved->budget);
      owned = false;
      throw;
    }
    ready = true;
#endif
  }
  ~MetadataContext() {
    if (!owned) return;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                      &saved->window));
    CUDA_CHECK(
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, saved->budget));
  }
};

template <class K, class S = uint64_t>
struct Row {
  std::vector<float> values;
  S score;
};
template <class K, class S = uint64_t>
using Expected = std::unordered_map<K, Row<K, S>>;
template <class K>
std::vector<float> Values(K key, size_t dim, int generation) {
  uint64_t bits = static_cast<uint64_t>(key);
  std::vector<float> out(dim);
  for (size_t j = 0; j < dim; ++j) {
    if (j < 4)
      out[j] = float((bits >> (j * 16)) & 65535);
    else if (j == 4)
      out[j] = float(generation);
    else if (j == 5)
      out[j] = float(InputSeed());
    else {
      constexpr std::array<uint32_t, 16> patterns{
          {0, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc00001u, 0xffc12345u,
           1, 0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
           0x3f800000u, 0xbf800000u, 0x7f7fffffu, 0xff7fffffu}};
      out[j] = FromBits(
          patterns[(j - 6 + generation + InputSeed()) % patterns.size()]);
    }
  }
  return out;
}
template <class S, class K>
S Score(K key, int generation) {
  const uint64_t bits = uint64_t(key);
  switch (bits & 3) {
    case 0:
      return 0;
    case 1:
      return std::numeric_limits<S>::max();
    case 2:
      return (S{1} << (sizeof(S) * 8 - 1)) | S(generation * 257 + 17);
    default:
      return S(bits ^ (uint64_t(generation) << 40));
  }
}
template <class HT>
struct PreparedPut {
  using K = typename HT::key_type;
  using S = typename HT::score_type;
  size_t n;
  DeviceBuffer<K> dk;
  DeviceBuffer<float> dv;
  DeviceBuffer<S> ds;
  PreparedPut(const std::vector<K>& keys, const std::vector<Row<K, S>>& rows,
              size_t dim)
      : n(keys.size()), dk(n), dv(n * dim), ds(n) {
    if (rows.size() != n) throw std::invalid_argument("row count");
    std::vector<float> values;
    std::vector<S> scores;
    uint64_t signature = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
      if (rows[i].values.size() != dim)
        throw std::invalid_argument("row width");
      signature = (signature ^ uint64_t(keys[i])) * 1099511628211ull;
      signature = (signature ^ uint64_t(rows[i].score)) * 1099511628211ull;
      for (float v : rows[i].values)
        signature = (signature ^ Bits(v)) * 1099511628211ull;
      values.insert(values.end(), rows[i].values.begin(), rows[i].values.end());
      scores.push_back(rows[i].score);
    }
    std::printf("INPUT seed=%u n=%zu signature=%llu\n", InputSeed(), n,
                (unsigned long long)signature);
    CUDA_CHECK(
        cudaMemcpy(dk.p, keys.data(), n * sizeof(K), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, values.data(), values.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(ds.p, scores.data(), n * sizeof(S), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void Run(HT& t, bool unique = true, cudaStream_t stream = 0) {
    const S* score = (HT::evict_strategy == EvictStrategy::kCustomized ||
                      HT::evict_strategy == EvictStrategy::kLfu)
                         ? ds.p
                         : nullptr;
    t.insert_or_assign(n, dk.p, dv.p, score, stream, unique);
  }
};
template <class HT>
void Put(HT& t, const std::vector<typename HT::key_type>& keys, size_t dim,
         int generation,
         Expected<typename HT::key_type, typename HT::score_type>& expected,
         bool unique = true) {
  using K = typename HT::key_type;
  using S = typename HT::score_type;
  std::vector<Row<K, S>> rows;
  for (K key : keys) {
    Row<K, S> row{Values(key, dim, generation), Score<S>(key, generation)};
    rows.push_back(row);
    expected[key] = row;
  }
  PreparedPut<HT> batch(keys, rows, dim);
  batch.Run(t, unique);
  CUDA_CHECK(cudaDeviceSynchronize());
}
template <class HT>
void Erase(HT& t, const std::vector<typename HT::key_type>& keys,
           Expected<typename HT::key_type, typename HT::score_type>& expected) {
  using K = typename HT::key_type;
  DeviceBuffer<K> dk(keys.size());
  CUDA_CHECK(cudaMemcpy(dk.p, keys.data(), keys.size() * sizeof(K),
                        cudaMemcpyHostToDevice));
  t.erase(keys.size(), dk.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (K key : keys) expected.erase(key);
}

template <class HT>
struct PreparedLookup {
  using K = typename HT::key_type;
  using S = typename HT::score_type;
  const std::vector<K> keys;
  size_t n, dim, offset;
  DeviceBuffer<K> dk;
  DeviceBuffer<float> dv;
  DeviceBuffer<bool> df;
  DeviceBuffer<S> ds;
  std::vector<float> values;
  std::vector<unsigned char> flags;
  std::vector<S> scores;
  PreparedLookup(const std::vector<K>& input, size_t width,
                 size_t displacement = 0)
      : keys(input),
        n(keys.size()),
        dim(width),
        offset(displacement),
        dk(n),
        dv(n * dim + offset),
        df(n),
        ds(n),
        values(n * dim + offset, kCanary),
        flags(n, 1),
        scores(n, std::numeric_limits<S>::max()) {
    CUDA_CHECK(
        cudaMemcpy(dk.p, keys.data(), n * sizeof(K), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.p, values.data(), values.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(df.p, flags.data(), n, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(ds.p, scores.data(), n * sizeof(S), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void Run(HT& t, bool check_scores, cudaStream_t stream = 0) {
    t.find(n, dk.p, dv.p + offset, df.p, check_scores ? ds.p : nullptr, stream);
  }
  void Download(cudaStream_t stream = 0) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(values.data(), dv.p, values.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(flags.data(), df.p, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(scores.data(), ds.p, n * sizeof(S), cudaMemcpyDeviceToHost));
  }
  ::testing::AssertionResult Verify(const Expected<K, S>& expected,
                                    bool check_scores) const {
    for (size_t j = 0; j < offset; ++j)
      if (Bits(values[j]) != Bits(kCanary))
        return ::testing::AssertionFailure()
               << "unaligned output prefix overwritten";
    for (size_t i = 0; i < n; ++i) {
      auto at = expected.find(keys[i]);
      bool found = at != expected.end();
      if (bool(flags[i]) != found)
        return ::testing::AssertionFailure() << "mask i=" << i;
      for (size_t j = 0; j < dim; ++j) {
        float want = found ? at->second.values[j] : kCanary;
        if (Bits(values[offset + i * dim + j]) != Bits(want))
          return ::testing::AssertionFailure()
                 << "value bits i=" << i << " dim=" << j;
      }
      S want = found && check_scores ? at->second.score
                                     : std::numeric_limits<S>::max();
      if (scores[i] != want)
        return ::testing::AssertionFailure() << "score i=" << i;
    }
    return ::testing::AssertionSuccess();
  }
};
template <class HT>
::testing::AssertionResult Check(
    HT& t, const std::vector<typename HT::key_type>& keys, size_t dim,
    const Expected<typename HT::key_type, typename HT::score_type>& expected,
    size_t offset = 0, cudaStream_t stream = 0, bool check_scores = false) {
  if (keys.empty()) {
    t.find(0, nullptr, static_cast<float*>(nullptr),
           static_cast<bool*>(nullptr), nullptr, stream);
    return ::testing::AssertionSuccess();
  }
  PreparedLookup<HT> batch(keys, dim, offset);
  batch.Run(t, check_scores, stream);
  batch.Download(stream);
  return batch.Verify(expected, check_scores);
}
std::vector<uint64_t> Keys(size_t n) {
  std::mt19937_64 rng(InputSeed() ^ uint64_t(n));
  std::vector<uint64_t> v;
  std::unordered_set<uint64_t> seen;
  while (v.size() < n) {
    uint64_t key = rng() & ((uint64_t{1} << 62) - 1);
    if (seen.insert(key).second) v.push_back(key);
  }
  return v;
}
std::vector<uint64_t> Queries(size_t n, const std::vector<uint64_t>& resident) {
  std::vector<uint64_t> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = i % 4 == 3 ? (uint64_t{0xd1} << 56) + i
                      : resident[(i * 37) % resident.size()];
  return v;
}
template <class HT>
void ExpectUniqueExport(
    HT& t, size_t capacity, size_t dim,
    const Expected<uint64_t, typename HT::score_type>& expected) {
  using S = typename HT::score_type;
  constexpr size_t chunk = size_t{1} << 20;
  DeviceBuffer<uint64_t> dk(chunk);
  DeviceBuffer<float> dv(chunk * dim);
  DeviceBuffer<S> ds(chunk);
  std::unordered_set<uint64_t> seen;
  for (size_t off = 0; off < capacity; off += chunk) {
    size_t n = t.export_batch(std::min(chunk, capacity - off), off, dk.p, dv.p,
                              ds.p, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_LE(n, chunk);
    std::vector<uint64_t> keys(n);
    std::vector<float> values(n * dim);
    std::vector<S> scores(n);
    CUDA_CHECK(cudaMemcpy(keys.data(), dk.p, n * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(values.data(), dv.p, n * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(scores.data(), ds.p, n * sizeof(S), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
      ASSERT_TRUE(seen.insert(keys[i]).second)
          << "duplicate resident " << keys[i];
      auto at = expected.find(keys[i]);
      ASSERT_NE(at, expected.end());
      for (size_t j = 0; j < dim; ++j)
        ASSERT_EQ(Bits(values[i * dim + j]), Bits(at->second.values[j]));
      if constexpr (HT::evict_strategy == EvictStrategy::kCustomized)
        ASSERT_EQ(scores[i], at->second.score);
    }
  }
  EXPECT_EQ(seen.size(), expected.size());
  EXPECT_EQ(t.size(0), expected.size());
}

bool DefaultCollisionHash() { return HKV_HASH_VARIANT == HKV_HASH_MURMUR3; }
// Construct inputs for the existing noncryptographic Murmur3 mixer, rather
// than searching millions of unrelated buckets. Verify every host round trip.
uint64_t InverseOdd(uint64_t multiplier) {
  uint64_t result = 1;
  for (int i = 0; i < 6; ++i) result *= 2 - multiplier * result;
  return result;
}
uint64_t KeyForHash(uint64_t hash) {
  uint64_t value = hash ^ (hash >> 33);
  value *= InverseOdd(UINT64_C(0xc4ceb9fe1a85ec53));
  value ^= value >> 33;
  value *= InverseOdd(UINT64_C(0xff51afd7ed558ccd));
  value ^= value >> 33;
  if (nv::merlin::Murmur3HashHost(value) != hash)
    throw std::logic_error(
        "collision fixture requires the default Murmur3 hash");
  return value;
}
std::vector<uint64_t> CollisionKeys(size_t n, size_t buckets, size_t bucket) {
  if (!DefaultCollisionHash() || !buckets || (buckets & (buckets - 1)) ||
      bucket >= buckets)
    throw std::invalid_argument("unsupported collision fixture geometry/hash");
  unsigned shift = 7;
  for (size_t x = buckets; x > 1; x >>= 1) ++shift;
  std::vector<uint64_t> keys;
  for (uint64_t nonce = uint64_t(InputSeed()) * UINT64_C(0x9e3779b9);
       keys.size() < n; ++nonce) {
    uint64_t hash = (nonce << shift) | (uint64_t(bucket) << 7) | 124;
    uint64_t key = KeyForHash(hash);
    if (key >= nv::merlin::DEFAULT_RESERVED_KEY_MASK) continue;
    keys.push_back(key);
  }
  return keys;
}
template <class K, class S>
using Legal = std::unordered_map<K, std::vector<Row<K, S>>>;
template <class K, class S>
bool IsLegal(const Legal<K, S>& allowed, K key, const Row<K, S>& row) {
  auto it = allowed.find(key);
  if (it == allowed.end()) return false;
  for (const auto& version : it->second)
    if (row.score == version.score && SameValues(row.values, version.values))
      return true;
  return false;
}
template <class HT>
Expected<typename HT::key_type, typename HT::score_type> Region(HT& t,
                                                                size_t offset,
                                                                size_t slots,
                                                                size_t dim) {
  using K = typename HT::key_type;
  using S = typename HT::score_type;
  DeviceBuffer<K> dk(slots);
  DeviceBuffer<float> dv(slots * dim);
  DeviceBuffer<S> ds(slots);
  size_t n = t.export_batch(slots, offset, dk.p, dv.p, ds.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (n > slots) throw std::logic_error("export count exceeds region");
  std::vector<K> keys(n);
  std::vector<float> values(n * dim);
  std::vector<S> scores(n);
  CUDA_CHECK(
      cudaMemcpy(keys.data(), dk.p, n * sizeof(K), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(values.data(), dv.p, n * dim * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(scores.data(), ds.p, n * sizeof(S), cudaMemcpyDeviceToHost));
  Expected<K, S> result;
  for (size_t i = 0; i < n; ++i) {
    Row<K, S> row{std::vector<float>(values.begin() + i * dim,
                                     values.begin() + (i + 1) * dim),
                  scores[i]};
    if (!result.emplace(keys[i], row).second)
      throw std::logic_error("duplicate exported resident key");
  }
  return result;
}
template <class K, class S>
void ExpectSameState(const Expected<K, S>& a, const Expected<K, S>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (const auto& entry : a) {
    auto it = b.find(entry.first);
    ASSERT_NE(it, b.end());
    ASSERT_EQ(entry.second.score, it->second.score);
    ASSERT_TRUE(SameValues(entry.second.values, it->second.values));
  }
}
template <class HT>
void Pressure(HT& t) {
  using K = typename HT::key_type;
  using S = typename HT::score_type;
  static_assert(HT::evict_strategy == EvictStrategy::kCustomized,
                "exact submitted score oracle");
  if (!DefaultCollisionHash())
    GTEST_SKIP() << "constructed collision input requires default Murmur3; not "
                    "qualified for this hash variant";
  ASSERT_EQ(t.size(0), 0u);
  const size_t target = t.bucket_count() - 1 -
                        InputSeed() % std::min<size_t>(17, t.bucket_count());
  auto keys = CollisionKeys(130, t.bucket_count(), target);
  for (K key : keys) {
    const auto hash = nv::merlin::Murmur3HashHost(key);
    ASSERT_EQ((hash >> 7) % t.bucket_count(), target);
    ASSERT_EQ(hash & 124, 124u);
  }
  const S base = S{1} << (sizeof(S) * 8 - 16);
  std::vector<K> initial(keys.begin(), keys.begin() + 128);
  std::vector<Row<K, S>> rows;
  Expected<K, S> expected;
  Legal<K, S> allowed;
  for (size_t i = 0; i < initial.size(); ++i) {
    Row<K, S> row{Values(initial[i], 32, 1), S(base + i)};
    rows.push_back(row);
    expected[initial[i]] = row;
    allowed[initial[i]].push_back(row);
  }
  PreparedPut<HT> fill(initial, rows, 32);
  fill.Run(t);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(t.size(0), 128u);
  auto before = Region(t, target * 128, 128, 32);
  ASSERT_EQ(before.size(), 128u);
  ExpectSameState(expected, before);
  // Every slot is occupied and every probe starts at 124: these queries must
  // include the wrapped and final stride, not merely likely collisions.
  std::vector<K> query = initial;
  query.insert(
      query.end(),
      {keys[128], keys[129], initial[0], initial[0],
       K(nv::merlin::DEFAULT_EMPTY_KEY), K(nv::merlin::DEFAULT_RECLAIM_KEY),
       K(nv::merlin::DEFAULT_LOCKED_KEY),
       K(nv::merlin::DEFAULT_RESERVED_KEY_MASK), initial[1]});
  for (size_t offset : {size_t{0}, size_t{1}})
    ASSERT_TRUE(Check(t, query, 32, before, offset, 0, true));
  ASSERT_TRUE(Check(t,
                    std::vector<K>{K(nv::merlin::DEFAULT_EMPTY_KEY),
                                   K(nv::merlin::DEFAULT_RECLAIM_KEY),
                                   K(nv::merlin::DEFAULT_LOCKED_KEY)},
                    32, before, 1, 0, true));
  PreparedPut<HT> refused({keys[128]},
                          {{Values(keys[128], 32, 2), S(base - 1)}}, 32);
  refused.Run(t, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  ExpectSameState(before, Region(t, target * 128, 128, 32));
  ASSERT_EQ(t.size(0), 128u);
  std::vector<K> contenders;
  std::vector<Row<K, S>> versions;
  allowed.clear();
  for (int generation : {2, 3}) {
    for (size_t i = 0; i < 129; ++i) {
      Row<K, S> row{Values(keys[i], 32, generation),
                    S(base + generation * 1024 + i)};
      contenders.push_back(keys[i]);
      versions.push_back(row);
      allowed[keys[i]].push_back(row);
    }
  }
  ASSERT_TRUE(IsLegal(allowed, contenders[0], versions[0]));
  ASSERT_TRUE(IsLegal(allowed, contenders[1], versions[1]));
  ASSERT_FALSE(IsLegal(allowed, contenders[0], versions[1]));
  PreparedPut<HT> competition(contenders, versions, 32);
  competition.Run(t, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  auto after = Region(t, target * 128, 128, 32);
  ASSERT_EQ(after.size(), 128u);
  ASSERT_EQ(t.size(0), 128u);
  for (const auto& entry : after)
    ASSERT_TRUE(IsLegal(allowed, entry.first, entry.second));
  ASSERT_TRUE(Check(t, query, 32, after, 1, 0, true));
}

template <class HT>
::testing::AssertionResult VerifyLegal(
    const PreparedLookup<HT>& batch,
    const Legal<typename HT::key_type, typename HT::score_type>& allowed) {
  using S = typename HT::score_type;
  for (size_t j = 0; j < batch.offset; ++j)
    if (Bits(batch.values[j]) != Bits(kCanary))
      return ::testing::AssertionFailure() << "prefix";
  for (size_t i = 0; i < batch.n; ++i) {
    auto it = allowed.find(batch.keys[i]);
    if (it == allowed.end()) {
      if (batch.flags[i] || batch.scores[i] != std::numeric_limits<S>::max())
        return ::testing::AssertionFailure() << "missing key mask/score";
      for (size_t j = 0; j < batch.dim; ++j)
        if (Bits(batch.values[batch.offset + i * batch.dim + j]) !=
            Bits(kCanary))
          return ::testing::AssertionFailure() << "missing row overwritten";
      continue;
    }
    if (!batch.flags[i])
      return ::testing::AssertionFailure() << "resident missed";
    bool legal = false;
    for (const auto& row : it->second) {
      bool match = batch.scores[i] == row.score;
      for (size_t j = 0; j < batch.dim; ++j)
        match &= Bits(batch.values[batch.offset + i * batch.dim + j]) ==
                 Bits(row.values[j]);
      legal |= match;
    }
    if (!legal)
      return ::testing::AssertionFailure()
             << "non-submitted key/score/vector tuple";
  }
  return ::testing::AssertionSuccess();
}
template <class HT>
void WriterOverlap(HT& t, const std::vector<uint64_t>& keys,
                   Expected<uint64_t>& expected) {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  Legal<uint64_t, uint64_t> legal;
  for (const auto& entry : expected) legal[entry.first].push_back(entry.second);
  std::array<std::unique_ptr<PreparedPut<HT>>, 4> writes;
  for (size_t round = 0; round < writes.size(); ++round) {
    std::vector<Row<uint64_t>> rows;
    for (size_t i = 0; i < keys.size(); ++i) {
      Row<uint64_t> row{Values(keys[i], 32, int(round) + 10),
                        (uint64_t{1} << 48) + (round + 1) * 65536 + i};
      rows.push_back(row);
      legal[keys[i]].push_back(row);
      if (round + 1 == writes.size()) expected[keys[i]] = row;
    }
    writes[round] = std::make_unique<PreparedPut<HT>>(keys, rows, 32);
  }
  PreparedLookup<HT> lookup(Queries(4099, keys), 32, 1);
  std::atomic<int> ready{0}, issued{0}, completed{0};
  std::atomic<bool> start{false}, failed{false};
  std::mutex error_mutex;
  std::string error;
  auto fail = [&](const std::exception& e) {
    {
      std::lock_guard<std::mutex> guard(error_mutex);
      error = e.what();
    }
    failed = true;
  };
  std::thread reader([&] {
    bool announced = false;
    try {
      CUDA_CHECK(cudaSetDevice(device));
      lookup.Run(t, true);
      lookup.Download();
      if (!VerifyLegal(lookup, legal))
        throw std::logic_error("warm reader tuple");
      ++ready;
      announced = true;
      while (!start && !failed) std::this_thread::yield();
      for (int round = 1; round <= 4 && !failed; ++round) {
        lookup.Run(t, true);
        issued = round;
        while (completed < round && !failed) std::this_thread::yield();
        if (failed) break;
        lookup.Download();
        if (!VerifyLegal(lookup, legal))
          throw std::logic_error("overlapping reader tuple");
      }
    } catch (const std::exception& e) {
      fail(e);
      if (!announced) ++ready;
    }
  });
  std::thread writer([&] {
    bool announced = false;
    try {
      CUDA_CHECK(cudaSetDevice(device));
      writes[0]->Run(t);
      CUDA_CHECK(cudaDeviceSynchronize());
      ++ready;
      announced = true;
      while (!start && !failed) std::this_thread::yield();
      for (int round = 1; round <= 4 && !failed; ++round) {
        while (issued < round && !failed) std::this_thread::yield();
        if (failed) break;
        writes[round - 1]->Run(t);
        completed = round;
      }
    } catch (const std::exception& e) {
      fail(e);
      if (!announced) ++ready;
    }
  });
  while (ready < 2 && !failed) std::this_thread::yield();
  start = true;
  reader.join();
  writer.join();
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_FALSE(failed) << error;
  ASSERT_EQ(issued.load(), 4);
  ASSERT_EQ(completed.load(), 4);
  // The sole writer submits all keys in four ordered batches. After its join
  // and completion, the last batch is the exact final reference for every key.
  ASSERT_EQ(t.size(0), keys.size());
  for (size_t offset : {size_t{0}, size_t{1}})
    ASSERT_TRUE(Check(t, keys, 32, expected, offset, 0, true));
  ASSERT_TRUE(Check(t, Queries(4099, keys), 32, expected, 0, 0, true));
}

template <class HT>
void ResetOverlap(HT& t, const std::vector<uint64_t>& keys,
                  const Expected<uint64_t>& expected,
                  const CacheState& original) {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  DeviceBuffer<unsigned char> replacement(4096);
  RestoreWindow restore(&original.window);
  cudaStreamAttrValue policy{};
  policy.accessPolicyWindow.base_ptr = replacement.p;
  policy.accessPolicyWindow.num_bytes = 4096;
  policy.accessPolicyWindow.hitRatio = 0.5f;
  policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  policy.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  CUDA_CHECK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                    &policy));
  CacheState caller;
  ASSERT_TRUE(t.using_low_load_metadata());
  PreparedLookup<HT> lookup(Queries(65539, keys), 32, 1);
  std::atomic<bool> ready{false}, start{false}, issued{false}, done{false},
      failed{false};
  std::atomic<size_t> polls{0};
  std::string error;
  std::thread reader([&] {
    try {
      CUDA_CHECK(cudaSetDevice(device));
      lookup.Run(t, true);
      lookup.Download();
      if (!lookup.Verify(expected, true))
        throw std::logic_error("reset warm reader");
      ready = true;
      while (!start && !failed) std::this_thread::yield();
      lookup.Run(t, true);
      issued = true;
      do {
        auto bytes = t.low_load_metadata_bytes();
        if (bytes != 0 && bytes != (size_t{1} << 23)) failed = true;
        ++polls;
        std::this_thread::yield();
      } while (!done && !failed);
      lookup.Download();
      if (!lookup.Verify(expected, true))
        throw std::logic_error("reset overlapping reader");
    } catch (const std::exception& e) {
      error = e.what();
      failed = true;
      ready = true;
    }
  });
  while (!ready && !failed) std::this_thread::yield();
  start = true;
  while (!issued && !failed) std::this_thread::yield();
  std::string reset_error;
  try {
    if (!failed) t.reset_low_load_metadata();
  } catch (const std::exception& e) {
    reset_error = e.what();
    failed = true;
  }
  done = true;
  reader.join();
  ASSERT_FALSE(failed) << error << reset_error;
  EXPECT_GT(polls.load(), 0u);
  EXPECT_FALSE(t.using_low_load_metadata());
  EXPECT_EQ(t.low_load_metadata_bytes(), 0u);
  caller.ExpectUnchanged();
  ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected, 0, 0, true));
}
template <class HT>
void PutSpecialRows(HT& t, const std::vector<uint64_t>& keys,
                    Expected<uint64_t, typename HT::score_type>& expected) {
  using S = typename HT::score_type;
  std::vector<Row<uint64_t, S>> rows;
  for (size_t i = 0; i < keys.size(); ++i) {
    S score = i % 3 == 0   ? S{0}
              : i % 3 == 1 ? std::numeric_limits<S>::max()
                           : (S{1} << (sizeof(S) * 8 - 1)) | S(17 + i);
    rows.push_back({Values(keys[i], 32, 7), score});
    expected[keys[i]] = rows.back();
  }
  PreparedPut<HT> input(keys, rows, 32);
  input.Run(t);
  CUDA_CHECK(cudaDeviceSynchronize());
}
template <class HT>
void LfuExact(HT& t) {
  static_assert(HT::evict_strategy == EvictStrategy::kLfu,
                "documented LFU increments");
  static_assert(std::is_same<typename HT::score_type, uint64_t>::value,
                "S64 LFU only");
  const uint64_t cap = std::numeric_limits<uint64_t>::max() - 1;
  auto keys = Keys(8);
  Expected<uint64_t> expected;
  std::vector<Row<uint64_t>> initial;
  for (size_t i = 0; i < keys.size(); ++i) {
    uint64_t score = i == 1 ? (uint64_t{1} << 40) + 17 : i == 2 ? cap - 5 : 7;
    initial.push_back({Values(keys[i], 32, 5), score});
    expected[keys[i]] = initial.back();
  }
  PreparedPut<HT> fill(keys, initial, 32);
  fill.Run(t);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto before = expected;
  std::array<std::unique_ptr<PreparedPut<HT>>, 2> updates;
  std::array<std::unique_ptr<PreparedLookup<HT>>, 2> warm;
  std::array<cudaStream_t, 2> streams;
  for (size_t worker = 0; worker < updates.size(); ++worker) {
    std::mt19937_64 rng(InputSeed() ^ (UINT64_C(0x4c4655) + worker));
    std::vector<uint64_t> input;
    std::vector<Row<uint64_t>> rows;
    for (size_t i = 0; i < 257; ++i) {
      uint64_t key = i % 17 == 0   ? nv::merlin::DEFAULT_EMPTY_KEY
                     : i % 19 == 0 ? (uint64_t{0xd1} << 56) + i
                                   : keys[rng() % keys.size()];
      uint64_t increment = 1 + rng() % 7;
      if (i >= 1 && i <= 3) {
        key = keys[3 - i];
        increment = i == 1 ? 7 : i;
      }
      input.push_back(key);
      rows.push_back({Values(key, 32, 5), increment});
      auto it = expected.find(key);
      if (it != expected.end()) {
        for (int repeat = 0; repeat < 4; ++repeat) {
          auto& score = it->second.score;
          score = cap - score < increment ? cap : score + increment;
        }
      }
    }
    updates[worker] = std::make_unique<PreparedPut<HT>>(input, rows, 32);
    warm[worker] = std::make_unique<PreparedLookup<HT>>(keys, 32);
    CUDA_CHECK(
        cudaStreamCreateWithFlags(&streams[worker], cudaStreamNonBlocking));
  }
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  std::atomic<int> ready{0};
  std::atomic<bool> start{false}, failed{false};
  std::mutex mutex;
  std::string error;
  auto refresh = [&](size_t worker) {
    bool announced = false;
    try {
      CUDA_CHECK(cudaSetDevice(device));
      warm[worker]->Run(t, false);
      warm[worker]->Download();
      if (!warm[worker]->Verify(before, false))
        throw std::logic_error("LFU warm lookup");
      ++ready;
      announced = true;
      while (!start && !failed) std::this_thread::yield();
      for (int repeat = 0; repeat < 4 && !failed; ++repeat)
        t.assign_scores(updates[worker]->n, updates[worker]->dk.p,
                        updates[worker]->ds.p, streams[worker], false);
      CUDA_CHECK(cudaStreamSynchronize(streams[worker]));
    } catch (const std::exception& e) {
      {
        std::lock_guard<std::mutex> guard(mutex);
        error = e.what();
      }
      failed = true;
      if (!announced) ++ready;
    }
  };
  std::thread first(refresh, 0), second(refresh, 1);
  while (ready < 2 && !failed) std::this_thread::yield();
  start = true;
  first.join();
  second.join();
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto stream : streams) CUDA_CHECK(cudaStreamDestroy(stream));
  ASSERT_FALSE(failed) << error;
  ASSERT_EQ(t.size(0), keys.size());
  for (size_t offset : {size_t{0}, size_t{1}}) {
    ASSERT_TRUE(Check(t, keys, 32, expected, offset, 0, true));
    ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected, offset, 0, true));
  }
  ASSERT_EQ(expected.at(keys[2]).score, cap);
  ASSERT_GT(expected.at(keys[1]).score, uint64_t{1} << 40);
}
}  // namespace

TEST(LowLoadLookupTest, LegacyAggregateKeepsApiLockPosition) {
  const HashTableOptions o{
      4096,   4096,  0,    128,   32,
      0.5f,   128,   1024, -1,    false,
      false,  0,     1,    false, nv::merlin::TableMode::kMemory,
      {3, 7}, {2, 5}};
  EXPECT_FALSE(o.api_lock);
  EXPECT_EQ(o.table_mode, nv::merlin::TableMode::kMemory);
  EXPECT_EQ(o.device_memory_pool.max_pending, 7u);
  EXPECT_EQ(o.host_memory_pool.max_stock, 2u);
  EXPECT_FALSE(o.optimize_low_load_find);
  EXPECT_FALSE(o.optimize_low_load_metadata);
}

TEST(LowLoadLookupTest, CompactLayoutRejectsMismatches) {
  using Layout = nv::merlin::LowLoadLookupLayout;
  nv::merlin::Table<uint64_t, float, uint64_t> t{};
  t.dim = 32;
  t.bucket_max_size = 128;
  t.buckets_num = 1u << 20;
  t.num_of_memory_slices = 8;
  t.bytes_per_slice = size_t{2} << 30;
  ASSERT_TRUE(Layout::supports_compact(t));
  EXPECT_EQ(Layout::kViewBytes, size_t{1} << 23);
  EXPECT_EQ(Layout::kBucketsPerSlice, 1u << 17);
  auto other = t;
  other.num_of_memory_slices = 7;
  EXPECT_FALSE(Layout::supports_compact(other));
  other = t;
  other.bytes_per_slice /= 2;
  EXPECT_FALSE(Layout::supports_compact(other));
  other = t;
  other.buckets_num /= 2;
  EXPECT_TRUE(Layout::supports(other));
  EXPECT_FALSE(Layout::supports_compact(other));
  other = t;
  other.dual_bucket_mode = true;
  EXPECT_FALSE(Layout::supports_compact(other));
  other = t;
  other.is_pure_hbm = false;
  EXPECT_FALSE(Layout::supports_compact(other));
}

TEST(LowLoadLookupTest, MetadataAllocationFailureAllowsRetry) {
  MetadataContext context;
  if (!context.supported) GTEST_SKIP() << "metadata unsupported";
  ASSERT_TRUE(context.ready);
  using nv::merlin::MemoryType;
  struct FailOnce : nv::merlin::DefaultAllocator {
    bool table_created = false;
    bool injected = false;
    void* outstanding = nullptr;
    void alloc(MemoryType type, void** ptr, size_t size,
               unsigned flags = cudaHostAllocDefault) override {
      DefaultAllocator::alloc(type, ptr, size, flags);
      if (type != MemoryType::Device) return;
      if (size == sizeof(nv::merlin::Table<uint64_t, float, uint64_t>))
        table_created = true;
      if (table_created && !injected &&
          size == nv::merlin::LowLoadLookupLayout::kViewBytes) {
        injected = true;
        outstanding = *ptr;
        throw std::bad_alloc();
      }
    }
    void free(MemoryType type, void* ptr) override {
      DefaultAllocator::free(type, ptr);
      if (ptr == outstanding) outstanding = nullptr;
    }
  } allocator;
  CacheState original;
  Table<> t;
  auto options = Options(kLargeCapacity);
  EXPECT_THROW(t.init(options, &allocator), std::bad_alloc);
  ASSERT_TRUE(allocator.injected);
  EXPECT_EQ(allocator.outstanding, nullptr);
  EXPECT_FALSE(t.using_low_load_metadata());
  EXPECT_EQ(t.low_load_metadata_bytes(), 0u);
  original.ExpectUnchanged();
  t.init(options, &allocator);
  ASSERT_TRUE(t.using_low_load_metadata());
  Expected<uint64_t> expected;
  auto keys = Keys(8);
  Put(t, keys, 32, 1, expected);
  ASSERT_TRUE(Check(t, keys, 32, expected));
  original.ExpectUnchanged();
}

TEST(LowLoadLookupTest, CrossThreadMetadataReleasePreservesThreadWindows) {
  MetadataContext context;
  if (!context.supported) GTEST_SKIP() << "metadata unsupported";
  ASSERT_TRUE(context.ready);
  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  CacheState original;
  auto t = std::make_unique<Table<>>();
  t->init(Options(kLargeCapacity));
  ASSERT_TRUE(t->using_low_load_metadata());
  original.ExpectUnchanged();
  Expected<uint64_t> expected;
  auto keys = Keys(8);
  Put(*t, keys, 32, 1, expected);
  ASSERT_TRUE(Check(*t, keys, 32, expected));
  original.ExpectUnchanged();
  std::exception_ptr error;
  std::thread destroyer([&] {
    try {
      CUDA_CHECK(cudaSetDevice(device));
      DeviceBuffer<unsigned char> marker(4096);
      RestoreWindow restore;
      cudaStreamAttrValue policy{};
      policy.accessPolicyWindow.base_ptr = marker.p;
      policy.accessPolicyWindow.num_bytes = 4096;
      policy.accessPolicyWindow.hitRatio = .5f;
      policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
      policy.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
      CUDA_CHECK(cudaStreamSetAttribute(
          0, cudaStreamAttributeAccessPolicyWindow, &policy));
      CacheState other;
      t.reset();
      other.ExpectUnchanged();
    } catch (...) {
      error = std::current_exception();
    }
  });
  destroyer.join();
  if (error) std::rethrow_exception(error);
  original.ExpectUnchanged();
}

TEST(LowLoadLookupTest, OptionsAreOptIn) {
  HashTableOptions o;
  EXPECT_FALSE(o.optimize_low_load_find);
  EXPECT_FALSE(o.optimize_low_load_metadata);
}
TEST(LowLoadLookupTest, FastPathPreservesAllValuesMissesAndScores) {
  CacheState original;
  Table<uint64_t, EvictStrategy::kCustomized> t;
  t.init(Options());
  Expected<uint64_t> expected;
  auto keys = Keys(512);
  Put(t, keys, 32, 1, expected);
  EXPECT_FALSE(t.using_low_load_metadata());
  for (size_t n : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{31},
                   size_t{33}, size_t{2049}})
    for (size_t offset : {size_t{0}, size_t{1}})
      ASSERT_TRUE(Check(t, Queries(n, keys), 32, expected, offset, 0, true));
  original.ExpectUnchanged();
}
TEST(LowLoadLookupTest, UnsupportedDimensionsAndHostVectorsKeepWorking) {
  for (size_t dim : {size_t{16}, size_t{64}, size_t{32}}) {
    auto o = Options(4096, dim);
    if (dim == 32) o.max_hbm_for_vectors = 0;
    Table<> t;
    t.init(o);
    Expected<uint64_t> expected;
    auto keys = Keys(64);
    Put(t, keys, dim, 1, expected);
    EXPECT_FALSE(t.using_low_load_metadata());
    ASSERT_TRUE(Check(t, Queries(257, keys), dim, expected));
  }
}
TEST(LowLoadLookupTest, SignedKeysKeepOriginalLookup) {
  Table<int64_t> t;
  t.init(Options());
  Expected<int64_t> expected;
  std::vector<int64_t> keys = {-900, -77, 0, 17, 99999};
  Put(t, keys, 32, 1, expected);
  EXPECT_FALSE(t.using_low_load_metadata());
  keys.push_back(12345678);
  ASSERT_TRUE(Check(t, keys, 32, expected));
}
TEST(LowLoadLookupTest, NonUniqueUpsertsRemainUniqueWithFastFindEnabled) {
  Table<> t;
  t.init(Options());
  Expected<uint64_t> expected;
  auto unique = Keys(2048);
  std::vector<uint64_t> repeated;
  for (int repeat = 0; repeat < 4; ++repeat)
    repeated.insert(repeated.end(), unique.begin(), unique.end());
  for (int gen = 1; gen <= 3; ++gen) {
    Put(t, repeated, 32, gen, expected, false);
    ASSERT_TRUE(Check(t, Queries(2049, unique), 32, expected));
  }
  std::vector<uint64_t> removed(unique.begin(), unique.begin() + 128);
  Erase(t, removed, expected);
  ASSERT_TRUE(Check(t, unique, 32, expected));
  Put(t, removed, 32, 4, expected);
  ASSERT_TRUE(Check(t, unique, 32, expected));
  ExpectUniqueExport(t, 4096, 32, expected);
}
TEST(LowLoadLookupTest, MetadataLifecycleUpdatesTailsAndConcurrentReset) {
  MetadataContext context;
  if (!context.supported)
    GTEST_SKIP()
        << "metadata unsupported by this toolkit/device; not qualified";
  ASSERT_TRUE(context.ready)
      << "supported metadata qualification requires 20 GiB free";
  CacheState original;
  Table<uint64_t, EvictStrategy::kCustomized> t;
  t.init(Options(kLargeCapacity));
  ASSERT_TRUE(t.using_low_load_metadata());
  ASSERT_EQ(t.low_load_metadata_bytes(), size_t{1} << 23);
  size_t budget = 0;
  CUDA_CHECK(cudaDeviceGetLimit(&budget, cudaLimitPersistingL2CacheSize));
  ASSERT_EQ(budget, original.budget);
  Expected<uint64_t> expected;
  auto keys = Keys(4096);
  Put(t, keys, 32, 1, expected);
  for (size_t n : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{7},
                   size_t{8}, size_t{9}, size_t{31}, size_t{32}, size_t{33},
                   size_t{257}, size_t{4099}})
    for (size_t off : {size_t{0}, size_t{1}})
      ASSERT_TRUE(Check(t, Queries(n, keys), 32, expected, off));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  ASSERT_TRUE(Check(t, Queries(4099, keys), 32, expected, 0, stream));
  CUDA_CHECK(cudaStreamDestroy(stream));
  std::vector<uint64_t> repeated = keys;
  repeated.insert(repeated.end(), keys.begin(), keys.end());
  Put(t, repeated, 32, 2, expected, false);
  ASSERT_TRUE(Check(t, Queries(4099, keys), 32, expected));
  std::vector<uint64_t> removed(keys.begin(), keys.begin() + 64);
  Erase(t, removed, expected);
  ASSERT_TRUE(Check(t, keys, 32, expected));
  Put(t, removed, 32, 3, expected);
  ASSERT_TRUE(Check(t, keys, 32, expected));
  ExpectUniqueExport(t, kLargeCapacity, 32, expected);
  t.clear();
  expected.clear();
  ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected));
  Pressure(t);
  t.clear();
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(t.size(0), 0u);
  keys.resize(64);
  Put(t, keys, 32, 3, expected);
  ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected));
  WriterOverlap(t, keys, expected);
  ResetOverlap(t, keys, expected, original);
  EXPECT_FALSE(t.using_low_load_metadata());
  EXPECT_EQ(t.low_load_metadata_bytes(), 0u);
  original.ExpectUnchanged();
  ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected));
}
TEST(LowLoadLookupTest, MetadataDestructorRestoresPolicyAndReturnsScores) {
  MetadataContext context;
  if (!context.supported)
    GTEST_SKIP()
        << "metadata unsupported by this toolkit/device; not qualified";
  ASSERT_TRUE(context.ready)
      << "supported metadata qualification requires 20 GiB free";
  CacheState original;
  {
    Table<uint64_t, EvictStrategy::kCustomized> t;
    t.init(Options(kLargeCapacity));
    ASSERT_TRUE(t.using_low_load_metadata());
    Expected<uint64_t> expected;
    auto keys = Keys(64);
    PutSpecialRows(t, keys, expected);
    ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected, 0, 0, true));
  }
  original.ExpectUnchanged();
}
TEST(LowLoadLookupTest, MetadataDoesNotReplaceExistingCallerWindow) {
  MetadataContext context;
  if (!context.supported)
    GTEST_SKIP()
        << "metadata unsupported by this toolkit/device; not qualified";
  ASSERT_TRUE(context.ready)
      << "supported metadata qualification requires 20 GiB free";
  DeviceBuffer<unsigned char> memory(4096);
  RestoreWindow restore;
  cudaStreamAttrValue policy{};
  policy.accessPolicyWindow.base_ptr = memory.p;
  policy.accessPolicyWindow.num_bytes = 4096;
  policy.accessPolicyWindow.hitRatio = .5f;
  policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
  policy.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
  CUDA_CHECK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                    &policy));
  CacheState caller;
  {
    Table<> t;
    t.init(Options(kLargeCapacity));
    EXPECT_FALSE(t.using_low_load_metadata());
    EXPECT_EQ(t.low_load_metadata_bytes(), 0u);
    Expected<uint64_t> expected;
    auto keys = Keys(64);
    Put(t, keys, 32, 1, expected);
    ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected));
    caller.ExpectUnchanged();
  }
  caller.ExpectUnchanged();
}

TEST(LowLoadLookupTest, BitwiseSpecialRowsAndBothCustomizedScoreWidths) {
  auto keys = Keys(9);
  {
    Table<uint64_t, EvictStrategy::kCustomized> t;
    t.init(Options());
    Expected<uint64_t> expected;
    PutSpecialRows(t, keys, expected);
    for (size_t offset : {size_t{0}, size_t{1}})
      ASSERT_TRUE(Check(t, Queries(33, keys), 32, expected, offset, 0, true));
    ExpectUniqueExport(t, t.capacity(), 32, expected);
  }
  {
    Table<uint64_t, EvictStrategy::kCustomized, uint32_t> t;
    t.init(Options());
    Expected<uint64_t, uint32_t> expected;
    PutSpecialRows(t, keys, expected);
    for (size_t offset : {size_t{0}, size_t{1}})
      ASSERT_TRUE(Check(t, Queries(33, keys), 32, expected, offset, 0, true));
    ExpectUniqueExport(t, t.capacity(), 32, expected);
  }
}

TEST(LowLoadLookupTest, EnabledOptionsPreserveNonPowerOfTwoAndNon128Fallbacks) {
  auto exercise = [](auto score_tag) {
    using S = decltype(score_tag);
    for (auto shape : {std::pair<size_t, size_t>{384, 128},
                       std::pair<size_t, size_t>{512, 128},
                       std::pair<size_t, size_t>{256, 64}}) {
      for (bool optimize : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "capacity=" << shape.first << " bucket=" << shape.second
                     << " optimize=" << optimize
                     << " score_bytes=" << sizeof(S));
        auto o = Options(shape.first);
        o.max_bucket_size = shape.second;
        o.optimize_low_load_find = optimize;
        o.optimize_low_load_metadata = optimize;
        Table<uint64_t, EvictStrategy::kCustomized, S> t;
        t.init(o);
        EXPECT_FALSE(t.using_low_load_metadata());
        EXPECT_EQ(t.bucket_count(), shape.first / shape.second);
        Expected<uint64_t, S> expected;
        auto keys = Keys(9);
        PutSpecialRows(t, keys, expected);
        const auto queries = Queries(33, keys);
        for (size_t offset :
             {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{4}}) {
          SCOPED_TRACE(::testing::Message() << "float_offset=" << offset);
          for (bool check_scores : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "copy_scores=" << check_scores);
            ASSERT_TRUE(
                Check(t, queries, 32, expected, offset, 0, check_scores));
          }
        }
        ExpectUniqueExport(t, t.capacity(), 32, expected);
      }
    }
  };
  ASSERT_NO_FATAL_FAILURE(exercise(uint64_t{}));
  ASSERT_NO_FATAL_FAILURE(exercise(uint32_t{}));
}

TEST(LowLoadLookupTest, FullBucketWrappedQueriesRefusalAndLegalVersions) {
  Table<uint64_t, EvictStrategy::kCustomized> t;
  t.init(Options());
  ASSERT_FALSE(t.using_low_load_metadata());
  Pressure(t);
}

TEST(LowLoadLookupTest, ReplacementWindowAfterActivationSurvivesDestruction) {
  MetadataContext context;
  if (!context.supported)
    GTEST_SKIP()
        << "metadata unsupported by this toolkit/device; not qualified";
  ASSERT_TRUE(context.ready)
      << "supported metadata qualification requires 20 GiB free";
  DeviceBuffer<unsigned char> replacement(4096);
  RestoreWindow restore;
  std::unique_ptr<CacheState> caller;
  {
    Table<uint64_t, EvictStrategy::kCustomized> t;
    t.init(Options(kLargeCapacity));
    ASSERT_TRUE(t.using_low_load_metadata());
    ASSERT_EQ(t.low_load_metadata_bytes(), size_t{1} << 23);
    Expected<uint64_t> expected;
    auto keys = Keys(9);
    PutSpecialRows(t, keys, expected);
    cudaStreamAttrValue policy{};
    policy.accessPolicyWindow.base_ptr = replacement.p;
    policy.accessPolicyWindow.num_bytes = 4096;
    policy.accessPolicyWindow.hitRatio = 0.375f;
    policy.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    policy.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CUDA_CHECK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                      &policy));
    caller = std::make_unique<CacheState>();
    ASSERT_TRUE(Check(t, Queries(33, keys), 32, expected, 1, 0, true));
  }
  caller->ExpectUnchanged();
}

TEST(LowLoadLookupTest, ReserveInvalidatesActiveMetadataBeforeUpperHalfLookup) {
  if (!DefaultCollisionHash())
    GTEST_SKIP() << "upper-half fixture requires default Murmur3; not "
                    "qualified for this hash variant";
  MetadataContext context(size_t{44} << 30);
  if (!context.supported)
    GTEST_SKIP()
        << "metadata unsupported by this toolkit/device; not qualified";
  ASSERT_TRUE(context.ready)
      << "HBM-preserving growth qualification requires 44 GiB free";
  CacheState original;
  auto o = Options(kLargeCapacity);
  o.max_hbm_for_vectors = (kLargeCapacity * 2) * 32 * sizeof(float);
  Table<uint64_t, EvictStrategy::kCustomized> t;
  t.init(o);
  ASSERT_TRUE(t.using_low_load_metadata());
  ASSERT_EQ(t.low_load_metadata_bytes(), size_t{1} << 23);
  const size_t old_buckets = t.bucket_count();
  auto keys =
      CollisionKeys(4, old_buckets * 2, old_buckets + InputSeed() % 1024);
  for (uint64_t key : keys)
    ASSERT_GE((nv::merlin::Murmur3HashHost(key) >> 7) % (old_buckets * 2),
              old_buckets);
  Expected<uint64_t> expected;
  PutSpecialRows(t, std::vector<uint64_t>(keys.begin(), keys.begin() + 3),
                 expected);
  t.set_max_capacity(kLargeCapacity * 2);
  t.reserve(kLargeCapacity);
  ASSERT_TRUE(t.using_low_load_metadata())
      << "no-op reserve must preserve the active view";
  t.reserve(kLargeCapacity * 2);
  // This fatal check rejects the old implementation before any compact query
  // could index beyond its old key view or eight cached value-slice pointers.
  ASSERT_FALSE(t.using_low_load_metadata());
  ASSERT_EQ(t.low_load_metadata_bytes(), 0u);
  ASSERT_EQ(t.capacity(), kLargeCapacity * 2);
  ASSERT_EQ(t.bucket_count(), old_buckets * 2);
  keys.push_back(nv::merlin::DEFAULT_RESERVED_KEY_MASK);
  ASSERT_TRUE(Check(t, keys, 32, expected, 0, 0, true));
  ASSERT_TRUE(Check(t, keys, 32, expected, 1, 0, true));
  original.ExpectUnchanged();
}

TEST(LowLoadLookupTest, FixedLookupRetainsEveryConcurrentLfuIncrement) {
  Table<uint64_t, EvictStrategy::kLfu> t;
  t.init(Options());
  ASSERT_FALSE(t.using_low_load_metadata());
  LfuExact(t);
}

TEST(LowLoadLookupTest, ActiveMetadataRetainsEveryConcurrentLfuIncrement) {
  MetadataContext context;
  if (!context.supported)
    GTEST_SKIP()
        << "metadata unsupported by this toolkit/device; not qualified";
  ASSERT_TRUE(context.ready)
      << "supported metadata qualification requires 20 GiB free";
  Table<uint64_t, EvictStrategy::kLfu> t;
  t.init(Options(kLargeCapacity));
  ASSERT_TRUE(t.using_low_load_metadata());
  ASSERT_EQ(t.low_load_metadata_bytes(), size_t{1} << 23);
  LfuExact(t);
}
