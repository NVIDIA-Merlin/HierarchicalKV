/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "merlin_hashtable.cuh"

namespace {
using nv::merlin::EvictStrategy;
using nv::merlin::HashTableOptions;
constexpr size_t kLargeCapacity = size_t{1} << 27;
constexpr float kCanary = -7.5f;
template <class K = uint64_t, int Strategy = EvictStrategy::kLru>
using Table = nv::merlin::HashTable<K, float, uint64_t, Strategy>;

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
  RestoreWindow() {
    CUDA_CHECK(cudaStreamGetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                      &saved));
  }
  ~RestoreWindow() {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow,
                                      &saved));
    CUDA_CHECK(cudaCtxResetPersistingL2Cache());
  }
};

HashTableOptions Options(size_t cap = 4096, size_t dim = 32) {
  HashTableOptions o;
  o.init_capacity = o.max_capacity = cap;
  o.dim = dim;
  o.max_hbm_for_vectors = cap * dim * sizeof(float);
  o.optimize_low_load_find = true;
  o.optimize_low_load_metadata = true;
  // Correctness does not depend on the metadata allocation grouping.
  o.num_of_buckets_per_alloc = cap == kLargeCapacity ? 128 : 1;
  return o;
}
bool LargeMetadataAvailable() {
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 11 ||    \
     (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
  int device = 0;
  cudaDeviceProp prop{};
  size_t free = 0, total = 0, budget = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  if (prop.major < 8) return false;
  CUDA_CHECK(cudaDeviceGetLimit(&budget, cudaLimitPersistingL2CacheSize));
  return free >= (size_t{20} << 30) && budget >= (size_t{1} << 23);
#else
  return false;
#endif
}

template <class K>
struct Row {
  std::vector<float> values;
  uint64_t score;
};
template <class K>
using Expected = std::unordered_map<K, Row<K>>;
template <class K>
std::vector<float> Values(K key, size_t dim, int generation) {
  uint64_t bits = static_cast<uint64_t>(key);
  std::vector<float> out(dim);
  for (size_t j = 0; j < dim; ++j) {
    if (j < 4)
      out[j] = float((bits >> (j * 16)) & 65535);
    else if (j == 4)
      out[j] = float(generation);
    else
      out[j] = float((bits & 65535) + ((bits >> 16) & 65535) +
                     generation * 65536 + j);
  }
  return out;
}
template <class HT>
void Put(HT& t, const std::vector<typename HT::key_type>& keys, size_t dim,
         int generation, Expected<typename HT::key_type>& expected,
         bool unique = true) {
  using K = typename HT::key_type;
  DeviceBuffer<K> dk(keys.size());
  DeviceBuffer<float> dv(keys.size() * dim);
  DeviceBuffer<uint64_t> ds(keys.size());
  std::vector<float> values;
  std::vector<uint64_t> scores;
  for (K key : keys) {
    auto v = Values(key, dim, generation);
    uint64_t s = uint64_t(generation) * 65536 + (uint64_t(key) & 65535);
    values.insert(values.end(), v.begin(), v.end());
    scores.push_back(s);
    expected[key] = {v, s};
  }
  CUDA_CHECK(cudaMemcpy(dk.p, keys.data(), keys.size() * sizeof(K),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv.p, values.data(), values.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds.p, scores.data(), scores.size() * sizeof(uint64_t),
                        cudaMemcpyHostToDevice));
  const uint64_t* score =
      HT::evict_strategy == EvictStrategy::kCustomized ? ds.p : nullptr;
  t.insert_or_assign(keys.size(), dk.p, dv.p, score, 0, unique);
  CUDA_CHECK(cudaDeviceSynchronize());
}
template <class HT>
void Erase(HT& t, const std::vector<typename HT::key_type>& keys,
           Expected<typename HT::key_type>& expected) {
  using K = typename HT::key_type;
  DeviceBuffer<K> dk(keys.size());
  CUDA_CHECK(cudaMemcpy(dk.p, keys.data(), keys.size() * sizeof(K),
                        cudaMemcpyHostToDevice));
  t.erase(keys.size(), dk.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  for (K key : keys) expected.erase(key);
}

template <class HT>
::testing::AssertionResult Check(
    HT& t, const std::vector<typename HT::key_type>& keys, size_t dim,
    const Expected<typename HT::key_type>& expected, size_t offset = 0,
    cudaStream_t stream = 0, bool check_scores = false) {
  using K = typename HT::key_type;
  if (keys.empty()) {
    t.find(0, nullptr, static_cast<float*>(nullptr),
           static_cast<bool*>(nullptr), nullptr, stream);
    return ::testing::AssertionSuccess();
  }
  size_t n = keys.size();
  DeviceBuffer<K> dk(n);
  DeviceBuffer<float> dv(n * dim + offset);
  DeviceBuffer<bool> df(n);
  DeviceBuffer<uint64_t> ds(n);
  std::vector<float> values(n * dim, kCanary);
  std::vector<unsigned char> flags(n, 1);
  std::vector<uint64_t> scores(n, std::numeric_limits<uint64_t>::max());
  CUDA_CHECK(
      cudaMemcpy(dk.p, keys.data(), n * sizeof(K), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv.p + offset, values.data(),
                        values.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(df.p, flags.data(), n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ds.p, scores.data(), n * sizeof(uint64_t),
                        cudaMemcpyHostToDevice));
  t.find(n, dk.p, dv.p + offset, df.p, check_scores ? ds.p : nullptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(values.data(), dv.p + offset,
                        values.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(flags.data(), df.p, n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(scores.data(), ds.p, n * sizeof(uint64_t),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    auto at = expected.find(keys[i]);
    bool found = at != expected.end();
    if (bool(flags[i]) != found)
      return ::testing::AssertionFailure() << "mask i=" << i;
    for (size_t j = 0; j < dim; ++j) {
      float want = found ? at->second.values[j] : kCanary;
      if (values[i * dim + j] != want)
        return ::testing::AssertionFailure() << "value i=" << i << " dim=" << j;
    }
    uint64_t want = found && check_scores
                        ? at->second.score
                        : std::numeric_limits<uint64_t>::max();
    if (scores[i] != want)
      return ::testing::AssertionFailure() << "score i=" << i;
  }
  return ::testing::AssertionSuccess();
}
std::vector<uint64_t> Keys(size_t n) {
  std::vector<uint64_t> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = uint64_t(i) * 104729 + (uint64_t(i & 3) << 48);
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
void ExpectUniqueExport(HT& t, size_t capacity, size_t dim,
                        const Expected<uint64_t>& expected) {
  constexpr size_t chunk = size_t{1} << 20;
  DeviceBuffer<uint64_t> dk(chunk);
  DeviceBuffer<float> dv(chunk * dim);
  std::unordered_set<uint64_t> seen;
  for (size_t off = 0; off < capacity; off += chunk) {
    size_t n = t.export_batch(std::min(chunk, capacity - off), off, dk.p, dv.p,
                              nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_LE(n, chunk);
    std::vector<uint64_t> keys(n);
    std::vector<float> values(n * dim);
    CUDA_CHECK(cudaMemcpy(keys.data(), dk.p, n * sizeof(uint64_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(values.data(), dv.p, n * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
      ASSERT_TRUE(seen.insert(keys[i]).second)
          << "duplicate resident " << keys[i];
      auto at = expected.find(keys[i]);
      ASSERT_NE(at, expected.end());
      for (size_t j = 0; j < dim; ++j)
        ASSERT_EQ(values[i * dim + j], at->second.values[j]);
    }
  }
  EXPECT_EQ(seen.size(), expected.size());
  EXPECT_EQ(t.size(0), expected.size());
}
}  // namespace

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
  if (!LargeMetadataAvailable())
    GTEST_SKIP() << "requires 20 GiB free and existing 8 MiB L2 budget";
  CacheState original;
  Table<> t;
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
  keys.resize(64);
  Put(t, keys, 32, 3, expected);
  ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected));
  std::atomic<bool> stop{false};
  std::atomic<size_t> polls{0};
  std::atomic<bool> bad{false};
  std::thread observer([&] {
    while (!stop.load()) {
      (void)t.using_low_load_metadata();
      auto bytes = t.low_load_metadata_bytes();
      if (bytes != 0 && bytes != (size_t{1} << 23)) bad = true;
      ++polls;
    }
  });
  while (polls.load() == 0) std::this_thread::yield();
  t.reset_low_load_metadata();
  stop = true;
  observer.join();
  EXPECT_FALSE(bad);
  EXPECT_GT(polls.load(), 0u);
  EXPECT_FALSE(t.using_low_load_metadata());
  EXPECT_EQ(t.low_load_metadata_bytes(), 0u);
  original.ExpectUnchanged();
  ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected));
}
TEST(LowLoadLookupTest, MetadataDestructorRestoresPolicyAndReturnsScores) {
  if (!LargeMetadataAvailable())
    GTEST_SKIP() << "requires 20 GiB free and existing 8 MiB L2 budget";
  CacheState original;
  {
    Table<uint64_t, EvictStrategy::kCustomized> t;
    t.init(Options(kLargeCapacity));
    ASSERT_TRUE(t.using_low_load_metadata());
    Expected<uint64_t> expected;
    auto keys = Keys(64);
    Put(t, keys, 32, 1, expected);
    ASSERT_TRUE(Check(t, Queries(257, keys), 32, expected, 0, 0, true));
  }
  original.ExpectUnchanged();
}
TEST(LowLoadLookupTest, MetadataDoesNotReplaceExistingCallerWindow) {
  if (!LargeMetadataAvailable())
    GTEST_SKIP() << "requires 20 GiB free and existing 8 MiB L2 budget";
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
