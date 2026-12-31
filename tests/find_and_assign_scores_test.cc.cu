/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */

// find_and_assign_scores and find_and_assign_scores_constant: every
// occurrence of a found key gets its value, each found key gets one score
// update per call (from its last occurrence), and misses and reserved keys
// leave their rows untouched. Covered with and without the API lock.

#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "merlin_hashtable.cuh"

using K = uint64_t;
using V = float;
using S = uint64_t;
using TableOptions = nv::merlin::HashTableOptions;
using EvictStrategy = nv::merlin::EvictStrategy;

namespace {

template <int Strategy>
using Table = nv::merlin::HashTable<K, V, S, Strategy>;

constexpr unsigned char kUntouched = 0xdd;

unsigned Seed() {
  unsigned seed = ::testing::GTEST_FLAG(random_seed);
  return seed ? seed : 42;
}

TableOptions Options(size_t capacity, size_t dim, bool api_lock,
                     size_t bucket = 128) {
  TableOptions o;
  o.init_capacity = o.max_capacity = capacity;
  o.max_bucket_size = bucket;
  o.dim = dim;
  o.max_hbm_for_vectors = capacity * dim * sizeof(V);
  o.api_lock = api_lock;
  return o;
}

// Exact in FP32 for keys below 2^18 and any element index.
__host__ __device__ V Row(K key, size_t j) { return V((key << 6) | (j & 63)); }

bool IsReserved(K key) { return key >= nv::merlin::DEFAULT_RESERVED_KEY_MASK; }

template <class T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    if (!h.empty())
      CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T),
                            cudaMemcpyHostToDevice));
  }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  // bool is read back as unsigned char (std::vector<bool> has no data()).
  using Host = typename std::conditional<std::is_same<T, bool>::value,
                                         unsigned char, T>::type;
  std::vector<Host> get() const {
    std::vector<Host> h(n);
    if (n)
      CUDA_CHECK(
          cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

// Inserts `keys` (unique) with rows Row(key, j) and the given scores.
template <class T>
void Fill(T& table, const std::vector<K>& keys, size_t dim,
          const std::vector<S>* scores) {
  std::vector<V> rows(keys.size() * dim);
  for (size_t i = 0; i < keys.size(); ++i)
    for (size_t j = 0; j < dim; ++j) rows[i * dim + j] = Row(keys[i], j);
  Dev<K> k(keys);
  Dev<V> v(rows);
  std::unique_ptr<Dev<S>> s;
  if (scores) s.reset(new Dev<S>(*scores));
  table.insert_or_assign(keys.size(), k.p, v.p, s ? s->p : nullptr, 0, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(table.size(0), keys.size());
}

template <class T>
std::unordered_map<K, S> ExportScores(T& table, size_t dim) {
  const size_t cap = table.capacity();
  Dev<K> k(cap);
  Dev<V> v(cap * dim);
  Dev<S> s(cap);
  const size_t count = table.export_batch(cap, 0, k.p, v.p, s.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  auto hk = k.get(), hs = s.get();
  auto hv = v.get();
  std::unordered_map<K, S> out;
  for (size_t i = 0; i < count; ++i) {
    EXPECT_TRUE(out.emplace(hk[i], hs[i]).second) << "duplicate " << hk[i];
    for (size_t j = 0; j < dim; ++j)
      EXPECT_EQ(hv[i * dim + j], Row(hk[i], j)) << "value changed " << hk[i];
  }
  return out;
}

// Result of one call, read back to the host.
struct Output {
  std::vector<unsigned char> found;
  std::vector<V> rows;
};

// Checks founds and rows of every occurrence against the resident set.
void ExpectRows(const std::vector<K>& keys, const Output& out,
                const std::unordered_set<K>& resident, size_t dim,
                size_t row_stride) {
  size_t failures = 0;
  for (size_t i = 0; i < keys.size() && failures < 16; ++i) {
    const bool hit = !IsReserved(keys[i]) && resident.count(keys[i]);
    bool ok = bool(out.found[i]) == hit;
    if (hit) {
      for (size_t j = 0; ok && j < dim; ++j)
        ok = out.rows[i * row_stride + j] == Row(keys[i], j);
    } else {
      const auto* b =
          reinterpret_cast<const unsigned char*>(&out.rows[i * row_stride]);
      for (size_t j = 0; ok && j < dim * sizeof(V); ++j)
        ok = b[j] == kUntouched;
    }
    if (!ok) {
      ++failures;
      ADD_FAILURE() << "index " << i << " key " << keys[i] << " expected hit "
                    << hit << " found " << int(out.found[i]);
    }
  }
}

// Calls find_and_assign_scores (or the constant variant when `constant` is
// set) with rows pre-filled with kUntouched. `offset` misaligns the rows.
template <class T>
Output Call(T& table, const std::vector<K>& keys, size_t dim,
            const std::vector<S>* scores, bool unique_key,
            const S* constant = nullptr, std::vector<S>* assigned = nullptr,
            size_t offset = 0, cudaStream_t stream = 0) {
  const size_t n = keys.size();
  Dev<K> k(keys);
  Dev<V> v(n * dim + 4);
  Dev<bool> f(n);
  CUDA_CHECK(cudaMemset(v.p, kUntouched, (n * dim + 4) * sizeof(V)));
  CUDA_CHECK(cudaMemset(f.p, 1, n));
  std::unique_ptr<Dev<S>> s, a;
  if (scores) s.reset(new Dev<S>(*scores));
  if (assigned) {
    a.reset(new Dev<S>(n));
    CUDA_CHECK(cudaMemset(a->p, 0, n * sizeof(S)));
  }
  V* rows = reinterpret_cast<V*>(reinterpret_cast<char*>(v.p) + offset);
  if (constant) {
    table.find_and_assign_scores_constant(
        n, k.p, rows, f.p, *constant, a ? a->p : nullptr, stream, unique_key);
  } else {
    table.find_and_assign_scores(n, k.p, rows, f.p, s ? s->p : nullptr, stream,
                                 unique_key);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  EXPECT_EQ(k.get(), keys) << "keys must stay unchanged";
  Output out;
  auto fb = f.get();
  out.found.assign(fb.begin(), fb.end());
  auto all = v.get();
  out.rows.resize(n * dim);
  std::memcpy(out.rows.data(), reinterpret_cast<char*>(all.data()) + offset,
              n * dim * sizeof(V));
  if (assigned) *assigned = a->get();
  return out;
}

std::unordered_map<K, size_t> LastOccurrence(const std::vector<K>& keys) {
  std::unordered_map<K, size_t> last;
  for (size_t i = 0; i < keys.size(); ++i)
    if (!IsReserved(keys[i])) last[keys[i]] = i;
  return last;
}

std::vector<K> Range(K first, size_t count) {
  std::vector<K> v(count);
  for (size_t i = 0; i < count; ++i) v[i] = first + i;
  return v;
}

class FindAndAssignScores : public ::testing::TestWithParam<bool> {};

// Hot keys repeat thousands of times, both resident and missing, mixed with a
// uniform tail and repeated reserved keys.
TEST_P(FindAndAssignScores, RepeatedHotKeysHitAndMiss) {
  const bool api_lock = GetParam();
  constexpr size_t dim = 32;
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(128 * 64, dim, api_lock));
  const auto resident_keys = Range(1, 4000);
  const std::vector<S> initial(resident_keys.size(), 10);
  Fill(table, resident_keys, dim, &initial);
  const std::unordered_set<K> resident(resident_keys.begin(),
                                       resident_keys.end());

  std::mt19937_64 rng(Seed());
  std::vector<K> keys;
  for (K hot : {K(1), K(2), K(3)}) keys.insert(keys.end(), 2000, hot);
  for (K cold : {K(900001), K(900002)}) keys.insert(keys.end(), 1000, cold);
  for (K r :
       {K(nv::merlin::DEFAULT_EMPTY_KEY), K(nv::merlin::DEFAULT_RECLAIM_KEY),
        K(nv::merlin::DEFAULT_LOCKED_KEY)})
    keys.insert(keys.end(), 50, r);
  for (int i = 0; i < 9000; ++i) keys.push_back(1 + rng() % 8000);
  std::shuffle(keys.begin(), keys.end(), rng);
  std::vector<S> scores(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) scores[i] = 1000 + i;

  const auto out = Call(table, keys, dim, &scores, false);
  ExpectRows(keys, out, resident, dim, dim);
  const auto after = ExportScores(table, dim);
  ASSERT_EQ(after.size(), resident.size());
  const auto last = LastOccurrence(keys);
  for (K key : resident_keys) {
    auto it = last.find(key);
    EXPECT_EQ(after.at(key), it == last.end() ? 10 : scores[it->second])
        << "key " << key;
  }
}

// One update per distinct found key for every eviction strategy: increments
// are applied once (from the last occurrence), customized scores come from the
// last occurrence and time-based scores move forward.
template <int Strategy>
void OneUpdatePerDistinctHit(bool api_lock) {
  SCOPED_TRACE(::testing::Message() << "strategy " << Strategy);
  constexpr size_t dim = 8;
  constexpr bool kLfuFamily =
      Strategy == EvictStrategy::kLfu || Strategy == EvictStrategy::kEpochLfu;
  constexpr bool kTime =
      Strategy == EvictStrategy::kLru || Strategy == EvictStrategy::kEpochLru;
  constexpr S kEpoch1 = 3, kEpoch2 = 7;
  Table<Strategy> table;
  table.init(Options(128 * 32, dim, api_lock));
  table.set_global_epoch(kEpoch1);
  const auto resident_keys = Range(1, 2000);
  std::vector<S> initial(resident_keys.size(), 5);
  Fill(table, resident_keys, dim, kTime ? nullptr : &initial);
  const auto before = ExportScores(table, dim);
  S max_before = 0;
  for (const auto& kv : before) max_before = std::max(max_before, kv.second);

  std::mt19937_64 rng(Seed() + Strategy);
  std::vector<K> keys;
  for (K key = 1; key <= 1000; ++key) keys.insert(keys.end(), 1 + key % 7, key);
  for (K key = 5001; key <= 5300; ++key)
    keys.insert(keys.end(), 1 + key % 3, key);
  std::shuffle(keys.begin(), keys.end(), rng);
  std::vector<S> scores(keys.size());
  for (size_t i = 0; i < keys.size(); ++i)
    scores[i] = kLfuFamily ? 1 + i % 3 : 100000 + i;

  table.set_global_epoch(kEpoch2);
  const std::unordered_set<K> resident(resident_keys.begin(),
                                       resident_keys.end());
  const auto out = Call(table, keys, dim, kTime ? nullptr : &scores, false);
  ExpectRows(keys, out, resident, dim, dim);
  const auto after = ExportScores(table, dim);
  ASSERT_EQ(after.size(), resident.size());
  const auto last = LastOccurrence(keys);
  for (K key : resident_keys) {
    const S old = before.at(key), now = after.at(key);
    auto it = last.find(key);
    if (it == last.end()) {
      EXPECT_EQ(now, old) << "unrequested key " << key;
      continue;
    }
    const S given = scores[it->second];
    switch (Strategy) {
      case EvictStrategy::kLfu:
        EXPECT_EQ(now, old + given) << "key " << key;
        break;
      case EvictStrategy::kEpochLfu:
        EXPECT_EQ(now, (kEpoch2 << 32) | ((old & 0xffffffffu) + given))
            << "key " << key;
        break;
      case EvictStrategy::kCustomized:
        EXPECT_EQ(now, given) << "key " << key;
        break;
      case EvictStrategy::kLru:
        EXPECT_GT(now, max_before) << "key " << key;
        break;
      case EvictStrategy::kEpochLru:
        EXPECT_EQ(now >> 32, kEpoch2) << "key " << key;
        EXPECT_EQ(old >> 32, kEpoch1) << "key " << key;
        break;
    }
  }
}

TEST_P(FindAndAssignScores, OneUpdatePerDistinctHitForEveryStrategy) {
  OneUpdatePerDistinctHit<EvictStrategy::kLru>(GetParam());
  OneUpdatePerDistinctHit<EvictStrategy::kLfu>(GetParam());
  OneUpdatePerDistinctHit<EvictStrategy::kEpochLru>(GetParam());
  OneUpdatePerDistinctHit<EvictStrategy::kEpochLfu>(GetParam());
  OneUpdatePerDistinctHit<EvictStrategy::kCustomized>(GetParam());
}

// The constant variant assigns one score to every found key and, on request,
// writes it at every index; unique and non-unique batches agree.
TEST_P(FindAndAssignScores, ConstantScore) {
  const bool api_lock = GetParam();
  constexpr size_t dim = 32;
  for (bool unique_key : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "unique_key " << unique_key);
    Table<EvictStrategy::kCustomized> table;
    table.init(Options(128 * 32, dim, api_lock));
    const auto resident_keys = Range(1, 3000);
    const std::vector<S> initial(resident_keys.size(), 10);
    Fill(table, resident_keys, dim, &initial);
    const std::unordered_set<K> resident(resident_keys.begin(),
                                         resident_keys.end());
    std::mt19937_64 rng(Seed());
    std::vector<K> keys;
    if (unique_key) {
      keys = Range(1500, 3000);  // half hits, half misses
      keys.push_back(nv::merlin::DEFAULT_EMPTY_KEY);
    } else {
      keys.insert(keys.end(), 3000, 7);
      keys.insert(keys.end(), 500, 777777);
      keys.insert(keys.end(), 20, nv::merlin::DEFAULT_RECLAIM_KEY);
      for (int i = 0; i < 6000; ++i) keys.push_back(1 + rng() % 6000);
    }
    std::shuffle(keys.begin(), keys.end(), rng);
    const S constant = 123456789;
    std::vector<S> assigned;
    const auto out =
        Call(table, keys, dim, nullptr, unique_key, &constant, &assigned);
    ExpectRows(keys, out, resident, dim, dim);
    EXPECT_EQ(assigned, std::vector<S>(keys.size(), constant));
    const auto after = ExportScores(table, dim);
    ASSERT_EQ(after.size(), resident.size());
    const auto last = LastOccurrence(keys);
    for (K key : resident_keys)
      EXPECT_EQ(after.at(key), last.count(key) ? constant : 10) << key;
    // Without the output array.
    const S second = constant + 1;
    const auto out2 = Call(table, keys, dim, nullptr, unique_key, &second);
    ExpectRows(keys, out2, resident, dim, dim);
    const auto after2 = ExportScores(table, dim);
    for (K key : resident_keys)
      EXPECT_EQ(after2.at(key), last.count(key) ? second : 10) << key;
  }
  Table<EvictStrategy::kLru> lru;
  lru.init(Options(128 * 4, dim, api_lock));
  Dev<K> k(1);
  Dev<V> v(dim);
  Dev<bool> f(1);
  EXPECT_ANY_THROW(lru.find_and_assign_scores_constant(1, k.p, v.p, f.p, 1));
}

// n = 0 needs no buffers; batches of only reserved keys change nothing.
TEST_P(FindAndAssignScores, EmptyBatchAndReservedKeys) {
  const bool api_lock = GetParam();
  constexpr size_t dim = 4;
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(128 * 4, dim, api_lock));
  const auto resident_keys = Range(1, 100);
  const std::vector<S> initial(resident_keys.size(), 10);
  Fill(table, resident_keys, dim, &initial);
  table.find_and_assign_scores(0, nullptr, nullptr, nullptr, nullptr, 0, false);
  table.find_and_assign_scores_constant(0, nullptr, nullptr, nullptr, 1,
                                        nullptr, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<K> keys;
  for (int i = 0; i < 40; ++i) {
    keys.push_back(nv::merlin::DEFAULT_EMPTY_KEY);
    keys.push_back(nv::merlin::DEFAULT_RECLAIM_KEY);
    keys.push_back(nv::merlin::DEFAULT_LOCKED_KEY);
    keys.push_back(nv::merlin::DEFAULT_RESERVED_KEY_MASK);
  }
  std::vector<S> scores(keys.size(), 99);
  for (bool unique_key : {false, true}) {
    const auto out = Call(table, keys, dim, &scores, unique_key);
    ExpectRows(keys, out, {}, dim, dim);
  }
  const auto after = ExportScores(table, dim);
  ASSERT_EQ(after.size(), resident_keys.size());
  for (const auto& kv : after) EXPECT_EQ(kv.second, 10);
}

// With unique keys the result matches find and every hit takes its score.
TEST_P(FindAndAssignScores, UniqueKeysMatchFind) {
  const bool api_lock = GetParam();
  constexpr size_t dim = 32;
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(128 * 128, dim, api_lock));
  const auto resident_keys = Range(1, 7000);
  const std::vector<S> initial(resident_keys.size(), 10);
  Fill(table, resident_keys, dim, &initial);
  auto keys = Range(3001, 8000);  // 4000 hits, 4000 misses
  std::mt19937_64 rng(Seed());
  std::shuffle(keys.begin(), keys.end(), rng);
  std::vector<S> scores(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) scores[i] = 50 + i;

  Dev<K> k(keys);
  Dev<V> ref(keys.size() * dim);
  Dev<bool> rf(keys.size());
  table.find(keys.size(), k.p, ref.p, rf.p, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out = Call(table, keys, dim, &scores, true);
  const auto ref_rows = ref.get();
  const auto ref_found = rf.get();
  for (size_t i = 0; i < keys.size(); ++i) {
    ASSERT_EQ(bool(out.found[i]), bool(ref_found[i])) << i;
    if (ref_found[i])
      ASSERT_EQ(0, std::memcmp(&out.rows[i * dim], &ref_rows[i * dim],
                               dim * sizeof(V)))
          << i;
  }
  const auto after = ExportScores(table, dim);
  std::unordered_map<K, S> given;
  for (size_t i = 0; i < keys.size(); ++i) given[keys[i]] = scores[i];
  for (K key : resident_keys)
    EXPECT_EQ(after.at(key), given.count(key) ? given[key] : 10) << key;
}

// Rows that are not a multiple of 16 bytes, and a misaligned output, take
// the element-wise copy.
TEST_P(FindAndAssignScores, OddDimensionsAndMisalignedOutput) {
  const bool api_lock = GetParam();
  for (size_t dim : {size_t(1), size_t(7), size_t(32), size_t(130)}) {
    for (size_t offset : {size_t(0), size_t(4)}) {
      SCOPED_TRACE(::testing::Message()
                   << "dim " << dim << " offset " << offset);
      Table<EvictStrategy::kCustomized> table;
      table.init(Options(128 * 16, dim, api_lock));
      const auto resident_keys = Range(1, 1500);
      const std::vector<S> initial(resident_keys.size(), 10);
      Fill(table, resident_keys, dim, &initial);
      const std::unordered_set<K> resident(resident_keys.begin(),
                                           resident_keys.end());
      std::mt19937_64 rng(Seed() + dim);
      std::vector<K> keys;
      keys.insert(keys.end(), 300, 4);
      for (int i = 0; i < 3000; ++i) keys.push_back(1 + rng() % 3000);
      std::shuffle(keys.begin(), keys.end(), rng);
      std::vector<S> scores(keys.size());
      for (size_t i = 0; i < keys.size(); ++i) scores[i] = 20 + i;
      const auto out =
          Call(table, keys, dim, &scores, false, nullptr, nullptr, offset);
      ExpectRows(keys, out, resident, dim, dim);
      const auto after = ExportScores(table, dim);
      const auto last = LastOccurrence(keys);
      for (K key : resident_keys) {
        auto it = last.find(key);
        EXPECT_EQ(after.at(key), it == last.end() ? 10 : scores[it->second]);
      }
    }
  }
}

// A full table and a batch of 2^21 keys of which about half repeat, and a
// table that grew by reserve() before the call.
TEST_P(FindAndAssignScores, LargeSkewedBatch) {
  const bool api_lock = GetParam();
  constexpr size_t dim = 32;
  constexpr size_t capacity = size_t(1) << 18;
  Table<EvictStrategy::kCustomized> table;
  auto options = Options(capacity / 2, dim, api_lock);
  options.max_capacity = capacity;
  options.max_hbm_for_vectors = capacity * dim * sizeof(V);
  table.init(options);
  table.reserve(capacity);
  ASSERT_EQ(table.capacity(), capacity);
  // Fill to about 90% with distinct keys; some may be refused at full
  // buckets, so read the residents back.
  const auto candidates = Range(1, capacity * 9 / 10);
  {
    std::vector<V> rows(candidates.size() * dim);
    for (size_t i = 0; i < candidates.size(); ++i)
      for (size_t j = 0; j < dim; ++j)
        rows[i * dim + j] = Row(candidates[i], j);
    std::vector<S> s(candidates.size(), 10);
    Dev<K> k(candidates);
    Dev<V> v(rows);
    Dev<S> ds(s);
    table.insert_or_assign(candidates.size(), k.p, v.p, ds.p, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  const auto before = ExportScores(table, dim);
  std::unordered_set<K> resident;
  for (const auto& kv : before) resident.insert(kv.first);

  std::mt19937_64 rng(Seed());
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const size_t n = size_t(1) << 21;
  std::vector<K> keys(n);
  for (auto& key : keys) {
    const double x = u(rng);
    // A quarter of the requests fall on 64 hot keys, the rest spread over
    // twice the resident range (so about half of them miss).
    key = x < 0.25 ? 1 + static_cast<K>(64 * u(rng))
                   : 1 + rng() % (capacity * 9 / 5);
  }
  std::vector<S> scores(n);
  for (size_t i = 0; i < n; ++i) scores[i] = 1000 + i;
  const auto out = Call(table, keys, dim, &scores, false);
  ExpectRows(keys, out, resident, dim, dim);
  const auto after = ExportScores(table, dim);
  ASSERT_EQ(after.size(), resident.size());
  const auto last = LastOccurrence(keys);
  size_t mismatches = 0;
  for (K key : resident) {
    auto it = last.find(key);
    const S expected = it == last.end() ? 10 : scores[it->second];
    if (after.at(key) != expected && ++mismatches < 8)
      ADD_FAILURE() << "key " << key << " score " << after.at(key);
  }
  EXPECT_EQ(mismatches, 0u);
  // The constant variant on the same batch.
  const S constant = 7777777;
  std::vector<S> assigned;
  const auto out2 =
      Call(table, keys, dim, nullptr, false, &constant, &assigned);
  ExpectRows(keys, out2, resident, dim, dim);
  EXPECT_EQ(assigned, std::vector<S>(n, constant));
  const auto after2 = ExportScores(table, dim);
  for (K key : resident)
    EXPECT_EQ(after2.at(key), last.count(key) ? constant : 10) << key;
}

// Fills a missed row with a key-derived pattern and counts the calls.
struct FillMiss {
  unsigned long long* calls;
  template <class Tile>
  __device__ void operator()(const Tile& g, size_t, const K& key, V* row,
                             size_t dim) const {
    for (size_t j = g.thread_rank(); j < dim; j += g.size())
      row[j] = -1.0f - Row(key, j);
    if (g.thread_rank() == 0) atomicAdd(calls, 1ULL);
  }
};

// The miss handler runs once for every missed, non-reserved occurrence (also
// for repeats served by broadcast), and founds still report the miss.
TEST_P(FindAndAssignScores, MissHandlerFillsEveryMissedOccurrence) {
  const bool api_lock = GetParam();
  std::mt19937_64 rng(Seed());
  // dim 7 copies rows element-wise; dim 32 copies 16-byte vectors.
  for (size_t dim : {size_t(7), size_t(32)}) {
    Table<EvictStrategy::kCustomized> table;
    table.init(Options(128 * 32, dim, api_lock));
    const auto resident_keys = Range(1, 2000);
    const std::vector<S> initial(resident_keys.size(), 10);
    Fill(table, resident_keys, dim, &initial);
    const std::unordered_set<K> resident(resident_keys.begin(),
                                         resident_keys.end());
    for (bool constant : {false, true}) {
      for (bool unique_key : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "dim " << dim << " constant " << constant
                     << " unique_key " << unique_key);
        std::vector<K> keys;
        if (unique_key) {
          keys = Range(1001, 2000);
        } else {
          keys.insert(keys.end(), 700, 5);
          keys.insert(keys.end(), 900, 654321);
          for (int i = 0; i < 4000; ++i) keys.push_back(1 + rng() % 4000);
        }
        keys.insert(keys.end(), 3, nv::merlin::DEFAULT_EMPTY_KEY);
        std::shuffle(keys.begin(), keys.end(), rng);
        const size_t n = keys.size();
        std::vector<S> scores(n);
        for (size_t i = 0; i < n; ++i) scores[i] = 500 + i;
        Dev<K> k(keys);
        Dev<V> v(n * dim);
        Dev<bool> f(n);
        Dev<S> ds(scores);
        Dev<S> assigned(n);
        Dev<unsigned long long> calls(1);
        CUDA_CHECK(cudaMemset(v.p, kUntouched, n * dim * sizeof(V)));
        CUDA_CHECK(cudaMemset(calls.p, 0, sizeof(unsigned long long)));
        const FillMiss miss{calls.p};
        if (constant)
          table.find_and_assign_scores_constant(
              n, k.p, v.p, f.p, S(99), assigned.p, 0, unique_key, miss);
        else
          table.find_and_assign_scores(n, k.p, v.p, f.p, ds.p, 0, unique_key,
                                       miss);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto rows = v.get();
        const auto found = f.get();
        size_t missed = 0, failures = 0;
        for (size_t i = 0; i < n && failures < 8; ++i) {
          const K key = keys[i];
          const bool hit = !IsReserved(key) && resident.count(key);
          bool ok = bool(found[i]) == hit;
          for (size_t j = 0; ok && j < dim; ++j) {
            if (hit) {
              ok = rows[i * dim + j] == Row(key, j);
            } else if (!IsReserved(key)) {
              ok = rows[i * dim + j] == -1.0f - Row(key, j);
            } else {
              unsigned char b[sizeof(V)];
              std::memcpy(b, &rows[i * dim + j], sizeof(V));
              for (unsigned char c : b) ok = ok && c == kUntouched;
            }
          }
          if (!hit && !IsReserved(key)) ++missed;
          if (!ok && ++failures)
            ADD_FAILURE() << "index " << i << " key " << key;
        }
        EXPECT_EQ(calls.get()[0], missed);
        const auto after = ExportScores(table, dim);
        const auto last = LastOccurrence(keys);
        for (K key : resident_keys) {
          auto it = last.find(key);
          const S want = it == last.end()
                             ? after.at(key)
                             : (constant ? 99 : scores[it->second]);
          EXPECT_EQ(after.at(key), want) << key;
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(ApiLock, FindAndAssignScores, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Locked" : "Unlocked";
                         });

// Unsupported layouts throw before touching any buffer.
TEST(FindAndAssignScoresLayout, RejectsUnsupportedLayouts) {
  constexpr size_t dim = 8;
  Dev<K> k(std::vector<K>{1});
  Dev<V> v(dim);
  Dev<bool> f(1);
  Dev<S> s(std::vector<S>{1});
  {
    Table<EvictStrategy::kCustomized> t;
    t.init(Options(64 * 8, dim, true, 64));
    EXPECT_ANY_THROW(t.find_and_assign_scores(1, k.p, v.p, f.p, s.p));
  }
  {
    Table<EvictStrategy::kCustomized> t;
    auto o = Options(128 * 8, dim, true);
    o.max_hbm_for_vectors = 0;  // values in host memory
    t.init(o);
    EXPECT_ANY_THROW(t.find_and_assign_scores(1, k.p, v.p, f.p, s.p));
  }
  {
    Table<EvictStrategy::kCustomized> t;
    auto o = Options(128 * 8, dim, true);
    o.table_mode = nv::merlin::TableMode::kMemory;
    o.max_hbm_for_vectors = 0;
    t.init(o);
    EXPECT_ANY_THROW(t.find_and_assign_scores(1, k.p, v.p, f.p, s.p));
  }
}

// With the API lock, readers on two streams and a writer on a third never
// see a torn row: every found row holds one version of its key.
TEST(FindAndAssignScoresConcurrency, LockedReadersAndWriterOnStreams) {
  constexpr size_t dim = 32;
  constexpr K kKeys = 4096;
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(128 * 64, dim, true));
  auto encode = [](K key, S version) {
    return V((key << 10) | (version & 1023));
  };
  const std::vector<K> all_keys = Range(1, kKeys);
  Dev<K> wk(all_keys);
  Dev<V> wv(kKeys * dim);
  Dev<S> ws(kKeys);
  std::vector<V> rows(kKeys * dim);
  std::vector<S> scores(kKeys);
  auto write = [&](S version, cudaStream_t stream) {
    for (size_t i = 0; i < kKeys; ++i) {
      scores[i] = version;
      for (size_t j = 0; j < dim; ++j)
        rows[i * dim + j] = encode(all_keys[i], version);
    }
    CUDA_CHECK(cudaMemcpyAsync(wv.p, rows.data(), rows.size() * sizeof(V),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.p, scores.data(), kKeys * sizeof(S),
                               cudaMemcpyHostToDevice, stream));
    table.insert_or_assign(kKeys, wk.p, wv.p, ws.p, stream, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  };
  write(1, 0);
  std::atomic<bool> stop{false};
  std::atomic<int> torn{0}, misses{0};
  auto reader = [&](unsigned seed) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::mt19937_64 rng(seed);
    const size_t n = 20000;
    Dev<K> k(n);
    Dev<V> v(n * dim);
    Dev<bool> f(n);
    Dev<S> s(n);
    std::vector<K> keys(n);
    std::vector<S> scores(n, 0);
    std::vector<V> rows(n * dim);
    std::unique_ptr<bool[]> found(new bool[n]);
    for (int round = 0; round < 40; ++round) {
      for (auto& key : keys) key = (rng() % 4 == 0) ? 1 : 1 + rng() % kKeys;
      CUDA_CHECK(cudaMemcpyAsync(k.p, keys.data(), n * sizeof(K),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(s.p, scores.data(), n * sizeof(S),
                                 cudaMemcpyHostToDevice, stream));
      table.find_and_assign_scores(n, k.p, v.p, f.p, s.p, stream, false);
      CUDA_CHECK(cudaMemcpyAsync(rows.data(), v.p, n * dim * sizeof(V),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(
          cudaMemcpyAsync(found.get(), f.p, n, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (size_t i = 0; i < n; ++i) {
        if (!found[i]) {
          ++misses;
          continue;
        }
        const V first = rows[i * dim];
        bool ok = (static_cast<K>(first) >> 10) == keys[i];
        for (size_t j = 1; ok && j < dim; ++j) ok = rows[i * dim + j] == first;
        if (!ok) ++torn;
      }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
  };
  std::thread writer([&] {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    for (S version = 2; !stop.load(); ++version) write(version, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
  std::thread r1(reader, Seed()), r2(reader, Seed() + 1);
  r1.join();
  r2.join();
  stop = true;
  writer.join();
  EXPECT_EQ(torn.load(), 0);
  EXPECT_EQ(misses.load(), 0);
}

// Without the API lock, readers on two streams that share hot keys lock each
// key's slot in turn; both finish with correct results.
TEST(FindAndAssignScoresConcurrency, UnlockedReadersShareHotKeys) {
  constexpr size_t dim = 32;
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(128 * 64, dim, false));
  const auto resident_keys = Range(1, 5000);
  const std::vector<S> initial(resident_keys.size(), 10);
  Fill(table, resident_keys, dim, &initial);
  const std::unordered_set<K> resident(resident_keys.begin(),
                                       resident_keys.end());
  auto reader = [&](unsigned seed) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::mt19937_64 rng(seed);
    for (int round = 0; round < 20; ++round) {
      std::vector<K> keys;
      keys.insert(keys.end(), 3000, 1 + round % 3);
      for (int i = 0; i < 7000; ++i) keys.push_back(1 + rng() % 6000);
      std::shuffle(keys.begin(), keys.end(), rng);
      std::vector<S> scores(keys.size(), 20 + round);
      const auto out =
          Call(table, keys, dim, &scores, false, nullptr, nullptr, 0, stream);
      ExpectRows(keys, out, resident, dim, dim);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
  };
  std::thread r1(reader, Seed()), r2(reader, Seed() + 1);
  r1.join();
  r2.join();
  const auto after = ExportScores(table, dim);
  EXPECT_EQ(after.size(), resident.size());
}

}  // namespace
