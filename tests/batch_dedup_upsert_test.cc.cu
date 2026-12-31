/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */

// Non-unique insert_or_assign through the batch deduplication front-end:
// the last occurrence of every key supplies its value and score, and every
// key occupies at most one slot. LFU-family strategies and tables without
// the API lock keep the claim-based path.

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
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

constexpr K kEmpty = nv::merlin::DEFAULT_EMPTY_KEY;

unsigned Seed() {
  unsigned seed = ::testing::GTEST_FLAG(random_seed);
  return seed ? seed : 42;
}

TableOptions Options(size_t capacity, size_t dim, size_t bucket = 128,
                     bool api_lock = true) {
  TableOptions o;
  o.init_capacity = o.max_capacity = capacity;
  o.max_bucket_size = bucket;
  o.dim = dim;
  o.max_hbm_for_vectors = capacity * dim * sizeof(V);
  o.api_lock = api_lock;
  return o;
}

// Every element of an occurrence's vector identifies that occurrence.
// Versions stay below 2^22, so the encoding is exact in FP32.
V Encode(S version, size_t j) { return V((version << 2) | (j & 3)); }

struct DeviceBatch {
  size_t n;
  size_t dim;
  K* k = nullptr;
  V* v = nullptr;
  S* s = nullptr;
  bool* f = nullptr;
  DeviceBatch(size_t count, size_t width) : n(count), dim(width) {
    CUDA_CHECK(cudaMalloc(&k, std::max<size_t>(n, 1) * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&v, std::max<size_t>(n, 1) * dim * sizeof(V)));
    CUDA_CHECK(cudaMalloc(&s, std::max<size_t>(n, 1) * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&f, std::max<size_t>(n, 1) * sizeof(bool)));
  }
  ~DeviceBatch() {
    cudaFree(k);
    cudaFree(v);
    cudaFree(s);
    cudaFree(f);
  }
  DeviceBatch(const DeviceBatch&) = delete;
  DeviceBatch& operator=(const DeviceBatch&) = delete;
};

// One request: keys, and the version (and, for customized tables, score) of
// every occurrence.
struct Request {
  std::vector<K> keys;
  std::vector<S> versions;
  size_t dim;
  DeviceBatch dev;
  Request(std::vector<K> k, std::vector<S> ver, size_t width)
      : keys(std::move(k)),
        versions(std::move(ver)),
        dim(width),
        dev(keys.size(), width) {
    std::vector<V> values(keys.size() * dim);
    for (size_t i = 0; i < keys.size(); ++i)
      for (size_t j = 0; j < dim; ++j)
        values[i * dim + j] = Encode(versions[i], j);
    CUDA_CHECK(cudaMemcpy(dev.k, keys.data(), keys.size() * sizeof(K),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.v, values.data(), values.size() * sizeof(V),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev.s, versions.data(), versions.size() * sizeof(S),
                          cudaMemcpyHostToDevice));
  }
  // Last occurrence of every non-reserved key.
  std::unordered_map<K, size_t> last() const {
    std::unordered_map<K, size_t> out;
    for (size_t i = 0; i < keys.size(); ++i)
      if (keys[i] < nv::merlin::DEFAULT_RESERVED_KEY_MASK) out[keys[i]] = i;
    return out;
  }
  // The caller's keys must survive the call unchanged.
  void expect_keys_unchanged() const {
    std::vector<K> now(keys.size());
    CUDA_CHECK(cudaMemcpy(now.data(), dev.k, now.size() * sizeof(K),
                          cudaMemcpyDeviceToHost));
    EXPECT_EQ(now, keys);
  }
};

struct Resident {
  std::vector<K> k;
  std::vector<V> v;
  std::vector<S> s;
};

// Exports the whole table and checks one slot per key and a matching size.
template <class T>
Resident ExportUnique(T& table, size_t dim) {
  const size_t capacity = table.capacity();
  DeviceBatch out(capacity, dim);
  const size_t count = table.export_batch(capacity, 0, out.k, out.v, out.s, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  EXPECT_EQ(count, table.size(0));
  Resident r{std::vector<K>(count), std::vector<V>(count * dim),
             std::vector<S>(count)};
  CUDA_CHECK(
      cudaMemcpy(r.k.data(), out.k, count * sizeof(K), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.v.data(), out.v, count * dim * sizeof(V),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(r.s.data(), out.s, count * sizeof(S), cudaMemcpyDeviceToHost));
  std::unordered_set<K> seen;
  for (K key : r.k) {
    EXPECT_TRUE(seen.insert(key).second) << "duplicate resident " << key;
    EXPECT_LT(key, nv::merlin::DEFAULT_RESERVED_KEY_MASK);
  }
  return r;
}

// Finds every distinct key of `req` and checks the last occurrence's value
// and, if `exact_scores`, its score.
template <class T>
void ExpectLastOccurrence(T& table, const Request& req, bool exact_scores,
                          cudaStream_t stream = 0) {
  const auto last = req.last();
  std::vector<K> keys;
  for (const auto& kv : last) keys.push_back(kv.first);
  DeviceBatch q(keys.size(), req.dim);
  CUDA_CHECK(cudaMemcpyAsync(q.k, keys.data(), keys.size() * sizeof(K),
                             cudaMemcpyHostToDevice, stream));
  table.find(keys.size(), q.k, q.v, q.f, q.s, stream);
  std::vector<V> values(keys.size() * req.dim);
  std::vector<S> scores(keys.size());
  std::unique_ptr<bool[]> found(new bool[keys.size()]);
  CUDA_CHECK(cudaMemcpyAsync(values.data(), q.v, values.size() * sizeof(V),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(scores.data(), q.s, scores.size() * sizeof(S),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(found.get(), q.f, keys.size() * sizeof(bool),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  size_t failures = 0;
  for (size_t i = 0; i < keys.size() && failures < 8; ++i) {
    const S version = req.versions[last.at(keys[i])];
    bool ok = found[i];
    for (size_t j = 0; ok && j < req.dim; ++j)
      ok = values[i * req.dim + j] == Encode(version, j);
    if (exact_scores) ok = ok && scores[i] == version;
    if (!ok) {
      ++failures;
      ADD_FAILURE() << "key " << keys[i] << " found " << found[i]
                    << " expected version " << version << " got value "
                    << values[i * req.dim] << " score " << scores[i];
    }
  }
}

// Uniform draws with replacement from a range several times the batch.
std::vector<K> UniformKeys(size_t n, K range, std::mt19937_64& rng) {
  std::vector<K> keys(n);
  for (auto& k : keys) k = 1 + rng() % range;
  return keys;
}

// Most occurrences fall on a few hot keys, with a uniform tail.
std::vector<K> SkewedKeys(size_t n, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<K> keys(n);
  for (auto& k : keys) {
    if (u(rng) < 0.9) {
      const double x = u(rng);
      k = 1 + static_cast<K>(64 * x * x * x);  // 64 hot keys, skewed
    } else {
      k = 1000 + rng() % 100000;
    }
  }
  return keys;
}

std::vector<S> Versions(size_t n, S base) {
  std::vector<S> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = base + i;
  return v;
}

double RepeatFraction(const std::vector<K>& keys) {
  std::unordered_set<K> distinct(keys.begin(), keys.end());
  return 1.0 - double(distinct.size()) / double(keys.size());
}

template <int Strategy>
void RunDistribution(bool skewed, size_t dim, size_t bucket) {
  SCOPED_TRACE(testing::Message() << "skewed=" << skewed << " dim=" << dim
                                  << " bucket=" << bucket);
  constexpr size_t capacity = 1 << 17;
  constexpr size_t n = 1 << 14;
  constexpr bool customized = Strategy == EvictStrategy::kCustomized;
  Table<Strategy> table;
  table.init(Options(capacity, dim, bucket));
  table.set_global_epoch(5);
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  std::mt19937_64 rng(Seed() * 7919u + dim * 31 + bucket + skewed);
  std::unordered_set<K> distinct;
  for (int round = 0; round < 3; ++round) {
    auto keys = skewed ? SkewedKeys(n, rng) : UniformKeys(n, 160000, rng);
    if (round == 2) {
      // Re-send earlier keys, so most occurrences update residents.
      std::vector<K> before(distinct.begin(), distinct.end());
      for (size_t i = 0; i < n; ++i) keys[i] = before[rng() % before.size()];
    }
    for (size_t i = 0; i < n; i += 97) keys[i] = kEmpty;
    const double repeats = RepeatFraction(keys);
    if (round == 2) {
      EXPECT_GT(repeats, 0.1);
    } else if (!skewed) {
      EXPECT_GT(repeats, 0.01);
      EXPECT_LT(repeats, 0.25);
    } else {
      EXPECT_GT(repeats, 0.5);
    }
    Request req(keys, Versions(n, 1 + round * 70000), dim);
    for (K k : keys)
      if (k != kEmpty) distinct.insert(k);
    table.insert_or_assign(n, req.dev.k, req.dev.v,
                           customized ? req.dev.s : nullptr, stream, false);
    ExpectLastOccurrence(table, req, customized, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    req.expect_keys_unchanged();
    EXPECT_EQ(table.size(stream), distinct.size());
  }
  Resident r = ExportUnique(table, dim);
  EXPECT_EQ(r.k.size(), distinct.size());
  CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace

TEST(BatchDedupUpsertTest, UniformBatchesWithFewRepeatsKeepLastOccurrence) {
  // Dimensions 4, 16, 32 and 64 select TLPv1, packed TLPv2 (LRU) and TLPv2;
  // 132 exceeds TLPv2 and takes the tile-based unique kernel.
  for (size_t dim : {4u, 16u, 32u, 64u, 132u}) {
    RunDistribution<EvictStrategy::kCustomized>(false, dim, 128);
    RunDistribution<EvictStrategy::kLru>(false, dim, 128);
  }
  for (size_t bucket : {64u, 256u}) {
    RunDistribution<EvictStrategy::kCustomized>(false, 32, bucket);
  }
}

TEST(BatchDedupUpsertTest, SkewedBatchesWithManyRepeatsKeepLastOccurrence) {
  for (size_t dim : {16u, 32u, 132u}) {
    RunDistribution<EvictStrategy::kCustomized>(true, dim, 128);
    RunDistribution<EvictStrategy::kLru>(true, dim, 128);
    RunDistribution<EvictStrategy::kEpochLru>(true, dim, 128);
  }
}

namespace {
template <int Strategy>
void RunSameKey(size_t dim) {
  constexpr bool customized = Strategy == EvictStrategy::kCustomized;
  for (size_t n : {1u, 2u, 31u, 32u, 33u, 127u, 129u, 4099u, 70000u}) {
    SCOPED_TRACE(testing::Message() << "n=" << n << " dim=" << dim);
    Table<Strategy> table;
    table.init(Options(1024, dim));
    table.set_global_epoch(7);
    std::vector<K> keys(n, 12345);
    // Reserved keys anywhere, including after the last live occurrence.
    for (size_t i = 3; i < n; i += 7) keys[i] = kEmpty;
    if (n > 2) keys[n - 1] = nv::merlin::DEFAULT_LOCKED_KEY;
    Request req(keys, Versions(n, 1 + n % 1000), dim);
    table.insert_or_assign(n, req.dev.k, req.dev.v,
                           customized ? req.dev.s : nullptr, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(table.size(0), 1u);
    ExpectLastOccurrence(table, req, customized);
    Resident r = ExportUnique(table, dim);
    ASSERT_EQ(r.k.size(), 1u);
    if (Strategy == EvictStrategy::kEpochLru) EXPECT_EQ(r.s[0] >> 32, 7u);
    if (Strategy == EvictStrategy::kLru) EXPECT_GT(r.s[0], 0u);
    req.expect_keys_unchanged();
  }
}
}  // namespace

TEST(BatchDedupUpsertTest, SameKeyWithDifferentValuesLastOccurrenceWins) {
  for (size_t dim : {16u, 32u, 132u}) {
    RunSameKey<EvictStrategy::kCustomized>(dim);
    RunSameKey<EvictStrategy::kLru>(dim);
    RunSameKey<EvictStrategy::kEpochLru>(dim);
  }
}

namespace {
// Fills a small table well past capacity. Each resident key must hold the
// last occurrence from the most recent batch that contained it.
// With `hot_buckets` > 0, every key's home bucket is one of the first
// `hot_buckets` buckets, so those buckets overflow while the table's load
// stays low.
template <int Strategy>
void RunEviction(size_t dim, size_t capacity, size_t hot_buckets = 0) {
  SCOPED_TRACE(testing::Message() << "dim=" << dim << " capacity=" << capacity
                                  << " hot_buckets=" << hot_buckets);
  constexpr bool customized = Strategy == EvictStrategy::kCustomized;
  Table<Strategy> table;
  table.init(Options(capacity, dim));
  table.set_global_epoch(9);
  std::mt19937_64 rng(Seed() + dim + capacity + hot_buckets);
  const size_t room = hot_buckets ? hot_buckets * 128 : capacity;
  std::vector<K> pool;
  for (K key = 1; hot_buckets && pool.size() < 4 * room; ++key) {
    if (nv::merlin::Murmur3HashHost(key) % capacity / 128 < hot_buckets)
      pool.push_back(key);
  }
  std::unordered_map<K, S> expected;  // key -> version of latest write
  for (int round = 0; round < 20; ++round) {
    const size_t n = 2 * room + 3;
    auto keys = UniformKeys(n, 4 * room, rng);
    if (hot_buckets)
      for (auto& k : keys) k = pool[k - 1];
    for (size_t i = 0; i < n; i += 13) keys[i] = kEmpty;
    // Newer rounds carry higher scores, so they displace older residents.
    Request req(keys, Versions(n, 1 + round * 70000), dim);
    table.insert_or_assign(n, req.dev.k, req.dev.v,
                           customized ? req.dev.s : nullptr, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const auto& kv : req.last())
      expected[kv.first] = req.versions[kv.second];
    Resident r = ExportUnique(table, dim);
    if (round > 0) EXPECT_EQ(r.k.size(), room) << "round " << round;
    size_t failures = 0;
    for (size_t i = 0; i < r.k.size() && failures < 8; ++i) {
      auto it = expected.find(r.k[i]);
      bool ok = it != expected.end();
      const S version = ok ? it->second : 0;
      for (size_t j = 0; ok && j < dim; ++j)
        ok = r.v[i * dim + j] == Encode(version, j);
      if (customized) ok = ok && r.s[i] == version;
      if (!ok) {
        ++failures;
        ADD_FAILURE() << "round " << round << " key " << r.k[i]
                      << " expected version " << version << " value "
                      << r.v[i * dim] << " score " << r.s[i];
      }
    }
    if (::testing::Test::HasFailure()) return;
  }
}
}  // namespace

TEST(BatchDedupUpsertTest, EvictionWithRepeatsKeepsOneSlotPerKey) {
  // Twenty calls also cross the seven-call kernel selection interval, so the
  // full-table rounds reach the pipeline kernel for 128-slot buckets.
  for (size_t dim : {4u, 32u, 132u}) {
    RunEviction<EvictStrategy::kCustomized>(dim, 1024);
    RunEviction<EvictStrategy::kLru>(dim, 1024);
  }
  RunEviction<EvictStrategy::kCustomized>(32, 384);  // non-power-of-two
}

TEST(BatchDedupUpsertTest, EvictionInFewBucketsOfALightTable) {
  // Two overflowing buckets in a table loaded below 4%: 64- to 256-byte rows
  // take the tile kernel with in-kernel election once the load is sampled.
  for (size_t dim : {16u, 32u, 64u}) {
    RunEviction<EvictStrategy::kCustomized>(dim, 128 * 64, 2);
    RunEviction<EvictStrategy::kLru>(dim, 128 * 64, 2);
    RunEviction<EvictStrategy::kEpochLru>(dim, 128 * 64, 2);
  }
}

TEST(BatchDedupUpsertTest, RefusedRepresentativeDoesNotAdmitEarlierScores) {
  // A full bucket of score-1000 residents: the batch's last occurrence of a
  // new key carries a lower score than an earlier one and is refused.
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(128, 32));
  std::vector<K> warm(128);
  for (size_t i = 0; i < 128; ++i) warm[i] = i + 1;
  Request fill(warm, std::vector<S>(128, 1000), 32);
  table.insert_or_assign(128, fill.dev.k, fill.dev.v, fill.dev.s, 0, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(table.size(0), 128u);
  Request req({500, 500, 500}, {2000, 3000, 10}, 32);
  table.insert_or_assign(3, req.dev.k, req.dev.v, req.dev.s, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  Resident r = ExportUnique(table, 32);
  ASSERT_EQ(r.k.size(), 128u);
  for (size_t i = 0; i < r.k.size(); ++i) {
    EXPECT_LE(r.k[i], 128u);
    EXPECT_EQ(r.s[i], 1000u);
  }
  // Reordered so that the admitted score comes last.
  Request admit({500, 500, 500}, {10, 3000, 2000}, 32);
  table.insert_or_assign(3, admit.dev.k, admit.dev.v, admit.dev.s, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  EXPECT_EQ(table.size(0), 128u);
  ExpectLastOccurrence(table, admit, true);
}

TEST(BatchDedupUpsertTest, IgnoredLfuStrategyUsesLastOccurrence) {
  // ignore_evict_strategy applies the customized policy on an LFU table.
  Table<EvictStrategy::kLfu> table;
  table.init(Options(4096, 32));
  std::mt19937_64 rng(Seed());
  auto keys = SkewedKeys(4099, rng);
  Request req(keys, Versions(keys.size(), 1), 32);
  table.insert_or_assign(keys.size(), req.dev.k, req.dev.v, req.dev.s, 0, false,
                         true);
  CUDA_CHECK(cudaDeviceSynchronize());
  ExpectLastOccurrence(table, req, true);
  EXPECT_EQ(table.size(0), req.last().size());
}

namespace {
template <int Strategy>
void RunLfu() {
  Table<Strategy> table;
  table.init(Options(8192, 32));
  table.set_global_epoch(3);
  std::mt19937_64 rng(Seed() + Strategy);
  auto keys = SkewedKeys(4099, rng);
  for (size_t i = 0; i < keys.size(); i += 11) keys[i] = kEmpty;
  std::vector<S> increments(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) increments[i] = 1 + i % 5;
  std::unordered_map<K, S> sum;
  for (size_t i = 0; i < keys.size(); ++i)
    if (keys[i] != kEmpty) sum[keys[i]] += 2 * increments[i];
  Request req(keys, increments, 32);
  for (int r = 0; r < 2; ++r)
    table.insert_or_assign(keys.size(), req.dev.k, req.dev.v, req.dev.s, 0,
                           false);
  CUDA_CHECK(cudaDeviceSynchronize());
  Resident res = ExportUnique(table, 32);
  ASSERT_EQ(res.k.size(), sum.size());
  for (size_t i = 0; i < res.k.size(); ++i) {
    const S total = sum.at(res.k[i]);
    if (Strategy == EvictStrategy::kLfu) {
      EXPECT_EQ(res.s[i], total) << res.k[i];
    } else {
      EXPECT_EQ(res.s[i], (S(3) << 32) | total) << res.k[i];
    }
  }
}
}  // namespace

TEST(BatchDedupUpsertTest, LfuStrategiesStillCountEveryOccurrence) {
  RunLfu<EvictStrategy::kLfu>();
  RunLfu<EvictStrategy::kEpochLfu>();
}

TEST(BatchDedupUpsertTest, TablesWithoutApiLockKeepOneSlotPerKey) {
  // The claim-based path admits any occurrence's version.
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(1024, 32, 128, false));
  std::mt19937_64 rng(Seed());
  for (int round = 0; round < 4; ++round) {
    auto keys = SkewedKeys(4099, rng);
    Request req(keys, Versions(keys.size(), 1 + round * 70000), 32);
    std::unordered_map<K, std::unordered_set<S>> allowed;
    for (size_t i = 0; i < keys.size(); ++i)
      allowed[keys[i]].insert(req.versions[i]);
    table.insert_or_assign(keys.size(), req.dev.k, req.dev.v, req.dev.s, 0,
                           false);
    CUDA_CHECK(cudaDeviceSynchronize());
    Resident r = ExportUnique(table, 32);
    for (size_t i = 0; i < r.k.size(); ++i) {
      auto it = allowed.find(r.k[i]);
      if (it == allowed.end()) continue;  // resident from an earlier round
      EXPECT_EQ(it->second.count(r.s[i]), 1u);
      for (size_t j = 0; j < 32; ++j)
        EXPECT_EQ(r.v[i * 32 + j], Encode(r.s[i], j));
    }
  }
}

TEST(BatchDedupUpsertTest, WorkspaceReuseAcrossBatchSizes) {
  // Grow and shrink the request so the pooled workspace is reused and
  // reallocated, with no synchronization between the calls.
  Table<EvictStrategy::kCustomized> table;
  table.init(Options(1 << 18, 32));
  std::mt19937_64 rng(Seed());
  std::vector<std::unique_ptr<Request>> requests;
  S base = 1;
  for (size_t n : {100u, 30000u, 7u, 65536u, 1u, 513u}) {
    auto keys = UniformKeys(n, 3 * n + 1, rng);
    requests.emplace_back(new Request(keys, Versions(n, base), 32));
    base += n;
    auto& req = *requests.back();
    table.insert_or_assign(n, req.dev.k, req.dev.v, req.dev.s, 0, false);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  // Later requests overwrite keys of earlier ones; replay the oracle.
  std::unordered_map<K, S> expected;
  for (auto& req : requests)
    for (const auto& kv : req->last())
      expected[kv.first] = req->versions[kv.second];
  Resident r = ExportUnique(table, 32);
  ASSERT_EQ(r.k.size(), expected.size());
  for (size_t i = 0; i < r.k.size(); ++i) {
    ASSERT_TRUE(expected.count(r.k[i]));
    EXPECT_EQ(r.s[i], expected[r.k[i]]);
    EXPECT_EQ(r.v[i * 32], Encode(expected[r.k[i]], 0));
  }
}

namespace {
// Reserved keys live in process-wide constant memory; table init with the
// default start bit leaves them unchanged, so restore them explicitly.
void RestoreDefaultReservedKeys() {
  using namespace nv::merlin;
  const uint64_t empty = DEFAULT_EMPTY_KEY, reclaim = DEFAULT_RECLAIM_KEY,
                 locked = DEFAULT_LOCKED_KEY,
                 reserved = DEFAULT_RESERVED_KEY_MASK,
                 vacant = DEFAULT_VACANT_KEY_MASK;
  CUDA_CHECK(cudaMemcpyToSymbol(EMPTY_KEY, &empty, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemcpyToSymbol(RECLAIM_KEY, &reclaim, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemcpyToSymbol(LOCKED_KEY, &locked, sizeof(uint64_t)));
  CUDA_CHECK(
      cudaMemcpyToSymbol(RESERVED_KEY_MASK_1, &reserved, sizeof(uint64_t)));
  CUDA_CHECK(
      cudaMemcpyToSymbol(RESERVED_KEY_MASK_2, &reserved, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemcpyToSymbol(VACANT_KEY_MASK_1, &vacant, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemcpyToSymbol(VACANT_KEY_MASK_2, &vacant, sizeof(uint64_t)));
  EMPTY_KEY_CPU = DEFAULT_EMPTY_KEY;
}
}  // namespace

TEST(BatchDedupUpsertTest, CustomReservedRangeAdmitsAllOnesKey) {
  // With reserved bits moved, all-ones is a legal key; the set's empty marker
  // follows the table's reserved range and must not swallow it.
  TableOptions o = Options(1024, 32);
  o.reserved_key_start_bit = 4;
  {
    Table<EvictStrategy::kCustomized> table;
    table.init(o);
    const K custom_empty = nv::merlin::EMPTY_KEY_CPU;
    ASSERT_NE(custom_empty, kEmpty);
    const std::vector<K> keys = {kEmpty, 5,      kEmpty, custom_empty,
                                 5,      kEmpty, 9,      custom_empty};
    Request req(keys, Versions(keys.size(), 100), 32);
    table.insert_or_assign(keys.size(), req.dev.k, req.dev.v, req.dev.s, 0,
                           false);
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(table.size(0), 3u);
    const std::vector<K> query = {kEmpty, 5, 9};
    const std::vector<S> expected = {105, 104, 106};  // last occurrences
    DeviceBatch q(query.size(), 32);
    CUDA_CHECK(cudaMemcpy(q.k, query.data(), query.size() * sizeof(K),
                          cudaMemcpyHostToDevice));
    table.find(query.size(), q.k, q.v, q.f, q.s, 0);
    std::vector<V> values(query.size() * 32);
    std::vector<S> scores(query.size());
    bool found[3] = {false, false, false};
    CUDA_CHECK(cudaMemcpy(values.data(), q.v, values.size() * sizeof(V),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(scores.data(), q.s, scores.size() * sizeof(S),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(found, q.f, sizeof(found), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < query.size(); ++i) {
      EXPECT_TRUE(found[i]) << query[i];
      EXPECT_EQ(scores[i], expected[i]) << query[i];
      for (size_t j = 0; j < 32; ++j)
        EXPECT_EQ(values[i * 32 + j], Encode(expected[i], j));
    }
  }
  RestoreDefaultReservedKeys();
}
