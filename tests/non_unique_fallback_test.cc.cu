/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>
#include "merlin_hashtable.cuh"
using K = uint64_t;
using V = float;
using S = uint64_t;
using TableOptions = nv::merlin::HashTableOptions;
using EvictStrategy = nv::merlin::EvictStrategy;
namespace {
unsigned InputSeed() {
  unsigned seed = ::testing::GTEST_FLAG(random_seed);
  return seed ? seed : 42;
}
}  // namespace
#include <unordered_map>

namespace {
static_assert(sizeof(nv::merlin::Bucket<K, V, S>) == 32,
              "Bucket metadata should fit in a single 32-byte sector");

struct Batch {
  size_t n;
  size_t dim;
  K* k;
  V* v;
  S* s;
  bool* f;
  std::vector<K> hk;
  std::vector<V> hv;
  std::vector<S> hs;
  explicit Batch(size_t count, size_t width = 32)
      : n(count), dim(width), hk(n), hv(n * dim), hs(n) {
    CUDA_CHECK(cudaMalloc(&k, n * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&v, n * dim * sizeof(V)));
    CUDA_CHECK(cudaMalloc(&s, n * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&f, n));
  }
  ~Batch() {
    cudaFree(k);
    cudaFree(v);
    cudaFree(s);
    cudaFree(f);
  }
  void upload() {
    CUDA_CHECK(cudaMemcpy(k, hk.data(), n * sizeof(K), cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(v, hv.data(), n * dim * sizeof(V), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s, hs.data(), n * sizeof(S), cudaMemcpyHostToDevice));
    // Inputs must be visible before any nonblocking-stream worker starts.
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void shuffle_and_upload() {
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(InputSeed() ^ unsigned(n));
    std::shuffle(order.begin(), order.end(), rng);
    auto keys = hk;
    auto values = hv;
    auto scores = hs;
    uint64_t signature = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
      size_t at = order[i];
      hk[i] = keys[at];
      hs[i] = scores[at];
      std::copy_n(values.data() + at * dim, dim, hv.data() + i * dim);
      signature = (signature ^ hk[i]) * 1099511628211ull;
      signature = (signature ^ hs[i]) * 1099511628211ull;
    }
    std::printf("INPUT seed=%u n=%zu signature=%llu\n", InputSeed(), n,
                (unsigned long long)signature);
    upload();
  }
  void version_values() {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < dim; ++j) hv[i * dim + j] = V(hs[i] * dim + j);
  }
};
TableOptions opts(size_t cap = 128) {
  TableOptions o;
  o.init_capacity = o.max_capacity = cap;
  o.max_bucket_size = 128;
  o.dim = 32;
  o.max_hbm_for_vectors = cap * 32 * sizeof(V);
  o.api_lock = true;
  return o;
}
template <int Strategy>
using HT = nv::merlin::HashTable<K, V, S, Strategy>;
template <int Strategy>
void export_unique(HT<Strategy>& t, Batch& b, size_t& count) {
  count = t.export_batch(b.n, 0, b.k, b.v, b.s, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_GT(count, 0u);
  ASSERT_LE(count, b.n);
  ASSERT_EQ(count, t.size(0));
  CUDA_CHECK(
      cudaMemcpy(b.hk.data(), b.k, count * sizeof(K), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.hv.data(), b.v, count * 32 * sizeof(V),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(b.hs.data(), b.s, count * sizeof(S), cudaMemcpyDeviceToHost));
  std::unordered_set<K> seen;
  for (size_t i = 0; i < count; ++i) {
    ASSERT_TRUE(seen.insert(b.hk[i]).second);
    ASSERT_NE(b.hk[i], nv::merlin::EMPTY_KEY_CPU);
  }
}
}  // namespace

TEST(FallbackExtra, RepeatedKeysAcrossCapacityGrowth) {
  HT<EvictStrategy::kCustomized> table;
  TableOptions o = opts(512);
  o.init_capacity = 128;
  table.init(o);
  // Exercise all four claim words after growth, including the final bucket.
  Batch inputs(12), out(512);
  K key = 1;
  for (size_t bucket = 0; bucket < 4; ++bucket) {
    while ((nv::merlin::Murmur3HashHost(key) % 512) / 128 != bucket) ++key;
    std::fill_n(inputs.hk.begin() + bucket * 3, 3, key++);
  }
  for (size_t cap : {128u, 256u, 512u}) {
    if (cap != 128) table.reserve(cap, 0);
    ASSERT_EQ(table.capacity(), cap);
    std::fill(inputs.hs.begin(), inputs.hs.end(), S(cap));
    inputs.version_values();
    inputs.upload();
    table.insert_or_assign(inputs.n, inputs.k, inputs.v, inputs.s, 0, false);
    size_t count = 0;
    ASSERT_NO_FATAL_FAILURE(export_unique(table, out, count));
    ASSERT_EQ(count, 4u);
    for (size_t i = 0; i < count; ++i) {
      EXPECT_NE(std::find(inputs.hk.begin(), inputs.hk.end(), out.hk[i]),
                inputs.hk.end());
      EXPECT_EQ(out.hs[i], S(cap));
      for (size_t j = 0; j < out.dim; ++j)
        EXPECT_EQ(out.hv[i * out.dim + j], V(cap * out.dim + j));
    }
  }
}

TEST(FallbackExtra, RefreshDuplicateKeysAndNonWarpTails) {
  for (size_t n : {1u, 3u, 5u, 31u, 33u, 127u, 129u, 4099u}) {
    HT<EvictStrategy::kCustomized> t;
    t.init(opts());
    Batch init(128);
    for (size_t i = 0; i < 128; ++i) {
      init.hk[i] = i + 1;
      init.hs[i] = 1;
    }
    init.version_values();
    init.shuffle_and_upload();
    t.insert_or_assign(128, init.k, init.v, init.s, 0, false);
    for (unsigned seed : {42u, 43u, 44u}) {
      std::mt19937 rng(seed ^ InputSeed());
      Batch b(n);
      std::unordered_map<K, std::unordered_set<S>> allowed;
      for (size_t i = 0; i < n; ++i) {
        b.hk[i] = (i % 7 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + rng() % 16);
        b.hs[i] = S(seed * 10000 + i + 1);
        if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
          allowed[b.hk[i]].insert(b.hs[i]);
      }
      b.shuffle_and_upload();
      t.assign_scores(n, b.k, b.s, 0, false);
      CUDA_CHECK(cudaDeviceSynchronize());
      Batch e(128);
      size_t count = 0;
      export_unique(t, e, count);
      ASSERT_EQ(count, 128u);
      for (size_t i = 0; i < count; ++i) {
        auto it = allowed.find(e.hk[i]);
        if (it != allowed.end()) EXPECT_EQ(it->second.count(e.hs[i]), 1u);
        for (size_t j = 0; j < 32; ++j) EXPECT_EQ(e.hv[i * 32 + j], V(32 + j));
      }
    }
  }
}

namespace {
bool IsAllowedVersion(
    const std::unordered_map<K, std::unordered_set<S>>& allowed, K key,
    S score) {
  auto it = allowed.find(key);
  return it != allowed.end() && it->second.count(score) != 0;
}
}  // namespace
TEST(FallbackOracleTest, RejectsWholeVersionFromAnotherKey) {
  std::unordered_map<K, std::unordered_set<S>> allowed{{1, {1000}},
                                                       {2, {2000}}};
  EXPECT_TRUE(IsAllowedVersion(allowed, 1, 1000));
  EXPECT_TRUE(IsAllowedVersion(allowed, 2, 2000));
  EXPECT_FALSE(IsAllowedVersion(allowed, 2, 1000));
  EXPECT_FALSE(IsAllowedVersion(allowed, 1, 2000));
}

TEST(FallbackExtra, FullBucketRefusalThenCompetingEvictions) {
  HT<EvictStrategy::kCustomized> t;
  t.init(opts());
  Batch init(128);
  for (size_t i = 0; i < 128; ++i) {
    init.hk[i] = i + 1;
    init.hs[i] = 1000;
  }
  init.version_values();
  init.shuffle_and_upload();
  t.insert_or_assign(128, init.k, init.v, init.s, 0, false);
  Batch b(4099);
  for (size_t i = 0; i < b.n; ++i) {
    b.hk[i] = i % 11 == 0 ? nv::merlin::EMPTY_KEY_CPU : K(129 + i % 128);
    b.hs[i] = 1;
  }
  b.version_values();
  b.shuffle_and_upload();
  t.insert_or_assign(b.n, b.k, b.v, b.s, 0, false);
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 128u);
  for (size_t i = 0; i < count; ++i) {
    EXPECT_LE(e.hk[i], 128u);
    EXPECT_EQ(e.hs[i], 1000u);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(1000 * 32 + j));
  }
  for (size_t round = 0; round < 4; ++round) {
    for (size_t i = 0; i < b.n; ++i) b.hs[i] = S(2000 + round * 5000 + i);
    std::unordered_map<K, std::unordered_set<S>> allowed;
    for (size_t i = 0; i < b.n; ++i)
      if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
        allowed[b.hk[i]].insert(b.hs[i]);
    b.version_values();
    b.shuffle_and_upload();
    t.insert_or_assign(b.n, b.k, b.v, b.s, 0, false);
    export_unique(t, e, count);
    ASSERT_EQ(count, 128u);
    for (size_t i = 0; i < count; ++i) {
      EXPECT_GE(e.hk[i], 129u);
      EXPECT_LE(e.hk[i], 256u);
      EXPECT_TRUE(IsAllowedVersion(allowed, e.hk[i], e.hs[i]));
      for (size_t j = 0; j < 32; ++j)
        EXPECT_EQ(e.hv[i * 32 + j], V(e.hs[i] * 32 + j));
    }
  }
}

TEST(FallbackExtra, SupportedConcurrentCustomWritersKeepWholeVersion) {
  HT<EvictStrategy::kCustomized> t;
  t.init(opts());
  Batch a(4099), b(4099);
  for (size_t i = 0; i < a.n; ++i) {
    a.hk[i] = b.hk[i] =
        (i % 13 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
    a.hs[i] = 10000 + i;
    b.hs[i] = 20000 + i;
  }
  a.version_values();
  b.version_values();
  a.shuffle_and_upload();
  b.shuffle_and_upload();
  std::array<cudaStream_t, 2> streams;
  for (auto& st : streams)
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto writer = [&](Batch& d, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 8; ++r)
      t.insert_or_assign(d.n, d.k, d.v, d.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread first(writer, std::ref(a), streams[0]),
      second(writer, std::ref(b), streams[1]);
  first.join();
  second.join();
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 8u);
  for (size_t i = 0; i < count; ++i) {
    bool legal = false;
    for (size_t j = 0; j < a.n; ++j)
      if (a.hk[j] == e.hk[i] && (a.hs[j] == e.hs[i] || b.hs[j] == e.hs[i]))
        legal = true;
    EXPECT_TRUE(legal);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(e.hs[i] * 32 + j));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
}

TEST(FallbackExtra, ConcurrentLfuUpsertsAndRefreshDoNotLoseIncrements) {
  HT<EvictStrategy::kLfu> t;
  t.init(opts());
  Batch a(4099), b(4099);
  std::array<S, 8> expected{};
  for (size_t i = 0; i < a.n; ++i) {
    a.hk[i] = b.hk[i] =
        (i % 17 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
    a.hs[i] = S(1 + i % 5);
    b.hs[i] = S(1 + i % 7);
    if (a.hk[i] != nv::merlin::EMPTY_KEY_CPU)
      expected[a.hk[i] - 1] += 8 * (a.hs[i] + b.hs[i]);
    for (size_t j = 0; j < 32; ++j)
      a.hv[i * 32 + j] = b.hv[i * 32 + j] = V((i % 8 + 1) * 32 + j);
  }
  a.shuffle_and_upload();
  b.shuffle_and_upload();
  std::array<cudaStream_t, 2> streams;
  for (auto& st : streams)
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto writer = [&](Batch& d, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 4; ++r)
      t.insert_or_assign(d.n, d.k, d.v, d.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread first(writer, std::ref(a), streams[0]),
      second(writer, std::ref(b), streams[1]);
  first.join();
  second.join();
  // All keys now exist; assign_scores in LFU mode must add every increment.
  auto refresh = [&](Batch& d, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 4; ++r) t.assign_scores(d.n, d.k, d.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread third(refresh, std::ref(a), streams[0]),
      fourth(refresh, std::ref(b), streams[1]);
  third.join();
  fourth.join();
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 8u);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_GE(e.hk[i], 1u);
    ASSERT_LE(e.hk[i], 8u);
    EXPECT_EQ(e.hs[i], expected[e.hk[i] - 1]);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(e.hk[i] * 32 + j));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
}

// The ordinary concurrent LFU test starts sparsely populated. This additional
// case forces the high-load fallback branch changed by the optimization.
TEST(FallbackExtra, FullBucketConcurrentLfuRefreshRetainsEveryIncrement) {
  HT<EvictStrategy::kLfu> t;
  t.init(opts());
  Batch initial(128);
  for (size_t i = 0; i < 128; ++i) {
    initial.hk[i] = i + 1;
    initial.hs[i] = 7;
    for (size_t j = 0; j < 32; ++j)
      initial.hv[i * 32 + j] = V((i + 1) * 32 + j);
  }
  initial.shuffle_and_upload();
  t.insert_or_assign(initial.n, initial.k, initial.v, initial.s, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(t.size(0), 128u);
  Batch b(4099);
  std::array<S, 8> expected;
  expected.fill(7);
  for (size_t i = 0; i < b.n; ++i) {
    b.hk[i] = (i % 17 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
    b.hs[i] = 1 + i % 7;
    if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
      expected[b.hk[i] - 1] += 8 * b.hs[i];
  }
  b.shuffle_and_upload();
  std::array<cudaStream_t, 2> streams;
  for (auto& st : streams)
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto refresh = [&](cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 4; ++r) t.assign_scores(b.n, b.k, b.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread first(refresh, streams[0]), second(refresh, streams[1]);
  first.join();
  second.join();
  Batch out(128);
  size_t count = 0;
  export_unique(t, out, count);
  ASSERT_EQ(count, 128u);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_GE(out.hk[i], 1u);
    ASSERT_LE(out.hk[i], 128u);
    EXPECT_EQ(out.hs[i], out.hk[i] <= 8 ? expected[out.hk[i] - 1] : S(7));
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(out.hv[i * 32 + j], V(out.hk[i] * 32 + j));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
}

// Use normal public API calls for interoperability: the unique path writes with
// the original address arithmetic; non-unique refresh/upsert must find it.
template <class Key, class Score>
void CheckAddressInteroperability(size_t slots) {
  using Table =
      nv::merlin::HashTable<Key, float, Score, EvictStrategy::kCustomized>;
  TableOptions o;
  o.init_capacity = o.max_capacity = slots * 3;
  o.max_bucket_size = slots;
  o.dim = 32;
  o.max_hbm_for_vectors = o.max_capacity * 128;
  Table table;
  table.init(o);
  constexpr size_t n = 31;
  Key* keys;
  float* values;
  Score* scores;
  bool* found;
  CUDA_CHECK(cudaMalloc(&keys, n * sizeof(Key)));
  CUDA_CHECK(cudaMalloc(&values, n * 128));
  CUDA_CHECK(cudaMalloc(&scores, n * sizeof(Score)));
  CUDA_CHECK(cudaMalloc(&found, n));
  std::vector<Key> k(n);
  std::vector<float> v(n * 32);
  std::vector<Score> s(n, Score(1));
  for (size_t i = 0; i < n; ++i) {
    k[i] =
        std::is_signed<Key>::value ? Key(-1000000 - int64_t(i)) : Key(1000 + i);
    for (size_t j = 0; j < 32; ++j) v[i * 32 + j] = float(i * 32 + j);
  }
  CUDA_CHECK(
      cudaMemcpy(keys, k.data(), n * sizeof(Key), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(values, v.data(), n * 128, cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(scores, s.data(), n * sizeof(Score), cudaMemcpyHostToDevice));
  table.insert_or_assign(n, keys, values, scores, 0, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::fill(s.begin(), s.end(), Score(17));
  CUDA_CHECK(
      cudaMemcpy(scores, s.data(), n * sizeof(Score), cudaMemcpyHostToDevice));
  // The selector samples every seven calls. Occupancy is stable throughout.
  for (int r = 0; r < 15; ++r) table.assign_scores(n, keys, scores, 0, false);
  table.find(n, keys, values, found, scores, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> f(n);
  std::vector<Score> out(n);
  std::vector<float> got(n * 32);
  CUDA_CHECK(cudaMemcpy(f.data(), found, n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(out.data(), scores, n * sizeof(Score),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got.data(), values, n * 128, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    EXPECT_EQ(f[i], 1);
    EXPECT_EQ(out[i], Score(17));
  }
  EXPECT_EQ(std::memcmp(v.data(), got.data(), n * 128), 0);
  table.insert_or_assign(n, keys, values, scores, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  EXPECT_EQ(table.size(0), n);
  cudaFree(keys);
  cudaFree(values);
  cudaFree(scores);
  cudaFree(found);
}
TEST(FallbackAddressTest, NonPowerOfTwoBucketsAndGenericRoute) {
  for (size_t slots : {64u, 128u}) {
    CheckAddressInteroperability<uint64_t, uint64_t>(slots);
    CheckAddressInteroperability<int64_t, uint64_t>(slots);
    CheckAddressInteroperability<uint64_t, uint32_t>(slots);
    CheckAddressInteroperability<int64_t, uint32_t>(slots);
  }
}

template <class Score>
void CheckMaximumScore(bool unique_key = false) {
  using Table =
      nv::merlin::HashTable<uint64_t, float, Score, EvictStrategy::kCustomized>;
  Table table;
  // A value larger than the TLPv2 limit sends unique batches through the
  // same full-bucket helper with RetryLocked=false.
  const size_t dim = unique_key ? 132 : 32;
  auto o = opts();
  o.dim = dim;
  o.max_hbm_for_vectors = o.max_capacity * dim * sizeof(V);
  table.init(o);
  Batch initial(128, dim);
  Score* score;
  CUDA_CHECK(cudaMalloc(&score, 128 * sizeof(Score)));
  std::vector<Score> s(128, std::numeric_limits<Score>::max());
  for (size_t i = 0; i < 128; ++i) {
    initial.hk[i] = i + 1;
    for (size_t j = 0; j < dim; ++j)
      initial.hv[i * dim + j] = float((i + 1) * dim + j);
  }
  initial.upload();
  CUDA_CHECK(
      cudaMemcpy(score, s.data(), 128 * sizeof(Score), cudaMemcpyHostToDevice));
  table.insert_or_assign(128, initial.k, initial.v, score, 0, unique_key);
  CUDA_CHECK(cudaDeviceSynchronize());
  Batch settle(1, dim);
  settle.hk[0] = 1;
  for (size_t j = 0; j < dim; ++j) settle.hv[j] = float(dim + j);
  settle.upload();
  // Force a fresh full-table selector sample before the new-key minimum path.
  for (int r = 0; r < 15; ++r)
    table.insert_or_assign(1, settle.k, settle.v, score, 0, unique_key);
  CUDA_CHECK(cudaDeviceSynchronize());
  Batch incoming(1, dim);
  incoming.hk[0] = 129;
  for (size_t j = 0; j < dim; ++j) incoming.hv[j] = float(129 * dim + j);
  incoming.upload();
  Score lower = std::numeric_limits<Score>::max() - 1;
  CUDA_CHECK(cudaMemcpy(score, &lower, sizeof(Score), cudaMemcpyHostToDevice));
  table.insert_or_assign(1, incoming.k, incoming.v, score, 0, unique_key);
  CUDA_CHECK(cudaDeviceSynchronize());
  Batch out(128, dim);
  size_t count = table.export_batch(128, 0, out.k, out.v, score, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<Score> got(128);
  CUDA_CHECK(
      cudaMemcpy(out.hk.data(), out.k, count * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got.data(), score, count * sizeof(Score),
                        cudaMemcpyDeviceToHost));
  ASSERT_EQ(count, 128u);
  CUDA_CHECK(cudaMemcpy(out.hv.data(), out.v, count * dim * sizeof(V),
                        cudaMemcpyDeviceToHost));
  std::unordered_set<uint64_t> unchanged;
  for (size_t i = 0; i < count; ++i) {
    EXPECT_TRUE(unchanged.insert(out.hk[i]).second);
    EXPECT_GE(out.hk[i], 1u);
    EXPECT_LE(out.hk[i], 128u);
    EXPECT_EQ(got[i], std::numeric_limits<Score>::max());
    for (size_t j = 0; j < dim; ++j)
      EXPECT_EQ(out.hv[i * dim + j], float(out.hk[i] * dim + j));
  }
  Score equal = std::numeric_limits<Score>::max();
  CUDA_CHECK(cudaMemcpy(score, &equal, sizeof(Score), cudaMemcpyHostToDevice));
  table.insert_or_assign(1, incoming.k, incoming.v, score, 0, unique_key);
  CUDA_CHECK(cudaDeviceSynchronize());
  count = table.export_batch(128, 0, out.k, out.v, score, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(count, 128u);
  CUDA_CHECK(
      cudaMemcpy(out.hk.data(), out.k, count * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(out.hv.data(), out.v, count * dim * sizeof(V),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(got.data(), score, count * sizeof(Score),
                        cudaMemcpyDeviceToHost));
  std::unordered_set<uint64_t> seen;
  bool inserted = false;
  for (size_t i = 0; i < count; ++i) {
    EXPECT_TRUE(seen.insert(out.hk[i]).second);
    inserted |= out.hk[i] == 129;
    EXPECT_EQ(got[i], equal);
    for (size_t j = 0; j < dim; ++j)
      EXPECT_EQ(out.hv[i * dim + j], float(out.hk[i] * dim + j));
  }
  EXPECT_TRUE(inserted);
  EXPECT_EQ(table.size(0), 128u);
  for (int r = 0; r < 15; ++r)
    table.insert_or_assign(1, incoming.k, incoming.v, score, 0, unique_key);
  CUDA_CHECK(cudaDeviceSynchronize());
  EXPECT_EQ(table.size(0), 128u);
  cudaFree(score);
}
TEST(FallbackBoundaryTest, FullMaximumScore64AdmitsEqualAndRejectsLower) {
  CheckMaximumScore<uint64_t>();
}
TEST(FallbackBoundaryTest, FullMaximumScore32AdmitsEqualAndRejectsLower) {
  CheckMaximumScore<uint32_t>();
}

TEST(FallbackBoundaryTest, UniqueFallbackAdmitsEqualAndRejectsLower) {
  CheckMaximumScore<uint64_t>(true);
  CheckMaximumScore<uint32_t>(true);
}

TEST(FallbackSelectorTest, StableOccupanciesKeepTailsAndTupleConsistency) {
  for (size_t residents : {8u, 80u, 128u}) {
    HT<EvictStrategy::kCustomized> table;
    table.init(opts());
    Batch initial(residents);
    for (size_t i = 0; i < residents; ++i) {
      initial.hk[i] = i + 1;
      initial.hs[i] = 1;
      for (size_t j = 0; j < 32; ++j)
        initial.hv[i * 32 + j] = float((i + 1) * 32 + j);
    }
    initial.shuffle_and_upload();
    table.insert_or_assign(initial.n, initial.k, initial.v, initial.s, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    Batch b(129);
    std::unordered_map<K, std::unordered_set<S>> allowed;
    for (size_t i = 0; i < b.n; ++i) {
      b.hk[i] = i % 17 == 0 ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
      b.hs[i] = 1000 + i;
      if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
        allowed[b.hk[i]].insert(b.hs[i]);
    }
    b.version_values();
    b.shuffle_and_upload();
    // Fifteen stable calls cross the seven-call selector sampling interval.
    for (int r = 0; r < 15; ++r)
      table.insert_or_assign(b.n, b.k, b.v, b.s, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    Batch out(128);
    size_t count = 0;
    export_unique(table, out, count);
    ASSERT_EQ(count, residents);
    std::unordered_map<K, std::vector<V>> before;
    for (size_t i = 0; i < count; ++i) {
      K k = out.hk[i];
      ASSERT_GE(k, 1u);
      ASSERT_LE(k, residents);
      if (k <= 8) {
        EXPECT_TRUE(allowed[k].count(out.hs[i]));
        for (size_t j = 0; j < 32; ++j)
          EXPECT_EQ(out.hv[i * 32 + j], V(out.hs[i] * 32 + j));
      } else {
        EXPECT_EQ(out.hs[i], 1u);
        for (size_t j = 0; j < 32; ++j)
          EXPECT_EQ(out.hv[i * 32 + j], V(k * 32 + j));
      }
      before[k] = std::vector<V>(out.hv.begin() + i * 32,
                                 out.hv.begin() + (i + 1) * 32);
    }
    std::fill(b.hs.begin(), b.hs.end(), S(500));
    b.upload();
    for (int r = 0; r < 15; ++r) table.assign_scores(b.n, b.k, b.s, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    export_unique(table, out, count);
    ASSERT_EQ(count, residents);
    for (size_t i = 0; i < count; ++i) {
      K k = out.hk[i];
      EXPECT_EQ(out.hs[i], k <= 8 ? S(500) : S(1));
      ASSERT_TRUE(before.count(k));
      EXPECT_EQ(std::memcmp(out.hv.data() + i * 32, before[k].data(), 128), 0);
    }
  }
}

namespace nv {
namespace merlin {
__global__ void NonUniqueTestOriginalBuckets(uint32_t* output, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    uint64_t key = i + 1;
    const uint64_t h = Murmur3HashDevice(key);
    output[i] = uint32_t((h % (3 * 128)) / 128);
  }
}
}  // namespace merlin
}  // namespace nv
TEST(FallbackSelectorTest, FullVictimRefusalAndCompetitionAtEveryTile) {
  constexpr size_t candidates = 4096;
  uint32_t* device;
  CUDA_CHECK(cudaMalloc(&device, candidates * 4));
  nv::merlin::NonUniqueTestOriginalBuckets<<<32, 128>>>(device, candidates);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint32_t> which(candidates);
  CUDA_CHECK(
      cudaMemcpy(which.data(), device, candidates * 4, cudaMemcpyDeviceToHost));
  cudaFree(device);
  std::array<std::vector<K>, 3> group;
  for (size_t i = 0; i < candidates; ++i) group[which[i]].push_back(i + 1);
  for (auto& g : group) ASSERT_GE(g.size(), 257u);
  for (size_t fill : {0u, 64u, 128u}) {
    size_t occupied = 128 + 2 * fill;
    HT<EvictStrategy::kCustomized> table;
    table.init(opts(384));
    Batch warm(occupied);
    std::unordered_set<K> fillers;
    for (size_t i = 0; i < 128; ++i) warm.hk[i] = group[0][i];
    for (size_t g = 1; g < 3; ++g)
      for (size_t i = 0; i < fill; ++i) {
        K k = group[g][i];
        warm.hk[128 + (g - 1) * fill + i] = k;
        fillers.insert(k);
      }
    for (size_t i = 0; i < warm.n; ++i) {
      warm.hs[i] = 1000;
      for (size_t j = 0; j < 32; ++j)
        warm.hv[i * 32 + j] = V(warm.hk[i] * 32 + j);
    }
    warm.shuffle_and_upload();
    table.insert_or_assign(warm.n, warm.k, warm.v, warm.s, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    ASSERT_EQ(table.size(0), occupied);
    Batch settle(1);
    settle.hk[0] = group[0][0];
    settle.hs[0] = 1000;
    for (size_t j = 0; j < 32; ++j) settle.hv[j] = V(settle.hk[0] * 32 + j);
    settle.upload();
    for (int r = 0; r < 15; ++r)
      table.insert_or_assign(1, settle.k, settle.v, settle.s, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    Batch one(1);
    one.hk[0] = group[0][128];
    one.hs[0] = 999;
    for (size_t j = 0; j < 32; ++j) one.hv[j] = V(one.hk[0] * 32 + j);
    one.upload();
    table.insert_or_assign(1, one.k, one.v, one.s, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    Batch out(384);
    size_t count = 0;
    export_unique(table, out, count);
    ASSERT_EQ(count, occupied);
    std::unordered_set<K> original(warm.hk.begin(), warm.hk.end());
    for (size_t i = 0; i < count; ++i) {
      EXPECT_TRUE(original.count(out.hk[i]));
      EXPECT_EQ(out.hs[i], 1000u);
      for (size_t j = 0; j < 32; ++j)
        EXPECT_EQ(out.hv[i * 32 + j], V(out.hk[i] * 32 + j));
    }
    one.hs[0] = 1000;
    one.upload();
    table.insert_or_assign(1, one.k, one.v, one.s, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    export_unique(table, out, count);
    ASSERT_EQ(count, occupied);
    EXPECT_TRUE(std::find(out.hk.begin(), out.hk.begin() + count, one.hk[0]) !=
                out.hk.begin() + count);
    Batch b(261);
    std::unordered_map<K, std::unordered_set<S>> allowed;
    for (size_t i = 0; i < 256; ++i) {
      b.hk[i] = group[0][129 + i / 2];
      b.hs[i] = 2000 + i;
    }
    std::array<K, 4> reserved{{nv::merlin::DEFAULT_EMPTY_KEY,
                               nv::merlin::DEFAULT_RECLAIM_KEY,
                               nv::merlin::DEFAULT_LOCKED_KEY,
                               nv::merlin::DEFAULT_RESERVED_KEY_MASK}};
    for (size_t i = 0; i < 4; ++i) {
      b.hk[256 + i] = reserved[i];
      b.hs[256 + i] = 3000;
    }
    b.hk[260] = group[0][129];
    b.hs[260] = 4000;
    for (size_t i = 0; i < b.n; ++i)
      if (b.hk[i] < nv::merlin::DEFAULT_RESERVED_KEY_MASK)
        allowed[b.hk[i]].insert(b.hs[i]);
    b.version_values();
    b.shuffle_and_upload();
    table.insert_or_assign(b.n, b.k, b.v, b.s, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    export_unique(table, out, count);
    ASSERT_EQ(count, occupied);
    size_t target = 0;
    for (size_t i = 0; i < count; ++i) {
      K k = out.hk[i];
      if (fillers.count(k)) {
        EXPECT_EQ(out.hs[i], 1000u);
        for (size_t j = 0; j < 32; ++j)
          EXPECT_EQ(out.hv[i * 32 + j], V(k * 32 + j));
      } else {
        ++target;
        EXPECT_TRUE(IsAllowedVersion(allowed, k, out.hs[i]));
        for (size_t j = 0; j < 32; ++j)
          EXPECT_EQ(out.hv[i * 32 + j], V(out.hs[i] * 32 + j));
      }
    }
    EXPECT_EQ(target, 128u);
  }
}
