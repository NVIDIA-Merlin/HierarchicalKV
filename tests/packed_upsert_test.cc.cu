/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "merlin_hashtable.cuh"
namespace {
using K = uint64_t;
using S = uint64_t;
using V = float;
using T = nv::merlin::HashTable<K, V, S, nv::merlin::EvictStrategy::kLru,
                                nv::merlin::Sm80>;
TEST(PackedUpsertTest, DigestMaskUsesSlotOrder) {
  for (uint32_t expected = 0; expected < 16; ++expected) {
    uint32_t bytes = 0;
    for (int i = 0; i < 4; ++i)
      if (expected & (1u << i)) bytes |= 0xffu << (8 * i);
    EXPECT_EQ(nv::merlin::pack_digest_matches(bytes), expected);
  }
}
TEST(PackedUpsertTest, UniqueRowsAndFullBucket) {
  const unsigned seed = ::testing::GTEST_FLAG(random_seed)
                            ? ::testing::GTEST_FLAG(random_seed)
                            : 42;
  constexpr size_t cap = 8192, dim = 16;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  nv::merlin::HashTableOptions o;
  o.init_capacity = o.max_capacity = cap;
  o.max_bucket_size = 128;
  o.dim = dim;
  o.max_hbm_for_vectors = cap * dim * sizeof(V);
  o.api_lock = true;
  T table;
  table.init(o);
  ASSERT_EQ(table.capacity(), cap);
  std::vector<K> keys(1600);
  std::vector<V> values(keys.size() * dim), h(values.size());
  for (size_t i = 0; i < keys.size(); ++i)
    keys[i] = 801 + static_cast<K>(seed) * 10000 + i;
  std::mt19937 rng(seed);
  std::shuffle(keys.begin(), keys.end(), rng);
  K* k;
  V *v, *w;
  bool* f;
  CUDA_CHECK(cudaMalloc(&k, keys.size() * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&v, values.size() * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&w, values.size() * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&f, keys.size() * sizeof(bool)));
  std::vector<unsigned char> mask(keys.size());
  int calls = 0;
  auto exercise = [&](size_t n, bool expect_all) {
    ++calls;
    for (size_t i = 0; i < n * dim; ++i) values[i] = float(calls * 30000 + i);
    CUDA_CHECK(
        cudaMemcpy(k, keys.data(), n * sizeof(K), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v, values.data(), n * dim * sizeof(V),
                          cudaMemcpyHostToDevice));
    table.insert_or_assign(n, k, v, nullptr, stream, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    table.find(n, k, w, f, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(
        cudaMemcpy(h.data(), w, n * dim * sizeof(V), cudaMemcpyDeviceToHost));
    CUDA_CHECK(
        cudaMemcpy(mask.data(), f, n * sizeof(bool), cudaMemcpyDeviceToHost));
    int hits = 0;
    for (size_t i = 0; i < n; i++) {
      if (!mask[i]) continue;
      ++hits;
      for (size_t j = 0; j < dim; j++)
        ASSERT_EQ(h[i * dim + j], values[i * dim + j]);
    }
    if (expect_all) {
      EXPECT_EQ(hits, n);
    } else {
      EXPECT_EQ(hits, 128);
      EXPECT_EQ(table.size(stream), 128);
    }
  };
  for (int n : {1,   3,   4,   5,   7,   8,   9,   31,   32,   33,  64,
                127, 128, 129, 255, 256, 257, 513, 1023, 1024, 1025}) {
    exercise(n, true);
    exercise(n, true);
  }
  table.clear(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  // Force one full bucket. The winning keys may vary, but every returned
  // row must come from the latest call for that key.
  size_t next = 0;
  for (K x = 1; next < 144; ++x)
    if (((nv::merlin::Murmur3HashHost(x) % cap) / 128) == 0) keys[next++] = x;
  exercise(128, true);
  for (int pass = 0; pass < 6; pass++) {
    std::shuffle(keys.begin(), keys.begin() + 144, rng);
    exercise(144, false);
  }
  CUDA_CHECK(cudaFree(k));
  CUDA_CHECK(cudaFree(v));
  CUDA_CHECK(cudaFree(w));
  CUDA_CHECK(cudaFree(f));
  CUDA_CHECK(cudaStreamDestroy(stream));
  EXPECT_EQ(calls, 49);
}
}  // namespace
