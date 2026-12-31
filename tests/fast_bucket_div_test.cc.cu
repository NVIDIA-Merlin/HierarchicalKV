/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>
#include "merlin/core_kernels/fast_bucket_div.cuh"
#include "merlin/utils.cuh"

namespace {
__global__ void MapHashes(const uint64_t* hashes, size_t n,
                          nv::merlin::HkvFastBucketDiv divisor,
                          uint64_t* buckets, uint64_t* starts) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    uint64_t h = hashes[i];
    buckets[i] = divisor.remainder57(h >> 7);
    starts[i] = h & uint64_t(124);
  }
}
size_t CheckMapping(uint64_t count, bool corrupt = false) {
  unsigned seed = ::testing::GTEST_FLAG(random_seed);
  if (!seed) seed = 42;
  std::mt19937_64 rng(seed);
  std::vector<uint64_t> hashes(16384);
  for (auto& h : hashes) h = rng();
  std::array<uint64_t, 12> edges = {0,
                                    1,
                                    3,
                                    4,
                                    31,
                                    32,
                                    127,
                                    128,
                                    129,
                                    uint64_t(1) << 63,
                                    std::numeric_limits<uint64_t>::max() - 1,
                                    std::numeric_limits<uint64_t>::max()};
  std::copy(edges.begin(), edges.end(), hashes.begin());
  uint64_t *input, *buckets, *starts;
  CUDA_CHECK(cudaMalloc(&input, hashes.size() * 8));
  CUDA_CHECK(cudaMalloc(&buckets, hashes.size() * 8));
  CUDA_CHECK(cudaMalloc(&starts, hashes.size() * 8));
  CUDA_CHECK(cudaMemcpy(input, hashes.data(), hashes.size() * 8,
                        cudaMemcpyHostToDevice));
  nv::merlin::HkvFastBucketDiv div(count);
  if (corrupt) ++div.divisor;
  MapHashes<<<128, 128>>>(input, hashes.size(), div, buckets, starts);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint64_t> b(hashes.size()), s(hashes.size());
  CUDA_CHECK(
      cudaMemcpy(b.data(), buckets, b.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(s.data(), starts, s.size() * 8, cudaMemcpyDeviceToHost));
  size_t mismatch = 0;
  for (size_t i = 0; i < hashes.size(); ++i) {
    uint64_t original = hashes[i] % (count * 128);
    mismatch +=
        (b[i] != original / 128 || s[i] != (original % 128 & ~uint64_t(3)));
  }
  cudaFree(input);
  cudaFree(buckets);
  cudaFree(starts);
  return mismatch;
}
}  // namespace
TEST(FastBucketDivTest, OriginalBucketAndStartFormulaMatchExactly) {
  for (uint64_t count : {1ull, 2ull, 3ull, 7ull, 8ull, 9ull, 31ull, 32ull,
                         33ull, 127ull, 128ull, 129ull, 12402ull, 19578ull,
                         (1ull << 32) - 1, (1ull << 32) + 1, (1ull << 40) + 7})
    EXPECT_EQ(CheckMapping(count), 0u) << "buckets=" << count;
}
TEST(FastBucketDivTest, OracleDetectsCorruptedDescriptor) {
  EXPECT_GT(CheckMapping(17, true), 0u);
}
