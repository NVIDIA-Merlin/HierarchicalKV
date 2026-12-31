/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http:///www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "kernel_utils.cuh"

namespace nv {
namespace merlin {

/*
 * Batch deduplication front-end for upserts whose keys may repeat.
 *
 * A temporary open-addressing set (linear probing, load factor at most 1/4)
 * keeps one 64-bit word per distinct key: the upper half of the key's hash
 * and the largest batch index of the key. The first occurrence claims an
 * empty word with atomicCAS. A later occurrence whose hash bits match reads
 * the input key at the stored index, and if the keys are equal it raises the
 * index with atomicMax. Every word in a slot carries the same hash bits, so
 * the maximum is the last occurrence. A second pass writes a scratch copy of
 * the keys that keeps the last occurrence of every distinct key and replaces
 * each earlier occurrence with EMPTY_KEY, which all unique-key upsert kernels
 * skip. The survivors keep their batch positions, so each representative
 * still reads its own value and score. Reserved input keys are copied
 * unchanged and never enter the set.
 */
struct BatchDedup {
  using Word = unsigned long long;
  // Batch indices stay below 2^30, so no claimed word is all ones.
  static constexpr Word kEmpty = ~Word(0);
  static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
  static constexpr int kBlockSize = 256;
  static constexpr size_t kMaxBatch = size_t(1) << 30;

  // Power of two with at most one distinct key per four slots. A sparse set
  // keeps probe sequences short; the claim CAS is a dependent round trip.
  static size_t capacity(size_t n) {
    size_t c = 64;
    while (c < 4 * n) c <<= 1;
    return c;
  }
};

template <class K>
__global__ void batch_dedup_mark_kernel(const K* __restrict keys,
                                        const size_t n,
                                        BatchDedup::Word* __restrict set,
                                        uint32_t* __restrict slots,
                                        const size_t mask) {
  static_assert(sizeof(K) == sizeof(BatchDedup::Word),
                "Batch deduplication requires 64-bit keys.");
  using Word = BatchDedup::Word;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    const K key = keys[i];
    if (IS_RESERVED_KEY<K>(key)) {
      slots[i] = BatchDedup::kNoSlot;
      continue;
    }
    const uint64_t hashed = static_cast<uint64_t>(Murmur3HashDevice(key));
    const Word mine = ((hashed >> 32) << 32) | static_cast<Word>(i);
    size_t pos = static_cast<size_t>(hashed) & mask;
    // A word changes from empty to its owner once; afterwards only its index
    // bits grow. At most a quarter of the words fill, so probing terminates.
    for (;;) {
      const Word seen = atomicCAS(set + pos, BatchDedup::kEmpty, mine);
      if (seen == BatchDedup::kEmpty) break;
      if ((seen >> 32) == (mine >> 32) &&
          keys[static_cast<uint32_t>(seen)] == key) {
        if (static_cast<uint32_t>(seen) < static_cast<uint32_t>(i)) {
          atomicMax(set + pos, mine);
        }
        break;
      }
      pos = (pos + 1) & mask;
    }
    slots[i] = static_cast<uint32_t>(pos);
  }
}

template <class K>
__global__ void batch_dedup_elect_kernel(const K* __restrict keys,
                                         const size_t n,
                                         const BatchDedup::Word* __restrict set,
                                         const uint32_t* __restrict slots,
                                         K* __restrict representatives) {
  const K empty = static_cast<K>(EMPTY_KEY);
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    const uint32_t slot = slots[i];
    const bool keep =
        slot == BatchDedup::kNoSlot ||
        static_cast<uint32_t>(set[slot]) == static_cast<uint32_t>(i);
    representatives[i] = keep ? keys[i] : empty;
  }
}

/*
 * Fills `set` (BatchDedup::capacity(n) words) and `slots` (n entries) for
 * `keys` (n keys) on `stream`. Consumers either run
 * launch_batch_dedup_elect or test `set[slots[i]]` themselves. No host
 * synchronization takes place.
 */
template <class K>
void launch_batch_dedup_mark(const K* keys, const size_t n,
                             BatchDedup::Word* set, uint32_t* slots,
                             cudaStream_t stream) {
  constexpr int block = BatchDedup::kBlockSize;
  const size_t capacity = BatchDedup::capacity(n);
  CUDA_CHECK(
      cudaMemsetAsync(set, 0xFF, capacity * sizeof(BatchDedup::Word), stream));
  batch_dedup_mark_kernel<K>
      <<<SAFE_GET_GRID_SIZE(n, block), block, 0, stream>>>(keys, n, set, slots,
                                                           capacity - 1);
}

// Writes `representatives` (n keys) from a marked set on `stream`.
template <class K>
void launch_batch_dedup_elect(const K* keys, const size_t n,
                              const BatchDedup::Word* set,
                              const uint32_t* slots, K* representatives,
                              cudaStream_t stream) {
  constexpr int block = BatchDedup::kBlockSize;
  batch_dedup_elect_kernel<K>
      <<<SAFE_GET_GRID_SIZE(n, block), block, 0, stream>>>(keys, n, set, slots,
                                                           representatives);
}

}  // namespace merlin
}  // namespace nv
