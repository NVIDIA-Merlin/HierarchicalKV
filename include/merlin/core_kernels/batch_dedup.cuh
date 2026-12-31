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
 * One pass inserts every key into a temporary open-addressing set (linear
 * probing, load factor at most 1/2) and raises the slot's last index with
 * atomicMax. A second pass writes a scratch copy of the keys that keeps the
 * last occurrence of every distinct key and replaces each earlier occurrence
 * with EMPTY_KEY. All unique-key upsert kernels skip reserved keys, and the
 * survivors keep their original batch positions, so each representative still
 * reads its own value and score. Reserved input keys are copied unchanged.
 *
 * The set's empty marker is EMPTY_KEY. Reserved keys never enter the set, so
 * the marker cannot collide with a real key, even for a custom reserved range.
 */
struct BatchDedup {
  static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
  static constexpr int kBlockSize = 256;
  // Indices and slots are 32 bits wide; capacity stays below kNoSlot.
  static constexpr size_t kMaxBatch = size_t(1) << 30;

  // Power of two with at most one distinct key per two slots.
  static size_t capacity(size_t n) {
    size_t c = 64;
    while (c < 2 * n) c <<= 1;
    return c;
  }
};

template <class K>
__global__ void batch_dedup_reset_kernel(K* __restrict set_keys,
                                         uint32_t* __restrict set_last,
                                         const size_t capacity) {
  const K empty = static_cast<K>(EMPTY_KEY);
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < capacity;
       i += size_t(blockDim.x) * gridDim.x) {
    set_keys[i] = empty;
    set_last[i] = 0;
  }
}

template <class K>
__global__ void batch_dedup_mark_kernel(const K* __restrict keys,
                                        const size_t n, K* __restrict set_keys,
                                        uint32_t* __restrict set_last,
                                        uint32_t* __restrict slots,
                                        const size_t mask) {
  static_assert(sizeof(K) == sizeof(unsigned long long),
                "Batch deduplication requires 64-bit keys.");
  using Word = unsigned long long;
  const K empty = static_cast<K>(EMPTY_KEY);
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    const K key = keys[i];
    if (IS_RESERVED_KEY<K>(key)) {
      slots[i] = BatchDedup::kNoSlot;
      continue;
    }
    size_t pos = static_cast<size_t>(Murmur3HashDevice(key)) & mask;
    // A slot changes only once, from empty to its key, so a stale read can
    // only report "empty" and the CAS then returns the current owner. At most
    // half of the slots fill, so the probe always reaches a vacancy.
    for (;;) {
      Word* word = reinterpret_cast<Word*>(set_keys + pos);
      K seen = static_cast<K>(__ldcg(word));
      if (seen == empty) {
        seen = static_cast<K>(
            atomicCAS(word, static_cast<Word>(empty), static_cast<Word>(key)));
        if (seen == empty) break;
      }
      if (seen == key) break;
      pos = (pos + 1) & mask;
    }
    atomicMax(set_last + pos, static_cast<uint32_t>(i));
    slots[i] = static_cast<uint32_t>(pos);
  }
}

template <class K>
__global__ void batch_dedup_elect_kernel(const K* __restrict keys,
                                         const size_t n,
                                         const uint32_t* __restrict set_last,
                                         const uint32_t* __restrict slots,
                                         K* __restrict representatives) {
  const K empty = static_cast<K>(EMPTY_KEY);
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(blockDim.x) * gridDim.x) {
    const uint32_t slot = slots[i];
    const bool keep = slot == BatchDedup::kNoSlot ||
                      set_last[slot] == static_cast<uint32_t>(i);
    representatives[i] = keep ? keys[i] : empty;
  }
}

/*
 * Writes `representatives` (n keys) for `keys` (n keys) on `stream`. The
 * caller provides `set_keys` and `set_last` with BatchDedup::capacity(n)
 * entries and `slots` with n entries. No host synchronization takes place.
 */
template <class K>
void launch_batch_dedup(const K* keys, const size_t n, K* set_keys,
                        uint32_t* set_last, uint32_t* slots, K* representatives,
                        cudaStream_t stream) {
  constexpr int block = BatchDedup::kBlockSize;
  const size_t capacity = BatchDedup::capacity(n);
  batch_dedup_reset_kernel<K>
      <<<SAFE_GET_GRID_SIZE(capacity, block), block, 0, stream>>>(
          set_keys, set_last, capacity);
  batch_dedup_mark_kernel<K>
      <<<SAFE_GET_GRID_SIZE(n, block), block, 0, stream>>>(
          keys, n, set_keys, set_last, slots, capacity - 1);
  batch_dedup_elect_kernel<K>
      <<<SAFE_GET_GRID_SIZE(n, block), block, 0, stream>>>(
          keys, n, set_last, slots, representatives);
}

}  // namespace merlin
}  // namespace nv
