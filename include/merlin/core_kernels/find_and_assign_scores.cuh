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

#include "batch_dedup.cuh"
#include "fast_bucket_div.cuh"
#include "kernel_utils.cuh"

namespace nv {
namespace merlin {

/*
 * Fused lookup, score refresh and value copy for single-bucket tables whose
 * values are in HBM and whose buckets hold 128 slots.
 *
 * An 8-lane tile serves one request. Each lane compares 16 of the bucket's
 * 128 digests with the request's digest and checks the keys behind its
 * matches, so a lookup reads the 128-byte digest row and about one key
 * instead of scanning keys. A hit copies the value row and, if the request
 * is elected, updates the score.
 *
 * Elected requests: with `dedup_slots`, a request is elected when its set
 * word (from batch deduplication) holds its own index, i.e. it is the last
 * occurrence of its key. Without `dedup_slots` every request is elected.
 *
 * Two modes:
 * - KeyLock=false requires that nothing else mutates the table during the
 *   kernel (the exclusive API lock). Scores are stored without key locks: only
 *   elected requests store, and the caller elects at most one request per key
 *   unless every store of a key writes an equivalent score.
 * - KeyLock=true locks the key slot (as assign_scores does) around the score
 *   update and the value copy, so a concurrent writer cannot replace the slot
 *   in between. A slot with a matching digest that another operation holds
 *   is retried rather than reported as a miss.
 *
 * With `reps_only`, non-elected requests do nothing here; the broadcast
 * kernel then copies their representative's result. KeyLock=true requires
 * `reps_only` whenever `dedup_slots` is given, because a non-elected request
 * could otherwise see its own representative's lock as a miss.
 *
 * Misses (and only non-reserved misses) call `miss(g, idx, key, row, dim)`,
 * which by default leaves the output row untouched. Reserved keys report a
 * miss and leave the row untouched.
 */

// Leaves the output row of a missed key untouched.
struct FindAndAssignIgnoreMiss {
  template <class Tile, class K, class V>
  __device__ __forceinline__ void operator()(const Tile&, const size_t,
                                             const K&, V*, const size_t) const {
  }
};

struct FindAndAssignLayout {
  static constexpr uint32_t kTile = 8;
  static constexpr uint32_t kBucketSlots = 128;
  static constexpr uint32_t kDigestsPerLane = kBucketSlots / kTile;
  static constexpr int kBlock = 256;
  static_assert(kDigestsPerLane == sizeof(uint4), "one uint4 per lane");
};

template <class VecV, class V, class Tile>
__device__ __forceinline__ void find_and_assign_copy_row(const Tile& g,
                                                         const V* src, V* dst,
                                                         const size_t vec_dim) {
  const VecV* s = reinterpret_cast<const VecV*>(src);
  VecV* d = reinterpret_cast<VecV*>(dst);
  for (size_t j = g.thread_rank(); j < vec_dim; j += g.size()) d[j] = s[j];
}

// Returns the slot of `key` in `bucket` on every lane, or -1. With
// ReportBusy, `busy` tells whether a slot with a matching digest was locked,
// so a miss may be a key held by a concurrent operation.
template <bool ReportBusy, class K, class V, class S, class Tile>
__device__ __forceinline__ int find_and_assign_probe(
    const Tile& g, const Bucket<K, V, S>* bucket, const K key,
    const VecD_Comp target, bool& busy) {
  using Layout = FindAndAssignLayout;
  const uint32_t rank = g.thread_rank();
  const uint4 digests = *reinterpret_cast<const uint4*>(
      bucket->digests_ + rank * Layout::kDigestsPerLane);
  const uint32_t words[4] = {digests.x, digests.y, digests.z, digests.w};
  int pos = -1;
  bool locked = false;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t match = __vcmpeq4(words[w], target) & 0x01010101u;
    while (match != 0 && pos < 0) {
      const int byte = (__ffs(match) - 1) >> 3;
      match &= match - 1;
      const int p = rank * Layout::kDigestsPerLane + w * 4 + byte;
      const K seen = bucket->keys(p)->load(cuda::std::memory_order_relaxed);
      if (seen == key) pos = p;
      if (ReportBusy && seen == static_cast<K>(LOCKED_KEY)) locked = true;
    }
  }
  const unsigned vote = g.ballot(pos >= 0);
  if (vote) return g.shfl(pos, __ffs(vote) - 1);
  if (ReportBusy) busy = g.any(locked);
  return -1;
}

template <class K, class V, class S, int Strategy, bool ConstantScore>
__device__ __forceinline__ void find_and_assign_update_score(
    Bucket<K, V, S>* bucket, const int pos, const S* __restrict scores,
    const size_t idx, const S constant_score, const S epoch) {
  using F = ScoreFunctor<K, V, S, Strategy>;
  if constexpr (ConstantScore) {
    F::update(bucket, pos, nullptr, 0, constant_score, false);
  } else {
    // Offset the pointer so the functor's 32-bit index stays 0.
    F::update_without_missed(
        bucket, pos, scores == nullptr ? nullptr : scores + idx, 0, epoch);
  }
}

template <class K, class V, class S, int Strategy, bool ConstantScore,
          bool KeyLock, class VecV, class Miss>
__global__ void find_and_assign_scores_kernel(
    Bucket<K, V, S>* __restrict buckets, const HkvFastBucketDiv bucket_div,
    const size_t dim, const size_t vec_dim, const K* __restrict keys,
    V* __restrict values, bool* __restrict founds, const S* __restrict scores,
    const S constant_score, S* __restrict assigned_scores, const S epoch,
    const BatchDedup::Word* __restrict dedup_set,
    const uint32_t* __restrict dedup_slots, const bool reps_only,
    const size_t N, const Miss miss) {
  constexpr uint32_t TILE = FindAndAssignLayout::kTile;
  auto g = cg::tiled_partition<TILE>(cg::this_thread_block());
  for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < N;
       t += size_t(blockDim.x) * gridDim.x) {
    const size_t idx = t / TILE;
    const K key = keys[idx];
    if constexpr (ConstantScore) {
      if (assigned_scores != nullptr && g.thread_rank() == 0)
        assigned_scores[idx] = constant_score;
    }
    const bool reserved = IS_RESERVED_KEY<K>(key);
    bool elected = true;
    if (dedup_slots != nullptr && !reserved) {
      const uint32_t slot = dedup_slots[idx];
      elected =
          slot == BatchDedup::kNoSlot ||
          static_cast<uint32_t>(dedup_set[slot]) == static_cast<uint32_t>(idx);
    }
    if (reps_only && !elected) {
      if constexpr (KeyLock) {
        // Keep this tile in its warp's retry rounds below.
      } else {
        continue;
      }
    }
    V* row = values + idx * dim;
    Bucket<K, V, S>* bucket = nullptr;
    VecD_Comp target = 0;
    if (!reserved) {
      const K hashed = Murmur3HashDevice(key);
      const uint64_t h = static_cast<uint64_t>(hashed);
      bucket = buckets + bucket_div.remainder57(h >> 7);
      target = digests_from_hashed<K>(hashed);
    }
    bool found = false;
    if constexpr (!KeyLock) {
      if (!reserved) {
        bool busy = false;
        const int pos =
            find_and_assign_probe<false>(g, bucket, key, target, busy);
        if (pos >= 0) {
          found = true;
          find_and_assign_copy_row<VecV>(g, bucket->vectors + pos * dim, row,
                                         vec_dim);
          if (elected && g.thread_rank() == 0) {
            find_and_assign_update_score<K, V, S, Strategy, ConstantScore>(
                bucket, pos, scores, idx, constant_score, epoch);
          }
        } else {
          miss(g, idx, key, row, dim);
        }
      }
      if (g.thread_rank() == 0) founds[idx] = found;
    } else {
      // All tiles of a warp take part in every round, so no tile spins on a
      // key held by another tile of its own warp.
      const size_t warp_remaining = N - (t & ~size_t(31));
      const unsigned warp_mask = warp_remaining < 32
                                     ? 0xffffffffu >> (32 - warp_remaining)
                                     : 0xffffffffu;
      const bool active = !(reps_only && !elected);
      bool done = !active || reserved;
      while (__any_sync(warp_mask, !done)) {
        if (done) continue;
        bool busy = false;
        const int pos =
            find_and_assign_probe<true>(g, bucket, key, target, busy);
        if (pos < 0) {
          if (busy) continue;  // Wait for the holder, as assign_scores does.
          miss(g, idx, key, row, dim);
          done = true;
          continue;
        }
        bool locked = false;
        if (g.thread_rank() == 0) {
          K expected = key;
          locked = bucket->keys(pos)->compare_exchange_strong(
              expected, static_cast<K>(LOCKED_KEY),
              cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
        }
        if (!g.shfl(locked, 0)) continue;  // Probe again next round.
        // Share the leader's acquire with the lanes that copy the row.
        g.sync();
        find_and_assign_copy_row<VecV>(g, bucket->vectors + pos * dim, row,
                                       vec_dim);
        if (elected && g.thread_rank() == 0) {
          find_and_assign_update_score<K, V, S, Strategy, ConstantScore>(
              bucket, pos, scores, idx, constant_score, epoch);
        }
        g.sync();
        if (g.thread_rank() == 0) {
          bucket->keys(pos)->store(key, cuda::std::memory_order_release);
        }
        found = true;
        done = true;
      }
      if (active && g.thread_rank() == 0) founds[idx] = found;
    }
  }
}

// Gives every non-elected request its representative's found flag and row.
// A request whose representative missed calls `miss` itself.
template <class K, class V, class VecV, class Miss>
__global__ void find_and_assign_broadcast_kernel(
    const K* __restrict keys, V* __restrict values, bool* __restrict founds,
    const size_t dim, const size_t vec_dim,
    const BatchDedup::Word* __restrict dedup_set,
    const uint32_t* __restrict dedup_slots, const size_t N, const Miss miss) {
  constexpr uint32_t TILE = FindAndAssignLayout::kTile;
  auto g = cg::tiled_partition<TILE>(cg::this_thread_block());
  for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < N;
       t += size_t(blockDim.x) * gridDim.x) {
    const size_t idx = t / TILE;
    const uint32_t slot = dedup_slots[idx];
    if (slot == BatchDedup::kNoSlot) continue;
    const size_t rep = static_cast<uint32_t>(dedup_set[slot]);
    if (rep == idx) continue;
    const bool found = founds[rep];
    V* row = values + idx * dim;
    if (found) {
      find_and_assign_copy_row<VecV>(g, values + rep * dim, row, vec_dim);
    } else {
      miss(g, idx, keys[idx], row, dim);
    }
    if (g.thread_rank() == 0) founds[idx] = found;
  }
}

/*
 * Launches the fused kernel on `stream` (and, with `reps_only`, the
 * broadcast kernel). `dedup_set`/`dedup_slots` come from
 * launch_batch_dedup_mark on the same keys, or are both nullptr. With
 * ConstantScore, `assigned_scores` (if not nullptr) receives
 * `constant_score` at every index.
 */
template <class K, class V, class S, int Strategy, bool ConstantScore,
          class Miss = FindAndAssignIgnoreMiss>
void launch_find_and_assign_scores(
    Bucket<K, V, S>* buckets, const size_t buckets_num, const size_t dim,
    const K* keys, V* values, bool* founds, const S* scores,
    const S constant_score, S* assigned_scores, const S epoch,
    const BatchDedup::Word* dedup_set, const uint32_t* dedup_slots,
    const size_t n, const bool key_lock, bool reps_only, cudaStream_t stream,
    const Miss miss = Miss()) {
  using Layout = FindAndAssignLayout;
  if (n == 0) return;
  if (dedup_slots == nullptr) reps_only = false;
  if (key_lock && dedup_slots != nullptr) reps_only = true;
  const HkvFastBucketDiv div(buckets_num);
  const size_t N = n * Layout::kTile;
  const size_t grid = SAFE_GET_GRID_SIZE(N, Layout::kBlock);
  const size_t row_bytes = dim * sizeof(V);
  const bool wide = row_bytes % sizeof(uint4) == 0 &&
                    reinterpret_cast<uintptr_t>(values) % sizeof(uint4) == 0;
  auto launch = [&](auto vec_tag, auto lock_tag) {
    using VecV = decltype(vec_tag);
    constexpr bool KeyLock = decltype(lock_tag)::value;
    const size_t vec_dim = row_bytes / sizeof(VecV);
    find_and_assign_scores_kernel<K, V, S, Strategy, ConstantScore, KeyLock,
                                  VecV, Miss>
        <<<grid, Layout::kBlock, 0, stream>>>(
            buckets, div, dim, vec_dim, keys, values, founds, scores,
            constant_score, assigned_scores, epoch, dedup_set, dedup_slots,
            reps_only, N, miss);
    if (reps_only) {
      find_and_assign_broadcast_kernel<K, V, VecV, Miss>
          <<<grid, Layout::kBlock, 0, stream>>>(keys, values, founds, dim,
                                                vec_dim, dedup_set, dedup_slots,
                                                N, miss);
    }
  };
  if (wide) {
    if (key_lock)
      launch(uint4{}, std::true_type{});
    else
      launch(uint4{}, std::false_type{});
  } else {
    if (key_lock)
      launch(V{}, std::true_type{});
    else
      launch(V{}, std::false_type{});
  }
}

}  // namespace merlin
}  // namespace nv
