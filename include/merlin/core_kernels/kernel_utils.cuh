/*
 * Copyright (c) 2023, NVIDIA CORPORATION.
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

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_pipeline.h>
#include <cuda/barrier>
#include <mutex>
#include <thread>
#include <vector>
#include "../types.cuh"
#include "../utils.cuh"

using namespace cooperative_groups;
namespace cg = cooperative_groups;

namespace nv {
namespace merlin {

// Vector Type of digests for memory access.
using VecD_Load = byte16;
// Vector Type of digests for computation.
using VecD_Comp = byte4;

__forceinline__ __device__ VecD_Comp load_digest_word(const D* source) {
  return atomicCAS(reinterpret_cast<unsigned int*>(const_cast<D*>(source)), 0U,
                   0U);
}

__forceinline__ __device__ VecD_Load load_digest_vector(const D* source) {
  return {load_digest_word(source), load_digest_word(source + 4),
          load_digest_word(source + 8), load_digest_word(source + 12)};
}

__forceinline__ __device__ void store_digest(D* destination, D digest) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(destination);
  auto word = reinterpret_cast<unsigned int*>(address & ~uintptr_t{3});
  const uint32_t shift = (address & 3) * 8;
  const uint32_t mask = 0xffU << shift;
  uint32_t observed = atomicCAS(word, 0U, 0U);
  uint32_t expected;
  do {
    expected = observed;
    const uint32_t desired =
        (expected & ~mask) | (static_cast<uint32_t>(digest) << shift);
    observed = atomicCAS(word, expected, desired);
  } while (observed != expected);
}

template <typename S>
__forceinline__ __device__ S load_bucket_score(const S* source) {
  return reinterpret_cast<const AtomicScore<S>*>(source)->load(
      cuda::std::memory_order_relaxed);
}

template <typename S>
__forceinline__ __device__ void store_bucket_score(S* destination, S score) {
  reinterpret_cast<AtomicScore<S>*>(destination)
      ->store(score, cuda::std::memory_order_relaxed);
}

template <int COUNT, typename S>
__forceinline__ __device__ void copy_bucket_scores(S* destination,
                                                   const S* source) {
#pragma unroll
  for (int index = 0; index < COUNT; ++index) {
    destination[index] = load_bucket_score(source + index);
  }
}

template <typename T>
__forceinline__ __device__ T* __shfl_sync_ptr(uint32_t mask, T* var,
                                              int srcLane,
                                              int width = warpSize) {
  uint64_t var64 = reinterpret_cast<uint64_t>(var);
  var64 = __shfl_sync(mask, var64, srcLane, width);
  return reinterpret_cast<T*>(var64);
}

// Select from double buffer.
// If i % 2 == 0, select buffer 0, else buffer 1.
__forceinline__ __device__ int same_buf(int i) { return (i & 0x01) ^ 0; }
// If i % 2 == 0, select buffer 1, else buffer 0.
__forceinline__ __device__ int diff_buf(int i) { return (i & 0x01) ^ 1; }

/**
 * Digest functions for single-bucket mode.
 *
 * A digest is a 1-byte fingerprint (bits [32:39] of the Murmur3 hash) stored
 * alongside each key in the bucket.  During lookup, the warp first performs a
 * SIMD comparison (`__vcmpeq4`) of the target digest against all 128 stored
 * digests.  Only slots whose digest matches proceed to full 8-byte key
 * comparison.  With a random 8-bit digest, the expected false-positive rate
 * is 1/256 per occupied slot, reducing full-key comparisons from O(bucket_size)
 * to ~0.5 per lookup miss.
 *
 * NOTE: Some pipeline kernels (lookup.cuh, contains.cuh) compute the target
 * digest inline as `hashed_key >> 32` for performance, bypassing
 * `get_digest()`. Any change to the digest derivation must be reflected in
 * those locations too.
 */

template <typename K>
__forceinline__ __device__ D empty_digest() {
  // NOTE: empty_digest must always return the real hash-derived value,
  // even under DISABLE_DIGEST, so the kernel can distinguish empty
  // slots from occupied ones.
  const K hashed_key = Murmur3HashDevice(static_cast<K>(EMPTY_KEY));
  return static_cast<D>(hashed_key >> 32);
}

template <typename K>
__forceinline__ __device__ D reclaim_digest() {
  // NOTE: reclaim_digest must always return the real value (see empty_digest).
  const K hashed_key = Murmur3HashDevice(static_cast<K>(RECLAIM_KEY));
  return static_cast<D>(hashed_key >> 32);
}

// Target digest for a given key (bits [32:39] of Murmur3 hash).
template <typename K>
__forceinline__ __device__ D get_digest(const K& key) {
#ifdef DISABLE_DIGEST
  return static_cast<D>(0x01);
#else
  const K hashed_key = Murmur3HashDevice(key);
  return static_cast<D>(hashed_key >> 32);
#endif
}

// Pack digest into all 4 bytes for SIMD `__vcmpeq4` comparison.
template <typename K>
__forceinline__ __device__ VecD_Comp digests_from_hashed(const K& hashed_key) {
#ifdef DISABLE_DIGEST
  D digest = static_cast<D>(0x01);
#else
  D digest = static_cast<D>(hashed_key >> 32);
#endif
  // Set every byte in VecD_Comp to `digest`.
  return static_cast<VecD_Comp>(__byte_perm(digest, digest, 0x0000));
}

// Pack empty-key digest into all 4 bytes for SIMD comparison.
template <typename K>
__forceinline__ __device__ VecD_Comp empty_digests() {
  // NOTE: must always use real empty_digest (see empty_digest note).
  D digest = empty_digest<K>();
  return static_cast<VecD_Comp>(__byte_perm(digest, digest, 0x0000));
}

// Position alignment.
template <uint32_t ALIGN_SIZE>
__forceinline__ __device__ uint32_t align_to(uint32_t& pos) {
  constexpr uint32_t MASK = 0xffffffffU - (ALIGN_SIZE - 1);
  return pos & MASK;
}

template <typename ElementType>
__forceinline__ __device__ void LDGSTS(ElementType* dst,
                                       const ElementType* src);

template <>
__forceinline__ __device__ void LDGSTS<byte>(byte* dst, const byte* src) {
  byte element = *src;
  *dst = element;
}

template <>
__forceinline__ __device__ void LDGSTS<byte2>(byte2* dst, const byte2* src) {
  byte2 element = *src;
  *dst = element;
}

// Require compute ability >= 8.0
template <typename ElementType>
__forceinline__ __device__ void LDGSTS(ElementType* dst,
                                       const ElementType* src) {
  __pipeline_memcpy_async(dst, src, sizeof(ElementType));
}

template <typename S, typename K, int BUCKET_SIZE = 128>
struct CopyScoreEmpty {
  __forceinline__ __device__ static S* get_base_ptr(K** keys_ptr, int offset) {
    return nullptr;
  }
  __forceinline__ __device__ static void ldg_sts(S* dst, const S* src) {}
  __forceinline__ __device__ static void ldg_sts_atomic(S* dst, const S* src) {}
  __forceinline__ __device__ static S lgs(const S* src) { return 0; }
  __forceinline__ __device__ static void stg(S* dst, const S score_) {}
};

template <typename S, typename K, int BUCKET_SIZE = 128>
struct CopyScoreByPassCache {
  __forceinline__ __device__ static S* get_base_ptr(K** keys_ptr, int offset) {
    return reinterpret_cast<S*>(keys_ptr[offset] + BUCKET_SIZE);
  }

  __forceinline__ __device__ static void ldg_sts(S* dst, const S* src) {
    LDGSTS<S>(dst, src);
  }

  __forceinline__ __device__ static void ldg_sts_atomic(S* dst, const S* src) {
    *dst = load_bucket_score(src);
  }

  __forceinline__ __device__ static S lgs(const S* src) { return src[0]; }

  __forceinline__ __device__ static void stg(S* dst, const S score_) {
    __stcs(dst, score_);
  }
};

template <typename VecV = byte16, int GROUP_SIZE = 16>
struct CopyValueOneGroup {
  __forceinline__ __device__ static void ldg_sts(int rank, VecV* dst,
                                                 const VecV* src, int dim) {
    int offset = rank;
    if (offset < dim) LDGSTS<VecV>(dst + offset, src + offset);
  }

  __forceinline__ __device__ static void lds_stg(int rank, VecV* dst,
                                                 const VecV* src, int dim) {
    int offset = rank;
    if (offset < dim) {
      VecV vec_v = src[offset];
      __stcs(dst + offset, vec_v);
    }
  }
};

template <typename VecV = byte16, int GROUP_SIZE = 16>
struct CopyValueTwoGroup {
  __forceinline__ __device__ static void ldg_sts(int rank, VecV* dst,
                                                 const VecV* src,
                                                 const int dim) {
    int offset = rank;
    LDGSTS<VecV>(dst + offset, src + offset);
    offset += GROUP_SIZE;
    if (offset < dim) LDGSTS<VecV>(dst + offset, src + offset);
  }

  __forceinline__ __device__ static void lds_stg(int rank, VecV* dst,
                                                 const VecV* src,
                                                 const int dim) {
    int offset = rank;
    const VecV vec_v = src[offset];
    __stcs(dst + offset, vec_v);
    offset += GROUP_SIZE;
    if (offset < dim) {
      const VecV vec_v = src[offset];
      __stcs(dst + offset, vec_v);
    }
  }
};

template <typename VecV = byte16, int GROUP_SIZE = 16>
struct CopyValueMultipleGroup {
  __forceinline__ __device__ static void ldg_sts(int rank, VecV* dst,
                                                 const VecV* src,
                                                 const int dim) {
    for (int offset = rank; offset < dim; offset += GROUP_SIZE) {
      LDGSTS<VecV>(dst + offset, src + offset);
    }
  }

  __forceinline__ __device__ static void lds_stg(int rank, VecV* dst,
                                                 const VecV* src,
                                                 const int dim) {
    for (int offset = rank; offset < dim; offset += GROUP_SIZE) {
      VecV vec_v = src[offset];
      __stcs(dst + offset, vec_v);
    }
  }

  __forceinline__ __device__ static void ldg_stg(int rank, VecV* dst,
                                                 const VecV* src,
                                                 const int dim) {
    for (int offset = rank; offset < dim; offset += GROUP_SIZE) {
      VecV vec_v = __ldcs(src + offset);
      __stcs(dst + offset, vec_v);
    }
  }
};

template <typename K, typename S>
__forceinline__ __device__ void evict_key_score(K* evicted_keys,
                                                S* evicted_scores,
                                                const uint32_t evict_idx,
                                                const K& key, const S& score) {
  // Cache with evict_first strategy.
  __stcs(evicted_keys + evict_idx, key);
  if (evicted_scores != nullptr) {
    __stcs(evicted_scores + evict_idx, score);
  }
};

template <class K, class V, class S, int Strategy>
struct ScoreFunctor;

constexpr int EPOCH_BITS = 32;

constexpr uint64_t EPOCH_BITS_MASK = UINT64_C(0xFFFFFFFF00000000);
constexpr uint64_t SCORE_BITS_MASK = UINT64_C(0xFFFFFFFF);
constexpr uint64_t SCORE_32BIT_MAX = UINT64_C(0xFFFFFFFF);
/* The granularity of timestamp in the lower 32 bits is 1.048576ms. */
static constexpr int RSHIFT_ON_NANO = 20;

template <class S>
__forceinline__ __device__ S make_epoch(const S& epoch) {
  return epoch << EPOCH_BITS;
}

template <class S>
__forceinline__ __device__ S make_nano() {
  return (SCORE_BITS_MASK & (device_nano<S>() >> RSHIFT_ON_NANO));
}

template <class K, class V, class S>
struct ScoreFunctor<K, V, S, EvictStrategyInternal::kLru> {
  static constexpr cuda::std::memory_order LOCK_MEM_ORDER =
      cuda::std::memory_order_acquire;
  static constexpr cuda::std::memory_order UNLOCK_MEM_ORDER =
      cuda::std::memory_order_release;
  using BUCKET = Bucket<K, V, S>;

  __forceinline__ __device__ static S desired_when_missed(
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    return device_nano<S>();
  }

  __forceinline__ __device__ static void update(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& desired_score_when_missed, const bool new_insert) {
    bucket->scores(key_pos)->store(desired_score_when_missed,
                                   cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_with_digest(
      K* __restrict bucket_key_ptr, const uint32_t& key_pos,
      const S* __restrict const input_scores, const uint32_t& key_idx,
      const S& desired_score_when_missed, const uint32_t& bucket_capacity,
      const D& digest, const bool new_insert) {
    S* dst_score_ptr = BUCKET::scores(bucket_key_ptr, bucket_capacity, key_pos);
    D* dst_digest_ptr =
        BUCKET::digests(bucket_key_ptr, bucket_capacity, key_pos);
    store_digest(dst_digest_ptr, digest);
    store_bucket_score(dst_score_ptr, device_nano<S>());
    return;
  }

  __forceinline__ __device__ static void update_score_without_key_lock(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* input_scores, const uint32_t key_idx,
      const S desired_score_when_missed) {
    store_bucket_score(
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos),
        device_nano<S>());
  }

  __forceinline__ __device__ static void update_without_missed(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    bucket->scores(key_pos)->store(device_nano<S>(),
                                   cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_without_missed(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* __restrict const input_scores,
      const int key_idx, const S& epoch) {
    S* dst_score_ptr =
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos);
    store_bucket_score(dst_score_ptr, device_nano<S>());
  }
};

template <class K, class V, class S>
struct ScoreFunctor<K, V, S, EvictStrategyInternal::kLfu> {
  static constexpr cuda::std::memory_order LOCK_MEM_ORDER =
      cuda::std::memory_order_acquire;
  static constexpr cuda::std::memory_order UNLOCK_MEM_ORDER =
      cuda::std::memory_order_release;
  using BUCKET = Bucket<K, V, S>;

  // Saturating add: returns a + b, capped at MAX_SCORE - 1 to avoid
  // collision with sentinel values.
  __forceinline__ __device__ static S saturating_add(S a, S b) {
    constexpr S CAP = static_cast<S>(MAX_SCORE) - 1;
    if (b >= CAP || a >= CAP - b) return CAP;
    return a + b;
  }

  __forceinline__ __device__ static S desired_when_missed(
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    return saturating_add(S{0}, input_scores[key_idx]);
  }

  __forceinline__ __device__ static void update(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& desired_score_when_missed, const bool new_insert) {
    if (input_scores == nullptr) return;
    if (new_insert) {
      bucket->scores(key_pos)->store(
          saturating_add(S{0}, input_scores[key_idx]),
          cuda::std::memory_order_relaxed);
    } else {
      S old_score =
          bucket->scores(key_pos)->load(cuda::std::memory_order_relaxed);
      S new_score = saturating_add(old_score, input_scores[key_idx]);
      bucket->scores(key_pos)->store(new_score,
                                     cuda::std::memory_order_relaxed);
    }
    return;
  }

  __forceinline__ __device__ static void update_with_digest(
      K* __restrict bucket_key_ptr, const uint32_t& key_pos,
      const S* __restrict const input_scores, const uint32_t& key_idx,
      const S& desired_score_when_missed, const uint32_t& bucket_capacity,
      const D& digest, const bool new_insert) {
    if (input_scores == nullptr) return;

    S* dst_score_ptr = BUCKET::scores(bucket_key_ptr, bucket_capacity, key_pos);
    D* dst_digest_ptr =
        BUCKET::digests(bucket_key_ptr, bucket_capacity, key_pos);
    store_digest(dst_digest_ptr, digest);
    if (new_insert) {
      store_bucket_score(dst_score_ptr,
                         saturating_add(S{0}, input_scores[key_idx]));
    } else {
      store_bucket_score(dst_score_ptr,
                         saturating_add(load_bucket_score(dst_score_ptr),
                                        input_scores[key_idx]));
    }
    return;
  }

  __forceinline__ __device__ static void update_score_without_key_lock(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* input_scores, const uint32_t key_idx,
      const S desired_score_when_missed) {
    if (input_scores == nullptr) return;
    auto current_score = reinterpret_cast<AtomicScore<S>*>(
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos));
    const S increment = input_scores[key_idx];
    S expected = current_score->load(cuda::std::memory_order_relaxed);
    S desired;
    do {
      desired = saturating_add(expected, increment);
    } while (!current_score->compare_exchange_weak(
        expected, desired, cuda::std::memory_order_relaxed,
        cuda::std::memory_order_relaxed));
  }

  __forceinline__ __device__ static void update_without_missed(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    if (input_scores == nullptr) return;
    S old_score =
        bucket->scores(key_pos)->load(cuda::std::memory_order_relaxed);
    S new_score = saturating_add(old_score, input_scores[key_idx]);
    bucket->scores(key_pos)->store(new_score, cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_without_missed(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* __restrict const input_scores,
      const int key_idx, const S& epoch) {
    if (input_scores == nullptr) return;
    S* dst_score_ptr =
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos);
    store_bucket_score(dst_score_ptr,
                       saturating_add(load_bucket_score(dst_score_ptr),
                                      input_scores[key_idx]));
  }
};

template <class K, class V, class S>
struct ScoreFunctor<K, V, S, EvictStrategyInternal::kEpochLru> {
  static constexpr cuda::std::memory_order LOCK_MEM_ORDER =
      cuda::std::memory_order_acquire;
  static constexpr cuda::std::memory_order UNLOCK_MEM_ORDER =
      cuda::std::memory_order_release;
  using BUCKET = Bucket<K, V, S>;

  __forceinline__ __device__ static S desired_when_missed(
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    if (epoch == static_cast<S>(IGNORED_GLOBAL_EPOCH) &&
        input_scores != nullptr) {
      return input_scores[key_idx];
    }
    return make_epoch<S>(epoch) | make_nano<S>();
  }

  __forceinline__ __device__ static void update(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& desired_score_when_missed, const bool new_insert) {
    bucket->scores(key_pos)->store(desired_score_when_missed,
                                   cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_with_digest(
      K* __restrict bucket_key_ptr, const uint32_t& key_pos,
      const S* __restrict const input_scores, const uint32_t& key_idx,
      const S& desired_score_when_missed, const uint32_t& bucket_capacity,
      const D& digest, const bool new_insert) {
    S* dst_score_ptr = BUCKET::scores(bucket_key_ptr, bucket_capacity, key_pos);
    D* dst_digest_ptr =
        BUCKET::digests(bucket_key_ptr, bucket_capacity, key_pos);
    store_digest(dst_digest_ptr, digest);
    store_bucket_score(dst_score_ptr, desired_score_when_missed);
    return;
  }

  __forceinline__ __device__ static void update_score_without_key_lock(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* input_scores, const uint32_t key_idx,
      const S desired_score_when_missed) {
    store_bucket_score(
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos),
        desired_score_when_missed);
  }

  __forceinline__ __device__ static void update_without_missed(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    bucket->scores(key_pos)->store(make_epoch<S>(epoch) | make_nano<S>(),
                                   cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_without_missed(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* __restrict const input_scores,
      const int key_idx, const S& epoch) {
    S* dst_score_ptr =
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos);
    store_bucket_score(dst_score_ptr, make_epoch<S>(epoch) | make_nano<S>());
  }
};

template <class K, class V, class S>
struct ScoreFunctor<K, V, S, EvictStrategyInternal::kEpochLfu> {
  static constexpr cuda::std::memory_order LOCK_MEM_ORDER =
      cuda::std::memory_order_acquire;
  static constexpr cuda::std::memory_order UNLOCK_MEM_ORDER =
      cuda::std::memory_order_release;
  using BUCKET = Bucket<K, V, S>;

  __forceinline__ __device__ static S desired_when_missed(
      const S* __restrict const input_scores, const int key_idx,
      const S epoch) {
    if (epoch == static_cast<S>(IGNORED_GLOBAL_EPOCH)) {
      return input_scores[key_idx];
    }
    return make_epoch<S>(epoch) | (input_scores[key_idx] & SCORE_BITS_MASK);
  }

  __forceinline__ __device__ static void update(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& desired_score_when_missed, const bool new_insert) {
    S new_score = desired_score_when_missed;
    if (!new_insert) {
      new_score =
          (bucket->scores(key_pos)->load(cuda::std::memory_order_relaxed) &
           SCORE_BITS_MASK);
      if (SCORE_32BIT_MAX - new_score >
          (desired_score_when_missed & SCORE_BITS_MASK)) {
        new_score += desired_score_when_missed;
      } else {
        new_score =
            (desired_score_when_missed & EPOCH_BITS_MASK) | SCORE_32BIT_MAX;
      }
    }
    bucket->scores(key_pos)->store(new_score, cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_with_digest(
      K* __restrict bucket_key_ptr, const uint32_t& key_pos,
      const S* __restrict const input_scores, const uint32_t& key_idx,
      const S& desired_score_when_missed, const uint32_t& bucket_capacity,
      const D& digest, const bool new_insert) {
    S new_score = desired_score_when_missed;
    S* dst_score_ptr = BUCKET::scores(bucket_key_ptr, bucket_capacity, key_pos);
    D* dst_digest_ptr =
        BUCKET::digests(bucket_key_ptr, bucket_capacity, key_pos);
    if (!new_insert) {
      new_score = (load_bucket_score(dst_score_ptr) & SCORE_BITS_MASK);
      if (SCORE_32BIT_MAX - new_score >
          (desired_score_when_missed & SCORE_BITS_MASK)) {
        new_score += desired_score_when_missed;
      } else {
        new_score =
            (desired_score_when_missed & EPOCH_BITS_MASK) | SCORE_32BIT_MAX;
      }
    }
    store_digest(dst_digest_ptr, digest);
    store_bucket_score(dst_score_ptr, new_score);
    return;
  }

  __forceinline__ __device__ static void update_score_without_key_lock(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* input_scores, const uint32_t key_idx,
      const S desired_score_when_missed) {
    auto current_score = reinterpret_cast<AtomicScore<S>*>(
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos));
    S expected = current_score->load(cuda::std::memory_order_relaxed);
    S desired;
    do {
      desired = expected & SCORE_BITS_MASK;
      if (SCORE_32BIT_MAX - desired >
          (desired_score_when_missed & SCORE_BITS_MASK)) {
        desired += desired_score_when_missed;
      } else {
        desired =
            (desired_score_when_missed & EPOCH_BITS_MASK) | SCORE_32BIT_MAX;
      }
    } while (!current_score->compare_exchange_weak(
        expected, desired, cuda::std::memory_order_relaxed,
        cuda::std::memory_order_relaxed));
  }

  __forceinline__ __device__ static void update_without_missed(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    if (input_scores == nullptr) return;
    S new_score =
        (bucket->scores(key_pos)->load(cuda::std::memory_order_relaxed) &
         SCORE_BITS_MASK);
    if (SCORE_32BIT_MAX - new_score >
        (input_scores[key_idx] & SCORE_BITS_MASK)) {
      new_score +=
          (make_epoch<S>(epoch) | (input_scores[key_idx] & SCORE_BITS_MASK));
    } else {
      new_score = make_epoch<S>(epoch) | SCORE_32BIT_MAX;
    }

    bucket->scores(key_pos)->store(new_score, cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_without_missed(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* __restrict const input_scores,
      const int key_idx, const S& epoch) {
    if (input_scores == nullptr) return;
    S* dst_score_ptr =
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos);
    S new_score = load_bucket_score(dst_score_ptr) & SCORE_BITS_MASK;
    if (SCORE_32BIT_MAX - new_score >
        (input_scores[key_idx] & SCORE_BITS_MASK)) {
      new_score +=
          (make_epoch<S>(epoch) | (input_scores[key_idx] & SCORE_BITS_MASK));
    } else {
      new_score = make_epoch<S>(epoch) | SCORE_32BIT_MAX;
    }
    store_bucket_score(dst_score_ptr, new_score);
  }
};

template <class K, class V, class S>
struct ScoreFunctor<K, V, S, EvictStrategyInternal::kCustomized> {
  static constexpr cuda::std::memory_order LOCK_MEM_ORDER =
      cuda::std::memory_order_acquire;
  static constexpr cuda::std::memory_order UNLOCK_MEM_ORDER =
      cuda::std::memory_order_release;
  using BUCKET = Bucket<K, V, S>;

  __forceinline__ __device__ static S desired_when_missed(
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    return input_scores[key_idx];
  }

  __forceinline__ __device__ static void update(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& desired_score_when_missed, const bool new_insert) {
    bucket->scores(key_pos)->store(desired_score_when_missed,
                                   cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_with_digest(
      K* __restrict bucket_key_ptr, const uint32_t& key_pos,
      const S* __restrict const input_scores, const uint32_t& key_idx,
      const S& desired_score_when_missed, const uint32_t& bucket_capacity,
      const D& digest, const bool new_insert) {
    S* dst_score_ptr = BUCKET::scores(bucket_key_ptr, bucket_capacity, key_pos);
    D* dst_digest_ptr =
        BUCKET::digests(bucket_key_ptr, bucket_capacity, key_pos);
    store_digest(dst_digest_ptr, digest);
    store_bucket_score(dst_score_ptr, desired_score_when_missed);
    return;
  }
  __forceinline__ __device__ static void update_score_without_key_lock(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* input_scores, const uint32_t key_idx,
      const S desired_score_when_missed) {
    store_bucket_score(
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos),
        desired_score_when_missed);
  }

  __forceinline__ __device__ static void update_without_missed(
      BUCKET* __restrict bucket, const int key_pos,
      const S* __restrict const input_scores, const int key_idx,
      const S& epoch) {
    if (input_scores == nullptr) return;
    bucket->scores(key_pos)->store(input_scores[key_idx],
                                   cuda::std::memory_order_relaxed);
    return;
  }

  __forceinline__ __device__ static void update_without_missed(
      K* bucket_keys_ptr, const uint32_t bucket_capacity,
      const uint32_t key_pos, const S* __restrict const input_scores,
      const int key_idx, const S& epoch) {
    if (input_scores == nullptr) return;
    S* dst_score_ptr =
        BUCKET::scores(bucket_keys_ptr, bucket_capacity, key_pos);
    store_bucket_score(dst_score_ptr, input_scores[key_idx]);
  }
};

template <class V, uint32_t TILE_SIZE = 4>
__device__ __forceinline__ void copy_vector(
    cg::thread_block_tile<TILE_SIZE> const& g, const V* src, V* dst,
    const size_t dim) {
  for (auto i = g.thread_rank(); i < dim; i += g.size()) {
    dst[i] = src[i];
  }
}

template <class K, class V, class S>
__forceinline__ __device__ Bucket<K, V, S>* get_key_position(
    Bucket<K, V, S>* __restrict buckets, const K key, size_t& bkt_idx,
    size_t& start_idx, const size_t buckets_num, const size_t bucket_max_size) {
  const K hashed_key = Murmur3HashDevice(key);
  const size_t global_idx = hashed_key % (buckets_num * bucket_max_size);
  bkt_idx = global_idx / bucket_max_size;
  start_idx = global_idx % bucket_max_size;
  start_idx -= start_idx % 4;
  return buckets + bkt_idx;
}

__forceinline__ __device__ uint32_t get_start_position(
    const uint64_t& global_idx, const uint64_t& bucket_capacity) {
  uint32_t start_idx = global_idx & (bucket_capacity - 1);
  start_idx -= start_idx % 4;
  return start_idx;
}

template <class K, class V, class S, uint32_t TILE_SIZE = 4>
__device__ __forceinline__ OccupyResult find_without_lock(
    cg::thread_block_tile<TILE_SIZE> g, Bucket<K, V, S>* __restrict__ bucket,
    const K desired_key, const size_t start_idx, int& key_pos, int& src_lane,
    const size_t bucket_max_size) {
  K expected_key = static_cast<K>(EMPTY_KEY);

  AtomicKey<K>* current_key;

  unsigned vote = 0;

  for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
       tile_offset += TILE_SIZE) {
    key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

    current_key = bucket->keys(key_pos);

    expected_key = current_key->load(cuda::std::memory_order_relaxed);
    vote = g.ballot(desired_key == expected_key);
    if (vote) {
      src_lane = __ffs(vote) - 1;
      key_pos = g.shfl(key_pos, src_lane);
      return OccupyResult::DUPLICATE;
    }
    vote = g.ballot(expected_key == static_cast<K>(EMPTY_KEY));
    if (vote) break;
  }
  return OccupyResult::CONTINUE;
}

template <class K, class V, class S, uint32_t TILE_SIZE = 4,
          bool RetryLocked = false>
__device__ __inline__ OccupyResult find_and_lock_when_vacant(
    cg::thread_block_tile<TILE_SIZE> g, Bucket<K, V, S>* __restrict__ bucket,
    const K desired_key, const S desired_score, K& evicted_key,
    const size_t start_idx, int& key_pos, int& src_lane,
    const size_t bucket_max_size) {
  K expected_key = static_cast<K>(EMPTY_KEY);

  AtomicKey<K>* current_key;
  AtomicScore<S>* current_score;

  K local_min_score_key = static_cast<K>(EMPTY_KEY);

  S local_min_score_val = static_cast<S>(MAX_SCORE);
  S temp_min_score_val = static_cast<S>(MAX_SCORE);
  int local_min_score_pos = -1;

  unsigned vote = 0;
  bool result = false;

  for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
       tile_offset += TILE_SIZE) {
    key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

    current_key = bucket->keys(key_pos);

    // Step 1: try find and lock the desired_key.
    do {
      if constexpr (RetryLocked) {
        // A nonmatching CAS has relaxed load semantics. Avoid its RMW
        // transaction; matching keys still acquire the original slot lock.
        expected_key = current_key->load(cuda::std::memory_order_relaxed);
        result = false;
        if (expected_key == desired_key) {
          result = current_key->compare_exchange_strong(
              expected_key, static_cast<K>(LOCKED_KEY),
              cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
        }
      } else {
        expected_key = desired_key;
        result = current_key->compare_exchange_strong(
            expected_key, static_cast<K>(LOCKED_KEY),
            cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
      }
      vote = g.ballot(result);
      if (vote) {
        src_lane = __ffs(vote) - 1;
        key_pos = g.shfl(key_pos, src_lane);
        return OccupyResult::DUPLICATE;
      }
      vote = g.ballot(expected_key == static_cast<K>(LOCKED_KEY));
      if (vote) {
        if constexpr (RetryLocked) return OccupyResult::CONTINUE;
        continue;
      }
      vote = g.ballot(expected_key == static_cast<K>(EMPTY_KEY));
      if (vote) break;
    } while (vote != 0);

    // Step 2: (TBD)try find empty location.
    while (vote) {
      src_lane = __ffs(vote) - 1;
      if (src_lane == g.thread_rank()) {
        expected_key = static_cast<K>(EMPTY_KEY);
        result = current_key->compare_exchange_strong(
            expected_key, static_cast<K>(LOCKED_KEY),
            cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
      }
      result = g.shfl(result, src_lane);
      if (result) {
        key_pos = g.shfl(key_pos, src_lane);
        return OccupyResult::OCCUPIED_EMPTY;
      }
      result = g.shfl((expected_key == desired_key ||
                       expected_key == static_cast<K>(LOCKED_KEY)),
                      src_lane);
      if (result) {
        return OccupyResult::CONTINUE;
      }
      vote -= ((unsigned(0x1)) << src_lane);
    }
  }

  for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
       tile_offset += TILE_SIZE) {
    key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

    current_score = bucket->scores(key_pos);

    // Step 4: record min score location.
    temp_min_score_val = current_score->load(cuda::std::memory_order_relaxed);
    if (local_min_score_pos < 0 || temp_min_score_val < local_min_score_val) {
      expected_key =
          bucket->keys(key_pos)->load(cuda::std::memory_order_relaxed);
      if (expected_key != static_cast<K>(LOCKED_KEY) &&
          expected_key != static_cast<K>(EMPTY_KEY)) {
        local_min_score_key = expected_key;
        local_min_score_val = temp_min_score_val;
        local_min_score_pos = key_pos;
      }
    }
  }
  // Step 5: insert by evicting some one.
  const S global_min_score_val =
      cg::reduce(g, local_min_score_val, cg::less<S>());
  vote = g.ballot(local_min_score_pos >= 0 &&
                  local_min_score_val <= global_min_score_val);
  src_lane = vote ? __ffs(vote) - 1 : 0;
  if (!vote) {
    return OccupyResult::CONTINUE;
  }
  if (desired_score < global_min_score_val) {
    return OccupyResult::REFUSED;
  }
  if (vote) {
    result = false;
    if (src_lane == g.thread_rank()) {
      // TBD: Here can be compare_exchange_weak. Do benchmark.
      current_key = bucket->keys(local_min_score_pos);
      current_score = bucket->scores(local_min_score_pos);
      evicted_key = local_min_score_key;
      result = current_key->compare_exchange_strong(
          local_min_score_key, static_cast<K>(LOCKED_KEY),
          cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);

      // Need to recover when fail.
      if (result && (current_score->load(cuda::std::memory_order_relaxed) >
                     global_min_score_val)) {
        current_key->store(local_min_score_key,
                           cuda::std::memory_order_release);
        result = false;
      }
    }
    result = g.shfl(result, src_lane);
    if (result) {
      // Not every `evicted_key` is correct expect the `src_lane` thread.
      key_pos = g.shfl(local_min_score_pos, src_lane);
      bool reclaimed = false;
      if (src_lane == g.thread_rank()) {
        reclaimed = evicted_key == static_cast<K>(RECLAIM_KEY);
      }
      return g.shfl(reclaimed, src_lane) ? OccupyResult::OCCUPIED_RECLAIMED
                                         : OccupyResult::EVICT;
    }
  }
  return OccupyResult::CONTINUE;
}

template <class K, class V, class S, uint32_t TILE_SIZE,
          cuda::std::memory_order LOCK_MEM_ORDER,
          cuda::std::memory_order UNLOCK_MEM_ORDER, bool RetryLocked = false>
__device__ __forceinline__ OccupyResult find_and_lock_when_full(
    cg::thread_block_tile<TILE_SIZE> g, Bucket<K, V, S>* __restrict__ bucket,
    const K desired_key, const S desired_score, K& evicted_key,
    const size_t start_idx, int& key_pos, int& src_lane,
    const size_t bucket_max_size) {
  K expected_key = static_cast<K>(EMPTY_KEY);

  AtomicKey<K>* current_key;
  AtomicScore<S>* current_score;

  K local_min_score_key = static_cast<K>(EMPTY_KEY);

  S local_min_score_val = static_cast<S>(MAX_SCORE);
  S temp_min_score_val = static_cast<S>(MAX_SCORE);
  int local_min_score_pos = -1;

  unsigned vote = 0;
  bool result = false;

  if constexpr (RetryLocked) {
    int match_pos = -1;
    bool saw_locked = false;
    // Read-only probes are batched before collective decisions. Matching
    // ownership is still obtained by the original strong acquire CAS.
    for (uint32_t off = 0; off < bucket_max_size; off += TILE_SIZE) {
      int pos = int((start_idx + off + g.thread_rank()) % bucket_max_size);
      K observed = bucket->keys(pos)->load(cuda::std::memory_order_relaxed);
      if (observed == desired_key && match_pos < 0) match_pos = pos;
      saw_locked |= observed == static_cast<K>(LOCKED_KEY);
    }
    unsigned matches = g.ballot(match_pos >= 0);
    if (matches) {
      src_lane = __ffs(matches) - 1;
      bool acquired = false;
      K actual = desired_key;
      if (g.thread_rank() == src_lane)
        acquired = bucket->keys(match_pos)->compare_exchange_strong(
            actual, static_cast<K>(LOCKED_KEY), LOCK_MEM_ORDER,
            cuda::std::memory_order_relaxed);
      acquired = g.shfl(acquired, src_lane);
      if (acquired) {
        key_pos = g.shfl(match_pos, src_lane);
        return OccupyResult::DUPLICATE;
      }
      saw_locked |= actual == static_cast<K>(LOCKED_KEY);
    }
    if (g.any(saw_locked)) return OccupyResult::CONTINUE;
  } else {
    for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
         tile_offset += TILE_SIZE) {
      key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

      current_key = bucket->keys(key_pos);

      // Step 1: try find and lock the desired_key.
      do {
        if constexpr (RetryLocked) {
          // A nonmatching CAS has relaxed load semantics. Avoid its RMW
          // transaction; matching keys still acquire the original slot lock.
          expected_key = current_key->load(cuda::std::memory_order_relaxed);
          result = false;
          if (expected_key == desired_key) {
            result = current_key->compare_exchange_strong(
                expected_key, static_cast<K>(LOCKED_KEY), LOCK_MEM_ORDER,
                cuda::std::memory_order_relaxed);
          }
        } else {
          expected_key = desired_key;
          result = current_key->compare_exchange_strong(
              expected_key, static_cast<K>(LOCKED_KEY), LOCK_MEM_ORDER,
              cuda::std::memory_order_relaxed);
        }
        vote = g.ballot(result);
        if (vote) {
          src_lane = __ffs(vote) - 1;
          key_pos = g.shfl(key_pos, src_lane);
          return OccupyResult::DUPLICATE;
        }
        vote = g.ballot(expected_key == static_cast<K>(LOCKED_KEY));
        if constexpr (RetryLocked) {
          if (vote) return OccupyResult::CONTINUE;
        }
      } while (vote != 0);
    }
  }
  bool min_saw_locked = false;
  for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
       tile_offset += TILE_SIZE) {
    key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

    // Step 2: record min score location.
    temp_min_score_val =
        bucket->scores(key_pos)->load(cuda::std::memory_order_relaxed);
    if constexpr (RetryLocked) {
      // This probe consumes no protected payload. A later successful
      // victim CAS still acquires before revalidation/RMW/write.
      expected_key =
          bucket->keys(key_pos)->load(cuda::std::memory_order_relaxed);
      min_saw_locked |= expected_key == static_cast<K>(LOCKED_KEY);
    }
    if ((RetryLocked && local_min_score_pos < 0) ||
        temp_min_score_val < local_min_score_val) {
      if constexpr (!RetryLocked) {
        while ((expected_key = bucket->keys(key_pos)->load(LOCK_MEM_ORDER)) ==
               static_cast<K>(LOCKED_KEY)) {
        };
      }
      local_min_score_key = expected_key;
      local_min_score_val = temp_min_score_val;
      local_min_score_pos = key_pos;
    }
  }

  if constexpr (RetryLocked)
    if (g.any(min_saw_locked)) return OccupyResult::CONTINUE;

  // Step 3: insert by evicting some one.
  const S global_min_score_val =
      cg::reduce(g, local_min_score_val, cg::less<S>());
  if (desired_score < global_min_score_val) {
    return OccupyResult::REFUSED;
  }
  vote = g.ballot(local_min_score_val <= global_min_score_val);
  if (vote) {
    src_lane = __ffs(vote) - 1;
    result = false;
    if (src_lane == g.thread_rank()) {
      // TBD: Here can be compare_exchange_weak. Do benchmark.
      current_key = bucket->keys(local_min_score_pos);
      current_score = bucket->scores(local_min_score_pos);
      evicted_key = local_min_score_key;
      result = current_key->compare_exchange_strong(
          local_min_score_key, static_cast<K>(LOCKED_KEY), LOCK_MEM_ORDER,
          cuda::std::memory_order_relaxed);

      // Need to recover when fail.
      if (result && (current_score->load(cuda::std::memory_order_relaxed) >
                     global_min_score_val)) {
        current_key->store(local_min_score_key, UNLOCK_MEM_ORDER);
        result = false;
      }
    }
    result = g.shfl(result, src_lane);
    if (result) {
      // Not every `evicted_key` is correct expect the `src_lane` thread.
      key_pos = g.shfl(local_min_score_pos, src_lane);
      return (evicted_key == static_cast<K>(RECLAIM_KEY))
                 ? OccupyResult::OCCUPIED_RECLAIMED
                 : OccupyResult::EVICT;
    }
  }
  return OccupyResult::CONTINUE;
}

template <class K, class V, class S, uint32_t TILE_SIZE>
__device__ __forceinline__ OccupyResult find_and_lock_for_update(
    cg::thread_block_tile<TILE_SIZE> g, Bucket<K, V, S>* __restrict__ bucket,
    const K desired_key, const size_t start_idx, int& key_pos, int& src_lane,
    const size_t bucket_max_size) {
  K expected_key = static_cast<K>(EMPTY_KEY);

  AtomicKey<K>* current_key;

  unsigned vote = 0;
  bool result = false;

  for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
       tile_offset += TILE_SIZE) {
    key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

    current_key = bucket->keys(key_pos);

    // Step 1: try find and lock the desired_key.
    do {
      expected_key = desired_key;
      result = current_key->compare_exchange_strong(
          expected_key, static_cast<K>(LOCKED_KEY),
          cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
      vote = g.ballot(result);
      if (vote) {
        src_lane = __ffs(vote) - 1;
        key_pos = g.shfl(key_pos, src_lane);
        return OccupyResult::DUPLICATE;
      }
      vote = g.ballot(expected_key == static_cast<K>(EMPTY_KEY));
      if (vote) return OccupyResult::REFUSED;
      vote = g.ballot(expected_key == static_cast<K>(LOCKED_KEY));
    } while (vote != 0);
  }
  return OccupyResult::REFUSED;
}

template <class K, class V, class S, uint32_t TILE_SIZE,
          bool CompareAfterLoad = false>
__device__ __forceinline__ OccupyResult try_find_and_lock_for_update(
    cg::thread_block_tile<TILE_SIZE> g, Bucket<K, V, S>* __restrict__ bucket,
    const K desired_key, const size_t start_idx, int& key_pos, int& src_lane,
    const size_t bucket_max_size) {
  // Retry at the caller, together with its copy and key publication. Spinning
  // here can prevent another tile in the warp from publishing a held key.
  K expected_key = static_cast<K>(EMPTY_KEY);

  AtomicKey<K>* current_key;

  unsigned vote = 0;
  bool result = false;

  for (uint32_t tile_offset = 0; tile_offset < bucket_max_size;
       tile_offset += TILE_SIZE) {
    key_pos = (start_idx + tile_offset + g.thread_rank()) % bucket_max_size;

    current_key = bucket->keys(key_pos);

    // Step 1: try find and lock the desired_key.
    {
      if constexpr (CompareAfterLoad) {
        expected_key = current_key->load(cuda::std::memory_order_relaxed);
        result = false;
        if (expected_key == desired_key) {
          result = current_key->compare_exchange_strong(
              expected_key, static_cast<K>(LOCKED_KEY),
              cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
        }
      } else {
        expected_key = desired_key;
        result = current_key->compare_exchange_strong(
            expected_key, static_cast<K>(LOCKED_KEY),
            cuda::std::memory_order_acquire, cuda::std::memory_order_relaxed);
      }
      vote = g.ballot(result);
      if (vote) {
        src_lane = __ffs(vote) - 1;
        key_pos = g.shfl(key_pos, src_lane);
        return OccupyResult::DUPLICATE;
      }
      vote = g.ballot(expected_key == static_cast<K>(LOCKED_KEY));
      if (vote != 0) return OccupyResult::CONTINUE;
      vote = g.ballot(expected_key == static_cast<K>(EMPTY_KEY));
      if (vote) return OccupyResult::REFUSED;
    }
  }
  return OccupyResult::REFUSED;
}

}  // namespace merlin
}  // namespace nv
