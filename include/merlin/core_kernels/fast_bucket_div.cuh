// clang-format off
/***************************************************************************************************
 * Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

// clang-format on

// Adapted from CUTLASS4.3 FastDivmodU64. Here the dividend is hash>>7,
// hence at most 57 bits; dividend+round_up cannot overflow uint64_t.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace nv {
namespace merlin {
struct HkvFastBucketDiv {
  uint64_t divisor = 1, multiplier = 0;
  uint32_t shift = 0, round_up = 0;
  __host__ explicit HkvFastBucketDiv(uint64_t d) : divisor(d) {
    if (!d) return;
    uint64_t x = d;
    while (x >>= 1) ++shift;
    if ((d & (d - 1)) == 0) return;
    uint64_t power = uint64_t(1) << shift;
    unsigned __int128 upper = static_cast<unsigned __int128>(power) << 64;
    uint64_t lo = static_cast<uint64_t>(upper / d);
    multiplier = static_cast<uint64_t>((upper + power) / d);
    round_up = lo == multiplier;
  }
  __device__ __forceinline__ uint64_t remainder57(uint64_t x) const {
    uint64_t q = multiplier ? (__umul64hi(x + round_up, multiplier) >> shift)
                            : (x >> shift);
    return x - q * divisor;
  }
};
}  // namespace merlin
}  // namespace nv
