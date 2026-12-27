// ============================================================================
// Verification Matching Kernels
// ============================================================================

#pragma once

#include "../../screening/schedule/schedule.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace verify {

// The block contains A followed by B, while the permutation stores radial order.
// This mapping restores the global near-earth slot used by the truth-key arrays.
__device__ __forceinline__ int map_block_local_to_global_index(
    int local_object_index,
    int block_a_offset,
    int block_a_count,
    int block_b_offset,
    const int* __restrict__ permutation,
    int object_count) {
    const int permutation_slot = (local_object_index < block_a_count)
        ? (block_a_offset + local_object_index)
        : (block_b_offset + (local_object_index - block_a_count));
    return permutation[permutation_slot < object_count ? permutation_slot : object_count - 1];
}

// Confirmed records start with {idA, idB}; the fourth integer stores dmin^2. The global
// pair key is binary-searched because truth keys are sorted and unique.
__global__ void mark_truth_minimum_distance(
    const int* __restrict__ records,
    int record_stride_ints,
    int record_count,
    const int* __restrict__ permutation,
    int object_count,
    int block_a_offset,
    int block_a_count,
    int block_b_offset,
    const int64_t* __restrict__ truth_pair_keys,
    int truth_pair_count,
    unsigned char* __restrict__ truth_hits,
    unsigned int* __restrict__ minimum_distance_squared_bits) {
    const int record_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (record_index >= record_count) return;

    int object_a_index = map_block_local_to_global_index(
        records[(size_t)record_index * record_stride_ints + 0],
        block_a_offset, block_a_count, block_b_offset, permutation, object_count);
    int object_b_index = map_block_local_to_global_index(
        records[(size_t)record_index * record_stride_ints + 1],
        block_a_offset, block_a_count, block_b_offset, permutation, object_count);
    const float minimum_distance_squared_km2 = __int_as_float(
        records[(size_t)record_index * record_stride_ints + 3]);
    if (object_a_index > object_b_index) {
        const int swap_index = object_a_index;
        object_a_index = object_b_index;
        object_b_index = swap_index;
    }
    const int64_t pair_key = ((int64_t)object_a_index << 32) | (uint32_t)object_b_index;
    int lower_index = 0;
    int upper_index = truth_pair_count - 1;
    while (lower_index <= upper_index) {
        const int middle_index = (lower_index + upper_index) >> 1;
        const int64_t truth_pair_key = truth_pair_keys[middle_index];
        if (truth_pair_key == pair_key) {
            truth_hits[middle_index] = 1;
            atomicMin(&minimum_distance_squared_bits[middle_index],
                      __float_as_uint(fmaxf(minimum_distance_squared_km2, 0.0f)));
            return;
        }
        if (truth_pair_key < pair_key) lower_index = middle_index + 1;
        else upper_index = middle_index - 1;
    }
}

// Offset arc times before unsigned atomic min/max operations; all stored values remain positive.
inline constexpr float ARC_ATOMIC_ORDERING_OFFSET = 100000.0f;

// Candidate and persistent arcs start with {idA, idB, start, end}. Unsigned float atomics are
// valid after the positive offset; the duration and count arrays preserve temporal coverage.
__global__ void mark_truth_arc_extent(
    const int* __restrict__ records,
    int record_stride_ints,
    int record_count,
    const int* __restrict__ permutation,
    int object_count,
    int block_a_offset,
    int block_a_count,
    int block_b_offset,
    const int64_t* __restrict__ truth_pair_keys,
    int truth_pair_count,
    unsigned int* __restrict__ earliest_arc_start_bits,
    unsigned int* __restrict__ latest_arc_end_bits,
    float* __restrict__ total_arc_duration_minutes,
    int* __restrict__ arc_count,
    unsigned int* __restrict__ latest_arc_start_bits) {
    const int record_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (record_index >= record_count) return;
    int object_a_index = map_block_local_to_global_index(
        records[(size_t)record_index * record_stride_ints + 0],
        block_a_offset, block_a_count, block_b_offset, permutation, object_count);
    int object_b_index = map_block_local_to_global_index(
        records[(size_t)record_index * record_stride_ints + 1],
        block_a_offset, block_a_count, block_b_offset, permutation, object_count);
    const float arc_start_minutes = __int_as_float(
        records[(size_t)record_index * record_stride_ints + 2]);
    const float arc_end_minutes = __int_as_float(
        records[(size_t)record_index * record_stride_ints + 3]);
    if (object_a_index > object_b_index) {
        const int swap_index = object_a_index;
        object_a_index = object_b_index;
        object_b_index = swap_index;
    }
    const int64_t pair_key = ((int64_t)object_a_index << 32) | (uint32_t)object_b_index;
    int lower_index = 0;
    int upper_index = truth_pair_count - 1;
    while (lower_index <= upper_index) {
        const int middle_index = (lower_index + upper_index) >> 1;
        const int64_t truth_pair_key = truth_pair_keys[middle_index];
        if (truth_pair_key == pair_key) {
            atomicMin(&earliest_arc_start_bits[middle_index],
                      __float_as_uint(arc_start_minutes + ARC_ATOMIC_ORDERING_OFFSET));
            atomicMax(&latest_arc_end_bits[middle_index],
                      __float_as_uint(arc_end_minutes + ARC_ATOMIC_ORDERING_OFFSET));
            atomicAdd(&total_arc_duration_minutes[middle_index],
                      fmaxf(arc_end_minutes - arc_start_minutes, 0.0f));
            atomicAdd(&arc_count[middle_index], 1);
            atomicMax(&latest_arc_start_bits[middle_index],
                      __float_as_uint(arc_start_minutes + ARC_ATOMIC_ORDERING_OFFSET));
            return;
        }
        if (truth_pair_key < pair_key) lower_index = middle_index + 1;
        else upper_index = middle_index - 1;
    }
}

// Candidate, persistent, and confirmed records all begin with {idA, idB}; only the stride
// differs between queue types.
__global__ void mark_truth_hits(
    const int* __restrict__ records,
    int record_stride_ints,
    int record_count,
    const int* __restrict__ permutation,
    int object_count,
    int block_a_offset,
    int block_a_count,
    int block_b_offset,
    const int64_t* __restrict__ truth_pair_keys,
    int truth_pair_count,
    unsigned char* __restrict__ truth_hits) {
    const int record_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (record_index >= record_count) return;
    int object_a_index = map_block_local_to_global_index(
        records[(size_t)record_index * record_stride_ints + 0],
        block_a_offset, block_a_count, block_b_offset, permutation, object_count);
    int object_b_index = map_block_local_to_global_index(
        records[(size_t)record_index * record_stride_ints + 1],
        block_a_offset, block_a_count, block_b_offset, permutation, object_count);
    if (object_a_index > object_b_index) {
        const int swap_index = object_a_index;
        object_a_index = object_b_index;
        object_b_index = swap_index;
    }
    const int64_t pair_key = ((int64_t)object_a_index << 32) | (uint32_t)object_b_index;
    int lower_index = 0;
    int upper_index = truth_pair_count - 1;
    while (lower_index <= upper_index) {
        const int middle_index = (lower_index + upper_index) >> 1;
        const int64_t truth_pair_key = truth_pair_keys[middle_index];
        if (truth_pair_key == pair_key) {
            truth_hits[middle_index] = 1;
            return;
        }
        if (truth_pair_key < pair_key) lower_index = middle_index + 1;
        else upper_index = middle_index - 1;
    }
}

}  // namespace verify
