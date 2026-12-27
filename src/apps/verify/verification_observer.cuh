// ============================================================================
// Verification Observer
// ============================================================================

#pragma once

#include "../../screening/types/descriptor.h"
#include "../../screening/types/pipeline_state.h"
#include "../../screening/schedule/schedule.h"
#include "verification_kernels.cuh"
#include "verification_truth_io.h"
#include "verification_truth_window.h"

#include <algorithm>
#include <iterator>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cuda_runtime.h>

namespace verify {

using namespace screening;

constexpr int TRUTH_WINDOW_CAPACITY = 1 << 18;

struct VerificationObserverContext {
    bool check_k1_truth;
    bool skip_validation_bookkeeping;
    bool collect_false_positive_curve;
    bool collect_unique_pair_counts;
    const std::vector<int64_t>* host_truth_pair_keys;
    std::unordered_map<uint64_t, std::vector<int>> truth_block_windows;
    bool truth_block_windows_ready = false;
    std::vector<unsigned char>* host_k1_truth_hits;
    std::vector<unsigned char>* host_emitted_truth_hits;
    std::vector<unsigned char>* host_confirmed_truth_hits;
    std::vector<unsigned char>* host_persistent_truth_hits;
    std::vector<unsigned int>* host_minimum_distance_squared_bits;
    std::vector<unsigned int>* host_earliest_arc_start_bits;
    std::vector<unsigned int>* host_latest_arc_end_bits;
    std::vector<float>* host_total_arc_duration_minutes;
    std::vector<int>* host_truth_arc_count;
    std::vector<unsigned int>* host_latest_arc_start_bits;
    int64_t* device_truth_pair_keys = nullptr;
    unsigned char* device_k1_truth_hits = nullptr;
    unsigned char* device_emitted_truth_hits = nullptr;
    unsigned char* device_confirmed_truth_hits = nullptr;
    unsigned char* device_persistent_truth_hits = nullptr;
    unsigned int* device_minimum_distance_squared_bits = nullptr;
    unsigned int* device_earliest_arc_start_bits = nullptr;
    unsigned int* device_latest_arc_end_bits = nullptr;
    float* device_total_arc_duration_minutes = nullptr;
    int* device_truth_arc_count = nullptr;
    unsigned int* device_latest_arc_start_bits = nullptr;
    bool truth_window_failed = false;
    std::vector<std::pair<int64_t, float>>* pair_minimum_distance_records;
    long long total_distinct_confirmed_pairs = 0;
    long long total_distinct_persistent_pairs = 0;
    long long total_final_near_earth_pairs = 0;
};

static bool allocate_truth_window(VerificationObserverContext& verification) {
    if (verification.device_truth_pair_keys) return true;

    const size_t allocation_count = static_cast<size_t>(TRUTH_WINDOW_CAPACITY);
    const size_t bit_count = allocation_count * sizeof(unsigned int);
    if (cudaMalloc(&verification.device_truth_pair_keys, allocation_count * sizeof(int64_t)) != cudaSuccess
        || cudaMalloc(&verification.device_emitted_truth_hits, allocation_count) != cudaSuccess
        || cudaMalloc(&verification.device_confirmed_truth_hits, allocation_count) != cudaSuccess
        || cudaMalloc(&verification.device_persistent_truth_hits, allocation_count) != cudaSuccess
        || cudaMalloc(&verification.device_minimum_distance_squared_bits, bit_count) != cudaSuccess
        || cudaMalloc(&verification.device_earliest_arc_start_bits, bit_count) != cudaSuccess
        || cudaMalloc(&verification.device_latest_arc_end_bits, bit_count) != cudaSuccess
        || cudaMalloc(&verification.device_total_arc_duration_minutes, allocation_count * sizeof(float)) != cudaSuccess
        || cudaMalloc(&verification.device_truth_arc_count, allocation_count * sizeof(int)) != cudaSuccess
        || cudaMalloc(&verification.device_latest_arc_start_bits, bit_count) != cudaSuccess
        || (verification.check_k1_truth
            && cudaMalloc(&verification.device_k1_truth_hits, allocation_count) != cudaSuccess)) {
        verification.truth_window_failed = true;
        return false;
    }
    return true;
}

static void release_truth_window(VerificationObserverContext& verification) {
    cudaFree(verification.device_truth_pair_keys);
    cudaFree(verification.device_k1_truth_hits);
    cudaFree(verification.device_emitted_truth_hits);
    cudaFree(verification.device_confirmed_truth_hits);
    cudaFree(verification.device_persistent_truth_hits);
    cudaFree(verification.device_minimum_distance_squared_bits);
    cudaFree(verification.device_earliest_arc_start_bits);
    cudaFree(verification.device_latest_arc_end_bits);
    cudaFree(verification.device_total_arc_duration_minutes);
    cudaFree(verification.device_truth_arc_count);
    cudaFree(verification.device_latest_arc_start_bits);
    verification.device_truth_pair_keys = nullptr;
    verification.device_k1_truth_hits = nullptr;
    verification.device_emitted_truth_hits = nullptr;
    verification.device_confirmed_truth_hits = nullptr;
    verification.device_persistent_truth_hits = nullptr;
    verification.device_minimum_distance_squared_bits = nullptr;
    verification.device_earliest_arc_start_bits = nullptr;
    verification.device_latest_arc_end_bits = nullptr;
    verification.device_total_arc_duration_minutes = nullptr;
    verification.device_truth_arc_count = nullptr;
    verification.device_latest_arc_start_bits = nullptr;
}

static bool reset_truth_window(
    VerificationObserverContext& verification,
    const std::vector<int>& truth_indices,
    int first_truth_index,
    int window_truth_count) {
    if (!allocate_truth_window(verification)) return false;

    std::vector<int64_t> truth_keys(window_truth_count);
    for (int local_truth_index = 0; local_truth_index < window_truth_count; ++local_truth_index) {
        truth_keys[local_truth_index] = (*verification.host_truth_pair_keys)[
            truth_indices[first_truth_index + local_truth_index]];
    }
    if (cudaMemcpy(verification.device_truth_pair_keys, truth_keys.data(),
                   static_cast<size_t>(window_truth_count) * sizeof(int64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemset(verification.device_emitted_truth_hits, 0, window_truth_count) != cudaSuccess
        || cudaMemset(verification.device_confirmed_truth_hits, 0, window_truth_count) != cudaSuccess
        || cudaMemset(verification.device_persistent_truth_hits, 0, window_truth_count) != cudaSuccess
        || cudaMemset(verification.device_minimum_distance_squared_bits, 0x7F,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int)) != cudaSuccess
        || cudaMemset(verification.device_earliest_arc_start_bits, 0xFF,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int)) != cudaSuccess
        || cudaMemset(verification.device_latest_arc_end_bits, 0,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int)) != cudaSuccess
        || cudaMemset(verification.device_total_arc_duration_minutes, 0,
                      static_cast<size_t>(window_truth_count) * sizeof(float)) != cudaSuccess
        || cudaMemset(verification.device_truth_arc_count, 0,
                      static_cast<size_t>(window_truth_count) * sizeof(int)) != cudaSuccess
        || cudaMemset(verification.device_latest_arc_start_bits, 0,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int)) != cudaSuccess
        || (verification.check_k1_truth
            && cudaMemset(verification.device_k1_truth_hits, 0, window_truth_count) != cudaSuccess)) {
        verification.truth_window_failed = true;
        return false;
    }
    return true;
}

static bool merge_truth_window(
    VerificationObserverContext& verification,
    const std::vector<int>& truth_indices,
    int first_truth_index,
    int window_truth_count) {
    std::vector<unsigned char> emitted_truth_hits(window_truth_count);
    std::vector<unsigned char> confirmed_truth_hits(window_truth_count);
    std::vector<unsigned char> persistent_truth_hits(window_truth_count);
    std::vector<unsigned char> k1_truth_hits;
    std::vector<unsigned int> minimum_distance_squared_bits(window_truth_count);
    std::vector<unsigned int> earliest_arc_start_bits(window_truth_count);
    std::vector<unsigned int> latest_arc_end_bits(window_truth_count);
    std::vector<float> total_arc_duration_minutes(window_truth_count);
    std::vector<int> truth_arc_count(window_truth_count);
    std::vector<unsigned int> latest_arc_start_bits(window_truth_count);
    if (verification.check_k1_truth) k1_truth_hits.resize(window_truth_count);

    if (cudaMemcpy(emitted_truth_hits.data(), verification.device_emitted_truth_hits,
                   window_truth_count, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(confirmed_truth_hits.data(), verification.device_confirmed_truth_hits,
                      window_truth_count, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(persistent_truth_hits.data(), verification.device_persistent_truth_hits,
                      window_truth_count, cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(minimum_distance_squared_bits.data(),
                      verification.device_minimum_distance_squared_bits,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int),
                      cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(earliest_arc_start_bits.data(), verification.device_earliest_arc_start_bits,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int),
                      cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(latest_arc_end_bits.data(), verification.device_latest_arc_end_bits,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int),
                      cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(total_arc_duration_minutes.data(),
                      verification.device_total_arc_duration_minutes,
                      static_cast<size_t>(window_truth_count) * sizeof(float),
                      cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(truth_arc_count.data(), verification.device_truth_arc_count,
                      static_cast<size_t>(window_truth_count) * sizeof(int),
                      cudaMemcpyDeviceToHost) != cudaSuccess
        || cudaMemcpy(latest_arc_start_bits.data(), verification.device_latest_arc_start_bits,
                      static_cast<size_t>(window_truth_count) * sizeof(unsigned int),
                      cudaMemcpyDeviceToHost) != cudaSuccess
        || (verification.check_k1_truth
            && cudaMemcpy(k1_truth_hits.data(), verification.device_k1_truth_hits,
                          window_truth_count, cudaMemcpyDeviceToHost) != cudaSuccess)) {
        verification.truth_window_failed = true;
        return false;
    }

    for (int local_truth_index = 0; local_truth_index < window_truth_count; ++local_truth_index) {
        const int truth_index = truth_indices[first_truth_index + local_truth_index];
        if (verification.check_k1_truth) {
            (*verification.host_k1_truth_hits)[truth_index] |= k1_truth_hits[local_truth_index];
        }
        (*verification.host_emitted_truth_hits)[truth_index] |= emitted_truth_hits[local_truth_index];
        (*verification.host_confirmed_truth_hits)[truth_index] |= confirmed_truth_hits[local_truth_index];
        (*verification.host_persistent_truth_hits)[truth_index] |= persistent_truth_hits[local_truth_index];
        (*verification.host_minimum_distance_squared_bits)[truth_index] = std::min(
            (*verification.host_minimum_distance_squared_bits)[truth_index],
            minimum_distance_squared_bits[local_truth_index]);
        (*verification.host_earliest_arc_start_bits)[truth_index] = std::min(
            (*verification.host_earliest_arc_start_bits)[truth_index],
            earliest_arc_start_bits[local_truth_index]);
        (*verification.host_latest_arc_end_bits)[truth_index] = std::max(
            (*verification.host_latest_arc_end_bits)[truth_index],
            latest_arc_end_bits[local_truth_index]);
        (*verification.host_total_arc_duration_minutes)[truth_index] +=
            total_arc_duration_minutes[local_truth_index];
        (*verification.host_truth_arc_count)[truth_index] += truth_arc_count[local_truth_index];
        (*verification.host_latest_arc_start_bits)[truth_index] = std::max(
            (*verification.host_latest_arc_start_bits)[truth_index],
            latest_arc_start_bits[local_truth_index]);
    }
    return true;
}



static void observe_verification_batch(const BlockedBatchView& batch, void* user_data) {
    VerificationObserverContext& verification =
        *static_cast<VerificationObserverContext*>(user_data);

    if (!verification.truth_block_windows_ready) {
        const std::vector<int> radius_order_to_object(
            batch.host_radius_order_to_object,
            batch.host_radius_order_to_object + batch.object_count);
        verification.truth_block_windows = make_truth_block_windows(
            radius_order_to_object, batch.block_a_count, *verification.host_truth_pair_keys);
        verification.truth_block_windows_ready = true;
    }

    const auto truth_window = verification.truth_block_windows.find(
        make_truth_block_key(batch.block_a_index, batch.block_b_index));
    if (truth_window != verification.truth_block_windows.end()) {
        const std::vector<int>& truth_indices = truth_window->second;
        for (int first_truth_index = 0;
             first_truth_index < static_cast<int>(truth_indices.size());
             first_truth_index += TRUTH_WINDOW_CAPACITY) {
            const int window_truth_count = std::min(
                TRUTH_WINDOW_CAPACITY,
                static_cast<int>(truth_indices.size()) - first_truth_index);
            if (!reset_truth_window(
                    verification, truth_indices, first_truth_index, window_truth_count)) {
                return;
            }

    // K1 truth matching is optional because it performs one binary search per survivor, several
    // orders of magnitude more searches than matching only the emitted arcs.
    if (verification.check_k1_truth) {
        mark_truth_hits<<<(batch.survivor_count + 255) / 256, 256>>>(
            reinterpret_cast<const int*>(batch.device_survivor_pairs), 2, batch.survivor_count,
            batch.device_radius_order_to_object, batch.object_count,
            batch.block_a_offset, batch.block_a_count, batch.block_b_offset,
            verification.device_truth_pair_keys, window_truth_count,
            verification.device_k1_truth_hits);
    }

    // Both arc queues are consumed before the next block-pair overwrites them. Persistent arcs
    // also receive a separate hit mark because they represent whole-horizon handoff rather than
    // a K3-confirmed cycle.
    if (!verification.skip_validation_bookkeeping) {
        if (batch.candidate_arc_count > 0) {
            mark_truth_hits<<<(batch.candidate_arc_count + 255) / 256, 256>>>(
                reinterpret_cast<const int*>(batch.device_candidate_arcs), 4,
                batch.candidate_arc_count, batch.device_radius_order_to_object,
                batch.object_count, batch.block_a_offset, batch.block_a_count,
                batch.block_b_offset, verification.device_truth_pair_keys,
                window_truth_count, verification.device_emitted_truth_hits);
            mark_truth_arc_extent<<<(batch.candidate_arc_count + 255) / 256, 256>>>(
                reinterpret_cast<const int*>(batch.device_candidate_arcs), 4,
                batch.candidate_arc_count, batch.device_radius_order_to_object,
                batch.object_count, batch.block_a_offset, batch.block_a_count,
                batch.block_b_offset, verification.device_truth_pair_keys,
                window_truth_count,
                verification.device_earliest_arc_start_bits,
                verification.device_latest_arc_end_bits,
                verification.device_total_arc_duration_minutes,
                verification.device_truth_arc_count,
                verification.device_latest_arc_start_bits);
        }
        if (batch.persistent_arc_count > 0) {
            mark_truth_hits<<<(batch.persistent_arc_count + 255) / 256, 256>>>(
                reinterpret_cast<const int*>(batch.device_persistent_arcs), 4,
                batch.persistent_arc_count, batch.device_radius_order_to_object,
                batch.object_count, batch.block_a_offset, batch.block_a_count,
                batch.block_b_offset, verification.device_truth_pair_keys,
                window_truth_count, verification.device_emitted_truth_hits);
            mark_truth_hits<<<(batch.persistent_arc_count + 255) / 256, 256>>>(
                reinterpret_cast<const int*>(batch.device_persistent_arcs), 4,
                batch.persistent_arc_count, batch.device_radius_order_to_object,
                batch.object_count, batch.block_a_offset, batch.block_a_count,
                batch.block_b_offset, verification.device_truth_pair_keys,
                window_truth_count, verification.device_persistent_truth_hits);
            mark_truth_arc_extent<<<(batch.persistent_arc_count + 255) / 256, 256>>>(
                reinterpret_cast<const int*>(batch.device_persistent_arcs), 4,
                batch.persistent_arc_count, batch.device_radius_order_to_object,
                batch.object_count, batch.block_a_offset, batch.block_a_count,
                batch.block_b_offset, verification.device_truth_pair_keys,
                window_truth_count,
                verification.device_earliest_arc_start_bits,
                verification.device_latest_arc_end_bits,
                verification.device_total_arc_duration_minutes,
                verification.device_truth_arc_count,
                verification.device_latest_arc_start_bits);
        }
    }

    if (!verification.skip_validation_bookkeeping && batch.confirmed_approach_count > 0) {
        mark_truth_minimum_distance<<<(batch.confirmed_approach_count + 255) / 256, 256>>>(
            reinterpret_cast<const int*>(batch.device_confirmed_approaches), 4,
            batch.confirmed_approach_count, batch.device_radius_order_to_object,
            batch.object_count, batch.block_a_offset, batch.block_a_count,
            batch.block_b_offset, verification.device_truth_pair_keys,
            window_truth_count, verification.device_confirmed_truth_hits,
            verification.device_minimum_distance_squared_bits);

    }
            if (!merge_truth_window(
                    verification, truth_indices, first_truth_index, window_truth_count)) {
                return;
            }
        }
    }

    if (!verification.skip_validation_bookkeeping && batch.confirmed_approach_count > 0
        && verification.collect_false_positive_curve) {
        std::vector<ConfirmedApproach> host_confirmed_approaches(
            static_cast<size_t>(batch.confirmed_approach_count));
        cudaMemcpy(host_confirmed_approaches.data(), batch.device_confirmed_approaches,
                   host_confirmed_approaches.size() * sizeof(ConfirmedApproach),
                   cudaMemcpyDeviceToHost);
        for (const ConfirmedApproach& approach : host_confirmed_approaches) {
            verification.pair_minimum_distance_records->push_back(std::make_pair(
                make_sorted_pair_key(
                    map_batch_local_to_global_index(batch, approach.object_a_index),
                    map_batch_local_to_global_index(batch, approach.object_b_index)),
                approach.minimum_distance_squared_km2));
        }
    }

    // K3 emits one record per approach cycle. Pair-level counts therefore canonicalize, sort,
    // and deduplicate global object-index keys before adding this disjoint block-pair's totals.
    if (verification.collect_unique_pair_counts
        && (batch.confirmed_approach_count > 0 || batch.persistent_arc_count > 0)) {
        std::vector<int64_t> confirmed_pair_keys;
        std::vector<int64_t> persistent_pair_keys;
        std::vector<int64_t> final_pair_keys;

        if (batch.confirmed_approach_count > 0) {
            std::vector<ConfirmedApproach> host_confirmed_approaches(
                static_cast<size_t>(batch.confirmed_approach_count));
            cudaMemcpy(host_confirmed_approaches.data(), batch.device_confirmed_approaches,
                       host_confirmed_approaches.size() * sizeof(ConfirmedApproach),
                       cudaMemcpyDeviceToHost);
            confirmed_pair_keys.reserve(host_confirmed_approaches.size());
            for (const ConfirmedApproach& approach : host_confirmed_approaches) {
                confirmed_pair_keys.push_back(make_sorted_pair_key(
                    map_batch_local_to_global_index(batch, approach.object_a_index),
                    map_batch_local_to_global_index(batch, approach.object_b_index)));
            }
            std::sort(confirmed_pair_keys.begin(), confirmed_pair_keys.end());
            confirmed_pair_keys.erase(
                std::unique(confirmed_pair_keys.begin(), confirmed_pair_keys.end()),
                confirmed_pair_keys.end());
            verification.total_distinct_confirmed_pairs +=
                static_cast<long long>(confirmed_pair_keys.size());
        }

        if (batch.persistent_arc_count > 0) {
            std::vector<PersistentArc> host_persistent_arcs(
                static_cast<size_t>(batch.persistent_arc_count));
            cudaMemcpy(host_persistent_arcs.data(), batch.device_persistent_arcs,
                       host_persistent_arcs.size() * sizeof(PersistentArc),
                       cudaMemcpyDeviceToHost);
            persistent_pair_keys.reserve(host_persistent_arcs.size());
            for (const PersistentArc& arc : host_persistent_arcs) {
                persistent_pair_keys.push_back(make_sorted_pair_key(
                    map_batch_local_to_global_index(batch, arc.object_a_index),
                    map_batch_local_to_global_index(batch, arc.object_b_index)));
            }
            std::sort(persistent_pair_keys.begin(), persistent_pair_keys.end());
            persistent_pair_keys.erase(
                std::unique(persistent_pair_keys.begin(), persistent_pair_keys.end()),
                persistent_pair_keys.end());
            verification.total_distinct_persistent_pairs +=
                static_cast<long long>(persistent_pair_keys.size());
        }

        final_pair_keys.reserve(confirmed_pair_keys.size() + persistent_pair_keys.size());
        std::merge(confirmed_pair_keys.begin(), confirmed_pair_keys.end(),
                   persistent_pair_keys.begin(), persistent_pair_keys.end(),
                   std::back_inserter(final_pair_keys));
        final_pair_keys.erase(
            std::unique(final_pair_keys.begin(), final_pair_keys.end()),
            final_pair_keys.end());
        verification.total_final_near_earth_pairs +=
            static_cast<long long>(final_pair_keys.size());
    }
}
}  // namespace verify

