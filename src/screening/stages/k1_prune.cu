// ============================================================================
// K1 Candidate Pair Screening (Radial and Harmonic Filtering)
// ============================================================================

#include "../types/descriptor.h"
#include "stages.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdio.h>
#include <vector>
#include <cub/device/device_radix_sort.cuh>
#include "../math/pair_bounds.cuh"

namespace screening {

// ============================================================================
// K1 Object Descriptor Arrays
// ============================================================================
// Stores device pointers to SoA object data for Stage K1 radius/harmonic screening.
struct K1ObjectArrays {
    const double* argument_latitude_rate_rad_per_min;
    const double* nodal_precession_rate_rad_per_min;
    const double* initial_raan_radians;
    const float* minimum_radius_km;
    const float* maximum_radius_km;
    const float* harmonic_amplitude_sum_km;
    const float* prograde_amplitude_km;
    const float* retrograde_amplitude_km;
    const float* inclination_amplitude_km;
    const float* dominant_phase_radians;
    const float* sine_inclination;
    const float* residual_radius_km;
    const double* mean_anomaly_acceleration_rad_per_min2;
    const double* mean_anomaly_cubic_coefficient_rad_per_min3;
    const double* mean_anomaly_quartic_coefficient_rad_per_min4;
    const double* mean_anomaly_quintic_coefficient_rad_per_min5;
    const int* radius_order_to_object;
    const float* sorted_annulus_lower_bound_km;
};

// ============================================================================
// Kernel: Build Annulus Sort Keys
// ============================================================================
// Generates the annulus lower-bound keys (min_radius - delta - rho) and identity
// index array for the initial CUB radius sorting pass.
__global__ void build_annulus_sort_keys(
    const float* __restrict__ minimum_radius_km,
    const float* __restrict__ residual_radius_km,
    float screening_radius_km,
    int object_count,
    float* __restrict__ annulus_lower_bound_km,
    int* __restrict__ object_indices) {
    int object_index = blockIdx.x * 256 + threadIdx.x;
    if (object_index >= object_count) return;
    annulus_lower_bound_km[object_index] =
        minimum_radius_km[object_index] - residual_radius_km[object_index] - screening_radius_km;
    object_indices[object_index] = object_index;
}

// ============================================================================
// Kernel: Prepare K1 Object Bounds
// ============================================================================
// Computes geocentric radius bounds, harmonic amplitude sums, and dominant
// harmonic orbital projections for each object in parallel.
__global__ void prepare_k1_object_bounds(
    DeviceDescriptorArrays descriptors,
    float* output_minimum_radius_km,
    float* output_maximum_radius_km,
    float* output_harmonic_amplitude_sum_km,
    float* output_prograde_amplitude_km,
    float* output_retrograde_amplitude_km,
    float* output_inclination_amplitude_km,
    float* output_dominant_phase_radians) {
    int object_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (object_index >= descriptors.n) return;
    int retained_harmonic_count = descriptors.retained_harmonic_count[object_index];

    // Splits each retained Fourier coefficient into prograde and retrograde motion.
    // The first prograde harmonic supplies the radial envelope used by K1; all
    // remaining harmonics enlarge that envelope as a residual radius allowance.
    float harmonic_amplitude_sum_km = 0.0f;
    float dominant_harmonic_magnitude_km = 0.0f;
    float dominant_harmonic_phase_radians = 0.0f;
    double dominant_radius_amplitude_km = 0.0;
    double remaining_radius_amplitude_km = 0.0;
    double zero_harmonic_magnitude_km = 0.0;

    for (int harmonic_index = 0; harmonic_index <= retained_harmonic_count; ++harmonic_index) {
        float x_coefficient_real = descriptors.Xre[harmonic_index * descriptors.n + object_index];
        float x_coefficient_imaginary = descriptors.Xim[harmonic_index * descriptors.n + object_index];
        float y_coefficient_real = descriptors.Yre[harmonic_index * descriptors.n + object_index];
        float y_coefficient_imaginary = descriptors.Yim[harmonic_index * descriptors.n + object_index];
        float prograde_component_real;
        float prograde_component_imaginary;

        if (harmonic_index == 0) {
            prograde_component_real = 0.5f * x_coefficient_real;
            prograde_component_imaginary = 0.5f * x_coefficient_imaginary;
            zero_harmonic_magnitude_km = (double)hypotf(x_coefficient_real, x_coefficient_imaginary);
        } else {
            // Forward (prograde) circle: Z_k = 0.5*(X_k - i*Y_k)
            // Backward (retrograde) circle: C_k^- = 0.5*(X_k + i*Y_k)
            prograde_component_real = 0.5f * (x_coefficient_real - y_coefficient_imaginary);
            prograde_component_imaginary = 0.5f * (x_coefficient_imaginary + y_coefficient_real);
            float retrograde_component_real = 0.5f * (x_coefficient_real + y_coefficient_imaginary);
            float retrograde_component_imaginary = 0.5f * (x_coefficient_imaginary - y_coefficient_real);
            float retrograde_magnitude_km = hypotf(retrograde_component_real, retrograde_component_imaginary);
            float prograde_magnitude_km = hypotf(prograde_component_real, prograde_component_imaginary);

            if (harmonic_index == 1) {
                dominant_radius_amplitude_km = prograde_magnitude_km;
                remaining_radius_amplitude_km += retrograde_magnitude_km;
                dominant_harmonic_magnitude_km = prograde_magnitude_km;
                dominant_harmonic_phase_radians = atan2f(prograde_component_imaginary, prograde_component_real);
            } else {
                remaining_radius_amplitude_km += (double)prograde_magnitude_km + (double)retrograde_magnitude_km;
            }
        }
        harmonic_amplitude_sum_km += hypotf(prograde_component_real, prograde_component_imaginary);
    }
    // The position is a sum of circles: the dominant prograde k=1 circle, the k=1 retrograde
    // circle, every harmonic above k=1, and the k=0 offset. Writing the dominant circle as d and
    // the sum of the rest as e, the triangle inequality gives |d| - |e| <= |r| <= |d| + |e| at
    // every time, so the orbit stays within an annulus that depends on no phase and needs no
    // propagation. Two objects can approach only if their annuli overlap, which is K1's test.
    //
    // The k=0 offset joins the remaining side rather than the dominant one: it displaces the
    // circle's center, widening the annulus in both directions as the other non-dominant terms
    // do. The inner radius is clamped at zero, where a negative value would only mean the
    // annulus reaches the origin.
    remaining_radius_amplitude_km += zero_harmonic_magnitude_km;
    double minimum_radius_km = dominant_radius_amplitude_km - remaining_radius_amplitude_km;
    output_minimum_radius_km[object_index] = (minimum_radius_km > 0.0) ? (float)minimum_radius_km : 0.0f;
    output_maximum_radius_km[object_index] = (float)(dominant_radius_amplitude_km + remaining_radius_amplitude_km);
    output_harmonic_amplitude_sum_km[object_index] = harmonic_amplitude_sum_km;

    float prograde_inclination_factor = descriptors.prograde_inclination_factor[object_index];
    float retrograde_inclination_factor = descriptors.retrograde_inclination_factor[object_index];
    float sin_inclination = descriptors.sin_inclination[object_index];

    output_prograde_amplitude_km[object_index] = dominant_harmonic_magnitude_km * prograde_inclination_factor;
    output_retrograde_amplitude_km[object_index] = dominant_harmonic_magnitude_km * retrograde_inclination_factor;
    output_inclination_amplitude_km[object_index] = dominant_harmonic_magnitude_km * sin_inclination;
    output_dominant_phase_radians[object_index] = (float)(descriptors.initial_mean_anomaly[object_index] + descriptors.initial_arg_perigee[object_index] + (double)dominant_harmonic_phase_radians);
}

// ============================================================================
// Kernel: Screen K1 Pair Tiles
// ============================================================================
// Two-phase candidate pair screening on 32x32 object tiles.
//
// Phase 1 (Coarse Pruning): Evaluates the fast radial annulus overlap test on all
// 1,024 pairs in the tile. Surviving pairs are compacted via warp ballots into a
// dense shared-memory queue.
//
// Phase 2 (Harmonic Star Bound): Processes the compacted queue uniformly, evaluating
// the 3-mode harmonic phase alignment lower bound with drag-widened intervals.
// Surviving pairs are compacted into block memory and written to global queues
// via single block-level atomic reservations.
//
// Radius-Sorted Sweep: The B-tile loop operates over objects ordered ascendingly
// by annulus lower bound (min_radius - delta - rho). Once a tile's minimum lower
// bound exceeds Tile A's maximum upper bound, no subsequent pair in the catalogue
// can radially overlap, terminating the loop early without candidate loss.
//
// Every launch site passes a (32, 8) block: 32 columns is one full warp across a tile row and
// 8 rows run concurrently, so 256 threads cover the 32x32 tile in the four row groups Phase 1
// iterates. The kernel indexes threadIdx by that shape and does not derive it, so a different
// block shape silently screens the wrong subset of the tile.
__global__ void screen_k1_pair_tiles(
    K1ObjectArrays object_arrays,
    int object_count,
    double horizon_minutes,
    double screening_radius_km,
    ObjectPair* surviving_pairs,
    int* surviving_pair_count,
    int max_surviving_pairs,
    int first_a_sorted_slot,
    int a_slot_count,
    int first_b_sorted_slot,
    int b_slot_count) {
    int a_tile_index = blockIdx.x;
    const int a_tile_first_slot = first_a_sorted_slot + a_tile_index * K1_TILE_SIZE;
    if (a_tile_index * K1_TILE_SIZE >= a_slot_count || a_tile_first_slot >= object_count) return;

    __shared__ K1SharedObjectTile tile_a;
    __shared__ K1SharedObjectTile tile_b;
    __shared__ unsigned short packed_annulus_pair_indices[K1_TILE_SIZE * K1_TILE_SIZE];
    __shared__ int annulus_pair_count;
    __shared__ ObjectPair block_surviving_pairs[1024];
    __shared__ int block_surviving_pair_count;

    int linear_thread_index = threadIdx.y * blockDim.x + threadIdx.x;
    int warp_lane = linear_thread_index % 32;
    int warp_index = linear_thread_index / 32;

    if (warp_index == 0) {
        int tile_object_index = warp_lane;
        int a_sorted_slot = a_tile_first_slot + tile_object_index;
        bool a_object_is_valid = (a_sorted_slot < object_count) && (a_sorted_slot < first_a_sorted_slot + a_slot_count);
        int a_object_index = a_object_is_valid ? object_arrays.radius_order_to_object[a_sorted_slot] : 0;
        // Emits block-local object identifiers mapping into the compact L2 sub-table.
        tile_a.emitted_object_id[tile_object_index] = a_object_is_valid ? (a_sorted_slot - first_a_sorted_slot) : 0;

        tile_a.argument_latitude_rate_rad_per_min[tile_object_index] = a_object_is_valid ? object_arrays.argument_latitude_rate_rad_per_min[a_object_index] : 0.0;
        tile_a.nodal_precession_rate_rad_per_min[tile_object_index] = a_object_is_valid ? object_arrays.nodal_precession_rate_rad_per_min[a_object_index] : 0.0f;
        tile_a.initial_raan_radians[tile_object_index] = a_object_is_valid ? object_arrays.initial_raan_radians[a_object_index] : 0.0f;
        // A slot past the end of the tile takes an inverted annulus, minimum above maximum, so
        // the overlap test below fails against every object. Padding lanes therefore contribute
        // nothing without needing a branch of their own.
        float minimum_radius_km = a_object_is_valid ? object_arrays.minimum_radius_km[a_object_index] : 1e9f;
        float maximum_radius_km = a_object_is_valid ? object_arrays.maximum_radius_km[a_object_index] : -1e9f;
        float residual_radius_km = a_object_is_valid ? object_arrays.residual_radius_km[a_object_index] : 0.0f;
        tile_a.minimum_radius_km[tile_object_index] = minimum_radius_km;
        tile_a.maximum_radius_km[tile_object_index] = maximum_radius_km;
        tile_a.residual_radius_km[tile_object_index] = residual_radius_km;
        tile_a.annulus_lower_bound_km[tile_object_index] = minimum_radius_km - residual_radius_km - (float)screening_radius_km;
        tile_a.annulus_upper_bound_km[tile_object_index] = maximum_radius_km + residual_radius_km;
        tile_a.harmonic_amplitude_sum_km[tile_object_index] = a_object_is_valid ? object_arrays.harmonic_amplitude_sum_km[a_object_index] : 0.0f;
        tile_a.prograde_amplitude_km[tile_object_index] = a_object_is_valid ? object_arrays.prograde_amplitude_km[a_object_index] : 0.0f;
        tile_a.retrograde_amplitude_km[tile_object_index] = a_object_is_valid ? object_arrays.retrograde_amplitude_km[a_object_index] : 0.0f;
        tile_a.inclination_amplitude_km[tile_object_index] = a_object_is_valid ? object_arrays.inclination_amplitude_km[a_object_index] : 0.0f;
        tile_a.dominant_phase_radians[tile_object_index] = a_object_is_valid ? object_arrays.dominant_phase_radians[a_object_index] : 0.0f;
        tile_a.sine_inclination[tile_object_index] = a_object_is_valid ? object_arrays.sine_inclination[a_object_index] : 0.0f;
        tile_a.mean_anomaly_acceleration_rad_per_min2[tile_object_index] = a_object_is_valid ? (float)object_arrays.mean_anomaly_acceleration_rad_per_min2[a_object_index] : 0.0f;
        tile_a.mean_anomaly_cubic_coefficient_rad_per_min3[tile_object_index] = a_object_is_valid ? (float)object_arrays.mean_anomaly_cubic_coefficient_rad_per_min3[a_object_index] : 0.0f;
        tile_a.mean_anomaly_quartic_coefficient_rad_per_min4[tile_object_index] = a_object_is_valid ? (float)object_arrays.mean_anomaly_quartic_coefficient_rad_per_min4[a_object_index] : 0.0f;
        tile_a.mean_anomaly_quintic_coefficient_rad_per_min5[tile_object_index] = a_object_is_valid ? (float)object_arrays.mean_anomaly_quintic_coefficient_rad_per_min5[a_object_index] : 0.0f;
    }
    __syncthreads();

    // Determines the maximum upper annulus bound in Tile A to govern the sweep exit condition.
    __shared__ float maximum_annulus_upper_bound_a_km;
    if (linear_thread_index == 0) {
        float maximum_annulus_upper_bound_km = -1e30f;
        for (int tile_object_index = 0; tile_object_index < K1_TILE_SIZE; ++tile_object_index) {
            maximum_annulus_upper_bound_km = fmaxf(maximum_annulus_upper_bound_km, tile_a.annulus_upper_bound_km[tile_object_index]);
        }
        maximum_annulus_upper_bound_a_km = maximum_annulus_upper_bound_km;
    }
    __syncthreads();

    int b_tile_count = (b_slot_count + K1_TILE_SIZE - 1) / K1_TILE_SIZE;

    for (int b_tile_index = 0; b_tile_index < b_tile_count; b_tile_index++) {
        const int b_tile_first_slot = first_b_sorted_slot + b_tile_index * K1_TILE_SIZE;
        // Whole tile is strictly below diagonal
        if (b_tile_first_slot + K1_TILE_SIZE <= a_tile_first_slot) continue;
        if (b_tile_first_slot >= object_count) break;
        // Interval-stabbing early exit: no subsequent sorted slot can overlap with Tile A.
        if (object_arrays.sorted_annulus_lower_bound_km[b_tile_first_slot] > maximum_annulus_upper_bound_a_km) break;

        int b_sorted_slot = b_tile_first_slot + warp_lane;
        bool b_object_is_valid = (b_sorted_slot < object_count) && (b_sorted_slot < first_b_sorted_slot + b_slot_count);
        int b_object_index = b_object_is_valid ? object_arrays.radius_order_to_object[b_sorted_slot] : 0;

        // Warps 0 and 1 each load half of tile B's radial fields, so the two loads issue together
        // rather than one warp walking the whole set.
        if (warp_index == 0) {
            float minimum_radius_km = b_object_is_valid ? object_arrays.minimum_radius_km[b_object_index] : 1e9f;
            float residual_radius_km = b_object_is_valid ? object_arrays.residual_radius_km[b_object_index] : 0.0f;
            tile_b.minimum_radius_km[warp_lane] = minimum_radius_km;
            tile_b.annulus_lower_bound_km[warp_lane] = minimum_radius_km - residual_radius_km - (float)screening_radius_km;
            // Emitted ids index the block-local sub-table, which holds the A block first and the
            // B block after it, so B ids carry the a_slot_count offset. k2_gather_block builds the
            // sub-table in that same order.
            tile_b.emitted_object_id[warp_lane] = b_object_is_valid ? (b_sorted_slot - first_b_sorted_slot + a_slot_count) : 0;
        } else if (warp_index == 1) {
            float maximum_radius_km = b_object_is_valid ? object_arrays.maximum_radius_km[b_object_index] : -1e9f;
            float residual_radius_km = b_object_is_valid ? object_arrays.residual_radius_km[b_object_index] : 0.0f;
            tile_b.maximum_radius_km[warp_lane] = maximum_radius_km;
            tile_b.annulus_upper_bound_km[warp_lane] = maximum_radius_km + residual_radius_km;
        }

        if (linear_thread_index == 0) {
            annulus_pair_count = 0;
            block_surviving_pair_count = 0;
        }
        __syncthreads();

        int tile_index_a = warp_lane;
        int first_tile_index_b = warp_index;

        // Phase 1: Tests radial annulus overlap across all 1,024 pairs in the 32x32 tile.
        // Processed in four 8-row groups so all 256 threads stay busy.
        for (int tile_row_group = 0; tile_row_group < 4; tile_row_group++) {
            int tile_index_b = first_tile_index_b + tile_row_group * 8;
            bool annuli_overlap =
                (tile_a.annulus_lower_bound_km[tile_index_a] <= tile_b.annulus_upper_bound_km[tile_index_b])
                && (tile_b.annulus_lower_bound_km[tile_index_b] <= tile_a.annulus_upper_bound_km[tile_index_a]);
            // Emits each unordered pair exactly once: on the diagonal tile pair keep only the
            // strict upper triangle, and off the diagonal keep only the ordering in which A
            // comes first. Precondition: a_tile_first_slot <= b_tile_first_slot.
            // The second test drops pairs rather than reordering them, so invoking with the two
            // slots reversed screens nothing at all instead of failing visibly.
            if (a_tile_first_slot == b_tile_first_slot && tile_index_a >= tile_index_b) annuli_overlap = false;
            if (a_tile_first_slot >  b_tile_first_slot) annuli_overlap = false;

            unsigned annulus_overlap_mask = __ballot_sync(0xFFFFFFFF, annuli_overlap);
            int warp_pair_base = 0;
            if (annulus_overlap_mask) {
                int leader_lane = __ffs(annulus_overlap_mask) - 1;
                if (warp_lane == leader_lane) warp_pair_base = atomicAdd(&annulus_pair_count, __popc(annulus_overlap_mask));
                warp_pair_base = __shfl_sync(0xFFFFFFFF, warp_pair_base, leader_lane);
            }

            if (annuli_overlap) {
                int queued_pair_index = warp_pair_base + __popc(annulus_overlap_mask & ((1u << warp_lane) - 1));
                // Both tile indices are below 32, so the pair packs into one unsigned short and
                // the whole 1024-entry queue costs 2 KB of shared memory.
                packed_annulus_pair_indices[queued_pair_index] = (tile_index_b << 8) | tile_index_a;
            }
        }
        __syncthreads();
        if (annulus_pair_count == 0) continue;

        // Loads remaining orbital rate and harmonic amplitude descriptors for Tile B.
        if (warp_index == 0) {
            tile_b.argument_latitude_rate_rad_per_min[warp_lane] = b_object_is_valid ? object_arrays.argument_latitude_rate_rad_per_min[b_object_index] : 0.0;
            tile_b.nodal_precession_rate_rad_per_min[warp_lane] = b_object_is_valid ? object_arrays.nodal_precession_rate_rad_per_min[b_object_index] : 0.0f;
            tile_b.initial_raan_radians[warp_lane] = b_object_is_valid ? object_arrays.initial_raan_radians[b_object_index] : 0.0f;
            tile_b.harmonic_amplitude_sum_km[warp_lane] = b_object_is_valid ? object_arrays.harmonic_amplitude_sum_km[b_object_index] : 0.0f;
            tile_b.prograde_amplitude_km[warp_lane] = b_object_is_valid ? object_arrays.prograde_amplitude_km[b_object_index] : 0.0f;
            tile_b.retrograde_amplitude_km[warp_lane] = b_object_is_valid ? object_arrays.retrograde_amplitude_km[b_object_index] : 0.0f;
            tile_b.inclination_amplitude_km[warp_lane] = b_object_is_valid ? object_arrays.inclination_amplitude_km[b_object_index] : 0.0f;
            tile_b.dominant_phase_radians[warp_lane] = b_object_is_valid ? object_arrays.dominant_phase_radians[b_object_index] : 0.0f;
            tile_b.sine_inclination[warp_lane] = b_object_is_valid ? object_arrays.sine_inclination[b_object_index] : 0.0f;
            tile_b.mean_anomaly_acceleration_rad_per_min2[warp_lane] = b_object_is_valid ? (float)object_arrays.mean_anomaly_acceleration_rad_per_min2[b_object_index] : 0.0f;
            tile_b.mean_anomaly_cubic_coefficient_rad_per_min3[warp_lane] = b_object_is_valid ? (float)object_arrays.mean_anomaly_cubic_coefficient_rad_per_min3[b_object_index] : 0.0f;
            tile_b.mean_anomaly_quartic_coefficient_rad_per_min4[warp_lane] = b_object_is_valid ? (float)object_arrays.mean_anomaly_quartic_coefficient_rad_per_min4[b_object_index] : 0.0f;
            tile_b.mean_anomaly_quintic_coefficient_rad_per_min5[warp_lane] = b_object_is_valid ? (float)object_arrays.mean_anomaly_quintic_coefficient_rad_per_min5[b_object_index] : 0.0f;
            tile_b.residual_radius_km[warp_lane] = b_object_is_valid ? object_arrays.residual_radius_km[b_object_index] : 0.0f;
        }
        __syncthreads();

        // Phase 2: Evaluate the harmonic star bound on compacted annulus survivors.
        // Processes the dense queue in 256-pair batches to fit shared memory and register constraints.
        for (int queue_batch_start = 0; queue_batch_start < annulus_pair_count; queue_batch_start += 256) {
            int queued_pair_index = queue_batch_start + linear_thread_index;
            bool pair_is_active = (queued_pair_index < annulus_pair_count);

            bool pair_survives = false;
            int emitted_object_a = -1, emitted_object_b = -1;

            if (pair_is_active) {
                unsigned short packed_tile_indices = packed_annulus_pair_indices[queued_pair_index];
                int tile_index_a = packed_tile_indices & 0xFF;
                int tile_index_b = packed_tile_indices >> 8;
                emitted_object_a = tile_a.emitted_object_id[tile_index_a];
                emitted_object_b = tile_b.emitted_object_id[tile_index_b];

                // The horizon powers are pre-multiplied by 1/(2*pi), so the bound works in turns
                // rather than radians and its cosine-peak containment test reduces to comparing
                // integer turn counts.
                pair_survives = pair_survives_k1_bound(
                    tile_a,
                    tile_b,
                    tile_index_a,
                    tile_index_b,
                    (float)(horizon_minutes * INV_TWO_PI),
                    (float)screening_radius_km,
                    (float)(horizon_minutes * horizon_minutes * INV_TWO_PI),
                    (float)(horizon_minutes * horizon_minutes * horizon_minutes * INV_TWO_PI),
                    (float)(horizon_minutes * horizon_minutes * horizon_minutes * horizon_minutes * INV_TWO_PI),
                    (float)(horizon_minutes * horizon_minutes * horizon_minutes * horizon_minutes * horizon_minutes * INV_TWO_PI));
            }

            unsigned survivor_mask = __ballot_sync(0xFFFFFFFF, pair_survives);
            int warp_survivor_base = 0;
            if (survivor_mask) {
                int leader_lane = __ffs(survivor_mask) - 1;
                if (warp_lane == leader_lane) warp_survivor_base = atomicAdd(&block_surviving_pair_count, __popc(survivor_mask));
                warp_survivor_base = __shfl_sync(0xFFFFFFFF, warp_survivor_base, leader_lane);

                if (pair_survives) {
                    int block_surviving_pair_index = warp_survivor_base + __popc(survivor_mask & ((1u << warp_lane) - 1));
                    block_surviving_pairs[block_surviving_pair_index].object_a_index = emitted_object_a;
                    block_surviving_pairs[block_surviving_pair_index].object_b_index = emitted_object_b;
                }
            }
        }
        __syncthreads();

        // Writes block-compacted survivors to the global output buffer with a single atomic.
        __shared__ int global_survivor_base;
        if (linear_thread_index == 0 && block_surviving_pair_count > 0) {
            global_survivor_base = atomicAdd(surviving_pair_count, block_surviving_pair_count);
        }
        __syncthreads();

        if (block_surviving_pair_count > 0) {
            for (int block_surviving_pair_index = linear_thread_index; block_surviving_pair_index < block_surviving_pair_count; block_surviving_pair_index += blockDim.x) {
                int global_survivor_index = global_survivor_base + block_surviving_pair_index;
                // The global count already advanced by the full block total, so records past the
                // capacity are dropped while the count keeps rising. The host compares the two
                // afterwards to detect the overflow.
                if (global_survivor_index < max_surviving_pairs) {
                    surviving_pairs[global_survivor_index] = block_surviving_pairs[block_surviving_pair_index];
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Radix Sorting Helpers for Interval-Stabbing Sweep
// ============================================================================
// Objects are sorted ascending by lower annulus bound (min_radius - delta - rho)
// so K1 tile pairs can terminate early once lower bounds exceed upper bounds.

size_t k1_radix_sort_scratch_bytes(int object_count) {
    size_t scratch_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        (void*)nullptr, scratch_bytes, (const float*)nullptr, (float*)nullptr,
        (const int*)nullptr, (int*)nullptr, object_count);
    return scratch_bytes;
}

static void build_k1_radius_order(
    const K1ObjectArrays& object_arrays,
    int object_count,
    double screening_radius_km,
    float* device_unsorted_annulus_lower_bound_km,
    int* device_unsorted_object_indices,
    float* device_sorted_annulus_lower_bound_km,
    int* device_radius_order_to_object,
    void* device_radix_sort_scratch,
    size_t radix_sort_scratch_bytes) {
    build_annulus_sort_keys<<<(object_count + 255) / 256, 256>>>(
        object_arrays.minimum_radius_km,
        object_arrays.residual_radius_km,
        (float)screening_radius_km,
        object_count,
        device_unsorted_annulus_lower_bound_km,
        device_unsorted_object_indices);

    size_t available_scratch_bytes = radix_sort_scratch_bytes;
    cub::DeviceRadixSort::SortPairs(
        device_radix_sort_scratch,
        available_scratch_bytes,
        device_unsorted_annulus_lower_bound_km,
        device_sorted_annulus_lower_bound_km,
        device_unsorted_object_indices,
        device_radius_order_to_object,
        object_count);
}

// ============================================================================
// Host Interfaces
// ============================================================================
// Four entry points share the same bounds, sort and screen sequence and differ only in who owns
// the scratch and how much of pair space one call covers:
//
// 1. k1_screen        takes caller-owned scratch and sweeps all of pair space in one launch.
//                     This is the one the timed pipeline uses, so cudaMalloc stays out of the
//                     measurement.
// 2. k1_prep_order    runs only the bounds and the radial sort, leaving the order in scratch.
// 3. k1_block_extents reads each block's radial extents back so the host can skip block pairs
//                     that cannot overlap.
// 4. k1_screen_block  screens one block-pair against that prepared order.
//
// Entries 2 to 4 are the blocked path: it trades extra launches for a peak memory cost set by
// one block-pair rather than the whole catalogue, which is what makes 100k objects fit. The
// three share one scratch buffer and must be called in that order. k1_prep_order is what fills
// the bounds and the radial order; neither of the other two recomputes them, so calling either
// against scratch that k1_prep_order has not written screens against uninitialized bounds.

// ============================================================================
// Host Interface: K1 Scratch Floats and K1 Screen
// ============================================================================
// Returns the required scratch buffer size in floats for pre-allocated screening.
extern "C" size_t k1_scratch_floats(int object_count) {
    if (object_count <= 0) object_count = 1;
    return (size_t)9 * object_count + (size_t)2 * object_count + (k1_radix_sort_scratch_bytes(object_count) + 3) / 4 + 64;
}

// Executes candidate screening using pre-allocated device scratch memory.
// Reusing scratch memory across invocations prevents repeated cudaMalloc overhead.
extern "C" int k1_screen(
    const screening::DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    double screening_radius_km,
    float* device_scratch,
    screening::ObjectPair* device_surviving_pairs,
    int* device_surviving_pair_count,
    int max_surviving_pairs) {
    int object_count = descriptors.n;
    
    // Scratch layout: 9 float vectors (radius bounds, amplitudes, phases, sorted bounds),
    // then 2 int vectors reinterpreted from the same buffer, then CUB's radix sort state
    // in the remainder.
    float* device_minimum_radius_km = device_scratch;
    float* device_maximum_radius_km = device_scratch + object_count;
    float* device_harmonic_amplitude_sum_km = device_scratch + 2 * object_count;
    float* device_prograde_amplitude_km = device_scratch + 3 * object_count;
    float* device_retrograde_amplitude_km = device_scratch + 4 * object_count;
    float* device_inclination_amplitude_km = device_scratch + 5 * object_count;
    float* device_dominant_phase_radians = device_scratch + 6 * object_count;
    float* device_unsorted_annulus_lower_bound_km = device_scratch + 7 * object_count;
    float* device_sorted_annulus_lower_bound_km = device_scratch + 8 * object_count;
    int* device_unsorted_object_indices = (int*)(device_scratch + 9 * object_count);
    int* device_radius_order_to_object = (int*)(device_scratch + 10 * object_count);
    void* device_radix_sort_scratch = (void*)(device_scratch + 11 * object_count);

    cudaMemset(device_surviving_pair_count, 0, sizeof(int));
    prepare_k1_object_bounds<<<(object_count + 255) / 256, 256>>>(
        descriptors,
        device_minimum_radius_km,
        device_maximum_radius_km,
        device_harmonic_amplitude_sum_km,
        device_prograde_amplitude_km,
        device_retrograde_amplitude_km,
        device_inclination_amplitude_km,
        device_dominant_phase_radians);

    K1ObjectArrays object_arrays{
        descriptors.arg_latitude_rate,
        descriptors.nodal_precession_rate,
        descriptors.initial_raan,
        device_minimum_radius_km,
        device_maximum_radius_km,
        device_harmonic_amplitude_sum_km,
        device_prograde_amplitude_km,
        device_retrograde_amplitude_km,
        device_inclination_amplitude_km,
        device_dominant_phase_radians,
        descriptors.sin_inclination,
        descriptors.k1_k2_residual_radius_km,
        descriptors.mean_anomaly_acceleration_rad_per_min2,
        descriptors.mean_anomaly_cubic_coefficient_rad_per_min3,
        descriptors.mean_anomaly_quartic_coefficient_rad_per_min4,
        descriptors.mean_anomaly_quintic_coefficient_rad_per_min5,
        // radius_order_to_object and sorted_annulus_lower_bound_km are filled in after
        // build_k1_radius_order runs, since the sort produces them.
        nullptr,
        nullptr
    };

    build_k1_radius_order(
        object_arrays,
        object_count,
        screening_radius_km,
        device_unsorted_annulus_lower_bound_km,
        device_unsorted_object_indices,
        device_sorted_annulus_lower_bound_km,
        device_radius_order_to_object,
        device_radix_sort_scratch,
        k1_radix_sort_scratch_bytes(object_count));

    object_arrays.radius_order_to_object = device_radius_order_to_object;
    object_arrays.sorted_annulus_lower_bound_km = device_sorted_annulus_lower_bound_km;

    dim3 screening_block_dimensions(32, 8);
    dim3 screening_grid_dimensions((object_count + K1_TILE_SIZE - 1) / K1_TILE_SIZE, 1);
    screen_k1_pair_tiles<<<screening_grid_dimensions, screening_block_dimensions>>>(
        object_arrays,
        object_count,
        horizon_minutes,
        screening_radius_km,
        device_surviving_pairs,
        device_surviving_pair_count,
        max_surviving_pairs,
        0,
        object_count,
        0,
        object_count);
    cudaDeviceSynchronize();

    int host_surviving_pair_count = 0;
    cudaMemcpy(&host_surviving_pair_count, device_surviving_pair_count, sizeof(int), cudaMemcpyDeviceToHost);
    return host_surviving_pair_count;
}

// ============================================================================
// Host Interface: K1 Screen Block
// ============================================================================
// Screens a single block-pair of the radially sorted order. Running the sub-blocks one
// at a time bounds peak device memory, since only one block-pair is resident at once.
extern "C" int k1_screen_block(
    const screening::DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    double screening_radius_km,
    float* device_scratch,
    screening::ObjectPair* device_surviving_pairs,
    int* device_surviving_pair_count,
    int max_surviving_pairs,
    int first_a_sorted_slot,
    int a_slot_count,
    int first_b_sorted_slot,
    int b_slot_count) {
    int object_count = descriptors.n;
    float* device_minimum_radius_km = device_scratch;
    float* device_maximum_radius_km = device_scratch + object_count;
    float* device_harmonic_amplitude_sum_km = device_scratch + 2 * object_count;
    float* device_prograde_amplitude_km = device_scratch + 3 * object_count;
    float* device_retrograde_amplitude_km = device_scratch + 4 * object_count;
    float* device_inclination_amplitude_km = device_scratch + 5 * object_count;
    float* device_dominant_phase_radians = device_scratch + 6 * object_count;
    float* device_sorted_annulus_lower_bound_km = device_scratch + 8 * object_count;
    int* device_radius_order_to_object = (int*)(device_scratch + 10 * object_count);

    cudaMemset(device_surviving_pair_count, 0, sizeof(int));
    K1ObjectArrays object_arrays{
        descriptors.arg_latitude_rate,
        descriptors.nodal_precession_rate,
        descriptors.initial_raan,
        device_minimum_radius_km,
        device_maximum_radius_km,
        device_harmonic_amplitude_sum_km,
        device_prograde_amplitude_km,
        device_retrograde_amplitude_km,
        device_inclination_amplitude_km,
        device_dominant_phase_radians,
        descriptors.sin_inclination,
        descriptors.k1_k2_residual_radius_km,
        descriptors.mean_anomaly_acceleration_rad_per_min2,
        descriptors.mean_anomaly_cubic_coefficient_rad_per_min3,
        descriptors.mean_anomaly_quartic_coefficient_rad_per_min4,
        descriptors.mean_anomaly_quintic_coefficient_rad_per_min5,
        device_radius_order_to_object,
        device_sorted_annulus_lower_bound_km
    };

    dim3 screening_block_dimensions(32, 8);
    dim3 screening_grid_dimensions((a_slot_count + K1_TILE_SIZE - 1) / K1_TILE_SIZE, 1);
    screen_k1_pair_tiles<<<screening_grid_dimensions, screening_block_dimensions>>>(
        object_arrays,
        object_count,
        horizon_minutes,
        screening_radius_km,
        device_surviving_pairs,
        device_surviving_pair_count,
        max_surviving_pairs,
        first_a_sorted_slot,
        a_slot_count,
        first_b_sorted_slot,
        b_slot_count);
    cudaDeviceSynchronize();

    int host_surviving_pair_count = 0;
    cudaMemcpy(&host_surviving_pair_count, device_surviving_pair_count, sizeof(int), cudaMemcpyDeviceToHost);
    return host_surviving_pair_count;
}

// ============================================================================
// Host Interface: K1 Prep Order
// ============================================================================
// Initializes preparation arrays and the radial sorting structure prior to block processing.
extern "C" void k1_prep_order(
    const screening::DeviceDescriptorArrays& descriptors,
    double screening_radius_km,
    float* device_scratch) {
    int object_count = descriptors.n;
    float* device_minimum_radius_km = device_scratch;
    float* device_maximum_radius_km = device_scratch + object_count;
    float* device_harmonic_amplitude_sum_km = device_scratch + 2 * object_count;
    float* device_prograde_amplitude_km = device_scratch + 3 * object_count;
    float* device_retrograde_amplitude_km = device_scratch + 4 * object_count;
    float* device_inclination_amplitude_km = device_scratch + 5 * object_count;
    float* device_dominant_phase_radians = device_scratch + 6 * object_count;
    float* device_unsorted_annulus_lower_bound_km = device_scratch + 7 * object_count;
    float* device_sorted_annulus_lower_bound_km = device_scratch + 8 * object_count;
    int* device_unsorted_object_indices = (int*)(device_scratch + 9 * object_count);
    int* device_radius_order_to_object = (int*)(device_scratch + 10 * object_count);
    void* device_radix_sort_scratch = (void*)(device_scratch + 11 * object_count);

    prepare_k1_object_bounds<<<(object_count + 255) / 256, 256>>>(
        descriptors,
        device_minimum_radius_km,
        device_maximum_radius_km,
        device_harmonic_amplitude_sum_km,
        device_prograde_amplitude_km,
        device_retrograde_amplitude_km,
        device_inclination_amplitude_km,
        device_dominant_phase_radians);

    K1ObjectArrays object_arrays{
        descriptors.arg_latitude_rate,
        descriptors.nodal_precession_rate,
        descriptors.initial_raan,
        device_minimum_radius_km,
        device_maximum_radius_km,
        device_harmonic_amplitude_sum_km,
        device_prograde_amplitude_km,
        device_retrograde_amplitude_km,
        device_inclination_amplitude_km,
        device_dominant_phase_radians,
        descriptors.sin_inclination,
        descriptors.k1_k2_residual_radius_km,
        descriptors.mean_anomaly_acceleration_rad_per_min2,
        descriptors.mean_anomaly_cubic_coefficient_rad_per_min3,
        descriptors.mean_anomaly_quartic_coefficient_rad_per_min4,
        descriptors.mean_anomaly_quintic_coefficient_rad_per_min5,
        // radius_order_to_object and sorted_annulus_lower_bound_km are filled in after
        // build_k1_radius_order runs, since the sort produces them.
        nullptr,
        nullptr
    };

    build_k1_radius_order(
        object_arrays,
        object_count,
        screening_radius_km,
        device_unsorted_annulus_lower_bound_km,
        device_unsorted_object_indices,
        device_sorted_annulus_lower_bound_km,
        device_radius_order_to_object,
        device_radix_sort_scratch,
        k1_radix_sort_scratch_bytes(object_count));
}

// ============================================================================
// Host Interface: K1 Block Extents
// ============================================================================
// Copies each block's radial extents to the host, so the caller can skip block pairs
// whose extents do not overlap.
extern "C" void k1_block_extents(
    const screening::DeviceDescriptorArrays& descriptors,
    float* device_scratch,
    int block_size,
    float* host_block_lower_bound_km,
    float* host_block_upper_bound_km) {
    int object_count = descriptors.n;
    int block_count = (object_count + block_size - 1) / block_size;

    std::vector<float> host_sorted_annulus_lower_bound_km(object_count);
    std::vector<float> host_maximum_radius_km(object_count);
    std::vector<float> host_residual_radius_km(object_count);
    std::vector<int> host_radius_order_to_object(object_count);

    cudaMemcpy(host_sorted_annulus_lower_bound_km.data(), device_scratch + 8 * object_count, (size_t)object_count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_maximum_radius_km.data(), device_scratch + object_count, (size_t)object_count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_radius_order_to_object.data(), device_scratch + 10 * object_count, (size_t)object_count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(host_residual_radius_km.data(), descriptors.k1_k2_residual_radius_km, (size_t)object_count * sizeof(float), cudaMemcpyDeviceToHost);

    for (int block_index = 0; block_index < block_count; ++block_index) {
        int first_slot = block_index * block_size;
        int past_last_slot = (first_slot + block_size < object_count) ? (first_slot + block_size) : object_count;
        float block_lower_bound_km = 1e30f;
        float block_upper_bound_km = -1e30f;

        // Reduces the sorted annulus radii to the block's radial extents: the lower bound is the
        // innermost radius any object in the block reaches, the upper bound the outermost apogee
        // plus its residual allowance.
        //
        // Two index spaces meet in this loop. The sorted lower bounds are already in radial order,
        // so they are read at sorted_slot directly. The maximum radii and residuals are in object
        // order, so they are read at the object index the order maps that slot to. Using either
        // index on the wrong array compiles and produces extents for the wrong objects.
        for (int sorted_slot = first_slot; sorted_slot < past_last_slot; ++sorted_slot) {
            int object_index = host_radius_order_to_object[sorted_slot];

            if (host_sorted_annulus_lower_bound_km[sorted_slot] < block_lower_bound_km) {
                block_lower_bound_km = host_sorted_annulus_lower_bound_km[sorted_slot];
            }
            
            float object_upper_bound_km = host_maximum_radius_km[object_index] + host_residual_radius_km[object_index];
            if (object_upper_bound_km > block_upper_bound_km) {
                block_upper_bound_km = object_upper_bound_km;
            }
        }
        host_block_lower_bound_km[block_index] = block_lower_bound_km;
        host_block_upper_bound_km[block_index] = block_upper_bound_km;
    }
}

} // namespace screening
