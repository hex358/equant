// ============================================================================
// K3 Confirmation Stage and Kinematic TCA Refinement
// ============================================================================

// Executes the final confirmation pipeline stage. Candidate arcs emitted by K2
// are expanded into individual orbital approach cycles, and each approach is refined
// by parabolic and dominant-harmonic estimates of the local minimum separation.
//
// Three stages:
// 1. build_k3_approach_count_sort_keys: Computes per-arc approach counts and clamps to [0, 255].
// 2. CUB DeviceRadixSort: Groups arcs by approach count to homogenize warp execution lengths.
// 3. confirm_k3_arc_approaches: Evaluates one thread per arc, iterating cycles with kinematic refinement.
#include "../types/screening_object.h"
#include "stages.h"
#include "../math/angle.cuh"
#include "../math/orbital_state.cuh"
#include "../math/tca.cuh"
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>

namespace screening {

// ============================================================================
// GPU Launch Configuration and Sort Parameters
// ============================================================================
constexpr int K3_COUNT_THREADS_PER_BLOCK = 256;    // build_k3_approach_count_sort_keys: 1 thread / arc
constexpr int K3_CONFIRM_THREADS_PER_BLOCK = 128;  // confirm_k3_arc_approaches: 1 thread / arc
constexpr int K3_CONFIRM_GRID_BLOCK_LIMIT = 65535; // Grid-stride loop block dimension limit
constexpr int K3_APPROACH_COUNT_KEY_MAX = 255;    // Key saturation bound for single 8-bit radix pass
constexpr int K3_APPROACH_COUNT_KEY_BITS = 8;      // Radix sort bit width

// ============================================================================
// Warp-Level Collective Output Compaction
// ============================================================================
// Compacts confirmed approaches using warp ballots. Active lanes vote on confirmation;
// popcount over the lane prefix mask yields a dense within-warp rank. An elected leader lane
// reserves the contiguous global output span with a single atomicAdd per emitting warp,
// broadcast across the warp via shuffle, eliminating per-record atomic contention.
__device__ __forceinline__ void emit_confirmed_records_warp_compacted(
    unsigned active_mask,
    ConfirmedApproach* __restrict__ confirmed_approaches,
    int* __restrict__ confirmed_approach_count,
    int confirmed_approach_capacity,
    bool is_confirmed,
    const ConfirmedApproach& confirmed_approach) {
    unsigned survivor_mask = __ballot_sync(active_mask, is_confirmed ? 1u : 0u);
    if (survivor_mask == 0u) return;
    int lane_index = threadIdx.x & 31;
    int leader_lane = __ffs(survivor_mask) - 1;
    int warp_output_base = 0;
    if (lane_index == leader_lane) {
        warp_output_base = atomicAdd(confirmed_approach_count, __popc(survivor_mask));
    }
    warp_output_base = __shfl_sync(active_mask, warp_output_base, leader_lane);
    if (is_confirmed) {
        int output_index = warp_output_base + __popc(survivor_mask & ((1u << lane_index) - 1));
        if (output_index < confirmed_approach_capacity) {
            confirmed_approaches[output_index] = confirmed_approach;
        }
    }
}

// ============================================================================
// Kernel: Build K3 Approach Count Sort Keys
// ============================================================================
// Computes an approximate approach count per candidate arc to serve as a radix sort key.
// Evaluates one thread per arc. The approach count is estimated from the arc duration
// multiplied by the combined mean motion rate sigma = Mdot_A + Mdot_B, using INV_TWO_PI
// to avoid FP32/FP64 division. Clamping the key to [0, 255] enables a single 8-bit radix sort pass.
// Concurrently accumulates the true total approach count via block-level reduction.
__global__ void build_k3_approach_count_sort_keys(
    const CandidateArc* __restrict__ arcs,
    int arc_count,
    const double* __restrict__ mean_anomaly_rates,
    int* __restrict__ approach_count_sort_keys,
    unsigned long long* __restrict__ total_approach_count) {
    int arc_index = blockIdx.x * K3_COUNT_THREADS_PER_BLOCK + threadIdx.x;
    int approach_count = 0;
    if (arc_index < arc_count) {
        CandidateArc arc = arcs[arc_index];
        float summed_mean_anomaly_rate = (float)mean_anomaly_rates[arc.object_a_index] + (float)mean_anomaly_rates[arc.object_b_index];
        approach_count = (int)floorf((arc.end_time_minutes - arc.start_time_minutes) * summed_mean_anomaly_rate * (float)INV_TWO_PI + 0.5f) + 1;
        if (approach_count < 1) approach_count = 1;
        approach_count_sort_keys[arc_index] = (approach_count < K3_APPROACH_COUNT_KEY_MAX)
            ? approach_count : K3_APPROACH_COUNT_KEY_MAX;
    }

    // Reduce per-thread counts in shared memory so each block performs one global atomic add.
    typedef cub::BlockReduce<unsigned long long, K3_COUNT_THREADS_PER_BLOCK> ApproachCountBlockReduce;
    __shared__ typename ApproachCountBlockReduce::TempStorage block_reduce_storage;
    unsigned long long block_approach_count = ApproachCountBlockReduce(block_reduce_storage).Sum((unsigned long long)approach_count);
    if (threadIdx.x == 0 && block_approach_count) {
        atomicAdd(total_approach_count, block_approach_count);
    }
}

// ============================================================================
// Kernel: Confirm K3 Arc Approaches
// ============================================================================
// Evaluates candidate arcs (one thread per arc) across a grid-stride loop, stepping
// through each cycle to determine the precise local minimum separation distance.
// Launch bounds target four blocks per multiprocessor, which holds occupancy up while
// capping the register count so nothing spills to local memory.
__launch_bounds__(K3_CONFIRM_THREADS_PER_BLOCK, 4)
__global__ void confirm_k3_arc_approaches(
    const CandidateArc* __restrict__ arcs,
    const int* __restrict__ sorted_arc_ids,
    int arc_count,
    const K2ScreeningObject* __restrict__ screening_objects,
    const K3HarmonicCorrections* __restrict__ harmonic_corrections,
    const K3ConfirmationObject* __restrict__ confirmation_objects,
    float screening_radius_km,
    double horizon_minutes,
    ConfirmedApproach* __restrict__ confirmed_approaches,
    int* __restrict__ confirmed_approach_count,
    int confirmed_approach_capacity) {
    const float two_pi_fp32 = (float)TWO_PI;
    // Horizon powers for the quartic and quintic drag pairs. Kernel-wide constants, so they are
    // formed once per thread rather than per arc: FP64 runs at 1/64 rate on sm_86, and the
    // per-cycle loop below is otherwise free of FP64.
    const float horizon_cubed_fp32 = (float)(horizon_minutes * horizon_minutes * horizon_minutes);
    const float horizon_fourth_fp32 = (float)(horizon_minutes * horizon_minutes * horizon_minutes * horizon_minutes);

    for (int sorted_arc_index = blockIdx.x * K3_CONFIRM_THREADS_PER_BLOCK + threadIdx.x;
         sorted_arc_index < arc_count;
         sorted_arc_index += gridDim.x * K3_CONFIRM_THREADS_PER_BLOCK) {
        CandidateArc arc = arcs[sorted_arc_ids ? sorted_arc_ids[sorted_arc_index] : sorted_arc_index];
        const K2ScreeningObject& screening_object_a = screening_objects[arc.object_a_index];
        const K2ScreeningObject& screening_object_b = screening_objects[arc.object_b_index];
        // K3-only state: a separate per-arc gather, so k2_emit's per-pair gather never carries it.
        const K3ConfirmationObject& confirmation_object_a = confirmation_objects[arc.object_a_index];
        const K3ConfirmationObject& confirmation_object_b = confirmation_objects[arc.object_b_index];

        // The summed mean-anomaly rate sets the fast approach period used to tile this arc.
        double mean_anomaly_rate_a = confirmation_object_a.mean_anomaly_rate_rad_per_min;
        double mean_anomaly_rate_b = confirmation_object_b.mean_anomaly_rate_rad_per_min;
        float fast_angular_rate = (float)(mean_anomaly_rate_a + mean_anomaly_rate_b);
        float approach_period_minutes = two_pi_fp32 / fast_angular_rate;
        const float inverse_fast_angular_rate = 1.0f / fast_angular_rate;
        const float inverse_fast_angular_rate_squared = inverse_fast_angular_rate * inverse_fast_angular_rate;
        float mean_anomaly_rate_a_fp32 = (float)mean_anomaly_rate_a;
        float mean_anomaly_rate_b_fp32 = (float)mean_anomaly_rate_b;

        // Loads precomputed double-single initial mean anomalies and secular rates.
        // Pre-splitting into high/low limbs enables FP32 phase accumulation without losing precision.
        const float initial_mean_anomaly_high_a = screening_object_a.initial_mean_anomaly_high_radians;
        const float initial_mean_anomaly_low_a = screening_object_a.initial_mean_anomaly_low_radians;
        const float mean_anomaly_rate_high_a = screening_object_a.mean_anomaly_rate_high_rad_per_min;
        const float mean_anomaly_rate_low_a = screening_object_a.mean_anomaly_rate_low_rad_per_min;
        const float initial_mean_anomaly_high_b = screening_object_b.initial_mean_anomaly_high_radians;
        const float initial_mean_anomaly_low_b = screening_object_b.initial_mean_anomaly_low_radians;
        const float mean_anomaly_rate_high_b = screening_object_b.mean_anomaly_rate_high_rad_per_min;
        const float mean_anomaly_rate_low_b = screening_object_b.mean_anomaly_rate_low_rad_per_min;
        const float half_mean_anomaly_acceleration_a = screening_object_a.half_mean_anomaly_acceleration_rad_per_min2;
        const float half_mean_anomaly_acceleration_b = screening_object_b.half_mean_anomaly_acceleration_rad_per_min2;
        const float cubic_phase_coefficient_a = screening_object_a.cubic_phase_coefficient_rad_per_min3;
        const float cubic_phase_coefficient_b = screening_object_b.cubic_phase_coefficient_rad_per_min3;
        const float cubic_endpoint_slope_a = confirmation_object_a.cubic_endpoint_cancellation_rad_per_min;
        const float cubic_endpoint_slope_b = confirmation_object_b.cubic_endpoint_cancellation_rad_per_min;
        const float quartic_phase_coefficient_a = screening_object_a.quartic_phase_coefficient_rad_per_min4;
        const float quartic_phase_coefficient_b = screening_object_b.quartic_phase_coefficient_rad_per_min4;
        const float quintic_phase_coefficient_a = screening_object_a.quintic_phase_coefficient_rad_per_min5;
        const float quintic_phase_coefficient_b = screening_object_b.quintic_phase_coefficient_rad_per_min5;
        const float quartic_endpoint_slope_a = quartic_phase_coefficient_a * horizon_cubed_fp32;
        const float quartic_endpoint_slope_b = quartic_phase_coefficient_b * horizon_cubed_fp32;
        const float quintic_endpoint_slope_a = quintic_phase_coefficient_a * horizon_fourth_fp32;
        const float quintic_endpoint_slope_b = quintic_phase_coefficient_b * horizon_fourth_fp32;

        // Inflated squared screening threshold: rho_inflated = rho + delta_3A + delta_3B + eps_3A + eps_3B.
        // K3 evaluates the out-of-plane J2 1u wave and in-plane k=2 harmonic explicitly, so it uses
        // the tighter delta_3 residual radius and eps_3 harmonic margin (summing k>=3 only).
        const K3HarmonicCorrections harmonic_corrections_a = harmonic_corrections[arc.object_a_index];
        const K3HarmonicCorrections harmonic_corrections_b = harmonic_corrections[arc.object_b_index];
        float inflated_screening_radius_km = screening_radius_km
            + confirmation_object_a.k3_residual_radius_km + confirmation_object_b.k3_residual_radius_km
            + harmonic_corrections_a.higher_harmonic_margin_km + harmonic_corrections_b.higher_harmonic_margin_km;
        float screening_radius_squared_km2 = inflated_screening_radius_km * inflated_screening_radius_km;

        // Subdivides the candidate arc into approach cycles evenly spaced across its span. The
        // count is rounded from the span over one approach period, so the spacing below is the
        // span divided by the intervals rather than the period itself.
        int approach_count = (int)floorf((arc.end_time_minutes - arc.start_time_minutes) / approach_period_minutes + 0.5f) + 1;
        if (approach_count < 1) approach_count = 1;
        float approach_step_minutes = (approach_count > 1)
            ? (arc.end_time_minutes - arc.start_time_minutes) / (float)(approach_count - 1)
            : approach_period_minutes;
        const float half_approach_width_minutes = 0.5f * approach_step_minutes;

        // Walks individual approach cycles within the candidate arc.
        // Frames and mean anomalies are evaluated fresh from absolute cycle_center_minutes each cycle,
        // preventing cumulative numerical integration drift across long horizons.
        for (int approach_index = 0; approach_index < approach_count; ++approach_index) {
            float cycle_center_minutes = arc.start_time_minutes + (float)approach_index * approach_step_minutes;

            float sin_argument_of_perigee_a;
            float cos_argument_of_perigee_a;
            __sincosf(
                confirmation_object_a.initial_argument_of_perigee_radians + screening_object_a.argument_of_perigee_rate_rad_per_min * cycle_center_minutes,
                &sin_argument_of_perigee_a, &cos_argument_of_perigee_a);

            float sin_ascending_node_a;
            float cos_ascending_node_a;
            __sincosf(
                confirmation_object_a.initial_raan_radians + screening_object_a.nodal_precession_rate_rad_per_min * cycle_center_minutes
                + (confirmation_object_a.raan_quadratic_coefficient_rad_per_min2 * cycle_center_minutes - confirmation_object_a.raan_endpoint_slope_rad_per_min) * cycle_center_minutes,
                &sin_ascending_node_a, &cos_ascending_node_a);

            float sin_argument_of_perigee_b;
            float cos_argument_of_perigee_b;
            __sincosf(
                confirmation_object_b.initial_argument_of_perigee_radians + screening_object_b.argument_of_perigee_rate_rad_per_min * cycle_center_minutes,
                &sin_argument_of_perigee_b, &cos_argument_of_perigee_b);

            float sin_ascending_node_b;
            float cos_ascending_node_b;
            __sincosf(
                confirmation_object_b.initial_raan_radians + screening_object_b.nodal_precession_rate_rad_per_min * cycle_center_minutes
                + (confirmation_object_b.raan_quadratic_coefficient_rad_per_min2 * cycle_center_minutes - confirmation_object_b.raan_endpoint_slope_rad_per_min) * cycle_center_minutes,
                &sin_ascending_node_b, &cos_ascending_node_b);

            // Linearized inclination about horizon midpoint (H/2).
            const float inclination_delta_a = __fmaf_rn(
                confirmation_object_a.inclination_rate_rad_per_min,
                cycle_center_minutes,
                -confirmation_object_a.midpoint_inclination_offset_radians);
            const float inclination_delta_b = __fmaf_rn(
                confirmation_object_b.inclination_rate_rad_per_min,
                cycle_center_minutes,
                -confirmation_object_b.midpoint_inclination_offset_radians);
            const float cos_inclination_a = confirmation_object_a.cos_inclination - confirmation_object_a.sin_inclination * inclination_delta_a;
            const float sin_inclination_a = confirmation_object_a.sin_inclination + confirmation_object_a.cos_inclination * inclination_delta_a;
            const float cos_inclination_b = confirmation_object_b.cos_inclination - confirmation_object_b.sin_inclination * inclination_delta_b;
            const float sin_inclination_b = confirmation_object_b.sin_inclination + confirmation_object_b.cos_inclination * inclination_delta_b;

            // Mean anomalies evaluated at cycle_center_minutes via double-single reduction.
            float mean_anomaly_a = evaluate_reduced_mean_anomaly(
                initial_mean_anomaly_high_a, initial_mean_anomaly_low_a, mean_anomaly_rate_high_a, mean_anomaly_rate_low_a,
                half_mean_anomaly_acceleration_a, cubic_phase_coefficient_a, cubic_endpoint_slope_a,
                quartic_phase_coefficient_a, quartic_endpoint_slope_a, quintic_phase_coefficient_a, quintic_endpoint_slope_a, cycle_center_minutes);
            float mean_anomaly_b = evaluate_reduced_mean_anomaly(
                initial_mean_anomaly_high_b, initial_mean_anomaly_low_b, mean_anomaly_rate_high_b, mean_anomaly_rate_low_b,
                half_mean_anomaly_acceleration_b, cubic_phase_coefficient_b, cubic_endpoint_slope_b,
                quartic_phase_coefficient_b, quartic_endpoint_slope_b, quintic_phase_coefficient_b, quintic_endpoint_slope_b, cycle_center_minutes);
            float sin_mean_anomaly_a;
            float cos_mean_anomaly_a;
            float sin_mean_anomaly_b;
            float cos_mean_anomaly_b;
            __sincosf(mean_anomaly_a, &sin_mean_anomaly_a, &cos_mean_anomaly_a);
            __sincosf(mean_anomaly_b, &sin_mean_anomaly_b, &cos_mean_anomaly_b);

            // Perifocal basis vectors P and Q for objects A and B.
            float primary_axis_a[3] = {
                cos_ascending_node_a * cos_argument_of_perigee_a - sin_ascending_node_a * sin_argument_of_perigee_a * cos_inclination_a,
                sin_ascending_node_a * cos_argument_of_perigee_a + cos_ascending_node_a * sin_argument_of_perigee_a * cos_inclination_a,
                sin_argument_of_perigee_a * sin_inclination_a
            };
            float secondary_axis_a[3] = {
                -cos_ascending_node_a * sin_argument_of_perigee_a - sin_ascending_node_a * cos_argument_of_perigee_a * cos_inclination_a,
                -sin_ascending_node_a * sin_argument_of_perigee_a + cos_ascending_node_a * cos_argument_of_perigee_a * cos_inclination_a,
                cos_argument_of_perigee_a * sin_inclination_a
            };
            float primary_axis_b[3] = {
                cos_ascending_node_b * cos_argument_of_perigee_b - sin_ascending_node_b * sin_argument_of_perigee_b * cos_inclination_b,
                sin_ascending_node_b * cos_argument_of_perigee_b + cos_ascending_node_b * sin_argument_of_perigee_b * cos_inclination_b,
                sin_argument_of_perigee_b * sin_inclination_b
            };
            float secondary_axis_b[3] = {
                -cos_ascending_node_b * sin_argument_of_perigee_b - sin_ascending_node_b * cos_argument_of_perigee_b * cos_inclination_b,
                -sin_ascending_node_b * sin_argument_of_perigee_b + cos_ascending_node_b * cos_argument_of_perigee_b * cos_inclination_b,
                cos_argument_of_perigee_b * sin_inclination_b
            };

            // In-plane harmonic k=0,1 coordinates and derivatives with respect to mean anomaly:
            // p = x0 + Xc*cos(M) + Xs*sin(M), dp/dM = Xs*cos(M) - Xc*sin(M), d2p/dM2 = -(p - x0).
            float orbital_plane_position_x_a = screening_object_a.perifocal_offset_x_km
                + confirmation_object_a.x_cosine_harmonic_km * cos_mean_anomaly_a
                + confirmation_object_a.x_sine_harmonic_km * sin_mean_anomaly_a;
            float orbital_plane_position_y_a = screening_object_a.perifocal_offset_y_km
                + confirmation_object_a.y_cosine_harmonic_km * cos_mean_anomaly_a
                + confirmation_object_a.y_sine_harmonic_km * sin_mean_anomaly_a;
            float orbital_plane_derivative_wrt_mean_anomaly_x_a = confirmation_object_a.x_sine_harmonic_km * cos_mean_anomaly_a
                - confirmation_object_a.x_cosine_harmonic_km * sin_mean_anomaly_a;
            float orbital_plane_derivative_wrt_mean_anomaly_y_a = confirmation_object_a.y_sine_harmonic_km * cos_mean_anomaly_a
                - confirmation_object_a.y_cosine_harmonic_km * sin_mean_anomaly_a;
            float orbital_plane_negative_second_derivative_x_a = confirmation_object_a.x_cosine_harmonic_km * cos_mean_anomaly_a
                + confirmation_object_a.x_sine_harmonic_km * sin_mean_anomaly_a;
            float orbital_plane_negative_second_derivative_y_a = confirmation_object_a.y_cosine_harmonic_km * cos_mean_anomaly_a
                + confirmation_object_a.y_sine_harmonic_km * sin_mean_anomaly_a;

            float orbital_plane_position_x_b = screening_object_b.perifocal_offset_x_km
                + confirmation_object_b.x_cosine_harmonic_km * cos_mean_anomaly_b
                + confirmation_object_b.x_sine_harmonic_km * sin_mean_anomaly_b;
            float orbital_plane_position_y_b = screening_object_b.perifocal_offset_y_km
                + confirmation_object_b.y_cosine_harmonic_km * cos_mean_anomaly_b
                + confirmation_object_b.y_sine_harmonic_km * sin_mean_anomaly_b;
            float orbital_plane_derivative_wrt_mean_anomaly_x_b = confirmation_object_b.x_sine_harmonic_km * cos_mean_anomaly_b
                - confirmation_object_b.x_cosine_harmonic_km * sin_mean_anomaly_b;
            float orbital_plane_derivative_wrt_mean_anomaly_y_b = confirmation_object_b.y_sine_harmonic_km * cos_mean_anomaly_b
                - confirmation_object_b.y_cosine_harmonic_km * sin_mean_anomaly_b;
            float orbital_plane_negative_second_derivative_x_b = confirmation_object_b.x_cosine_harmonic_km * cos_mean_anomaly_b
                + confirmation_object_b.x_sine_harmonic_km * sin_mean_anomaly_b;
            float orbital_plane_negative_second_derivative_y_b = confirmation_object_b.y_cosine_harmonic_km * cos_mean_anomaly_b
                + confirmation_object_b.y_sine_harmonic_km * sin_mean_anomaly_b;

            // cos(2M) and sin(2M) from the double-angle identities, so the k=2 harmonic costs no
            // further sincos call.
            const float cos_double_mean_anomaly_a = cos_mean_anomaly_a * cos_mean_anomaly_a - sin_mean_anomaly_a * sin_mean_anomaly_a;
            const float sin_double_mean_anomaly_a = 2.0f * sin_mean_anomaly_a * cos_mean_anomaly_a;
            const float cos_double_mean_anomaly_b = cos_mean_anomaly_b * cos_mean_anomaly_b - sin_mean_anomaly_b * sin_mean_anomaly_b;
            const float sin_double_mean_anomaly_b = 2.0f * sin_mean_anomaly_b * cos_mean_anomaly_b;

            float x_cosine_second_harmonic_km_a = harmonic_corrections_a.x_cosine_second_harmonic_km;
            float x_sine_second_harmonic_km_a = harmonic_corrections_a.x_sine_second_harmonic_km;
            float y_cosine_second_harmonic_km_a = harmonic_corrections_a.y_cosine_second_harmonic_km;
            float y_sine_second_harmonic_km_a = harmonic_corrections_a.y_sine_second_harmonic_km;

            float x_cosine_second_harmonic_km_b = harmonic_corrections_b.x_cosine_second_harmonic_km;
            float x_sine_second_harmonic_km_b = harmonic_corrections_b.x_sine_second_harmonic_km;
            float y_cosine_second_harmonic_km_b = harmonic_corrections_b.y_cosine_second_harmonic_km;
            float y_sine_second_harmonic_km_b = harmonic_corrections_b.y_sine_second_harmonic_km;

            // J3 long-period eccentricity drift, folded into the k=0 and k=2 slots. The J3
            // eccentricity vector drifts slowly with the argument of perigee; projecting it onto
            // the perifocal axes gives a displacement that is a product of two sinusoids in the
            // mean anomaly, so the product-to-sum expansion puts it entirely into the constant
            // (k=0) and double-mean-anomaly (k=2) slots that already exist. The weights below are
            // that expansion's coefficients: 3/2 on the k=0 member and 1/2 on each k=2 member.
            // No new harmonic slot is needed, so the derivative machinery below picks the drift
            // up unchanged.
            //
            // evaluate_orbital_state applies the same expansion with the same weights. It is
            // written out per object here because this loop already holds the pair in registers.
            {
                const float j3_sine_projection_a = sin_argument_of_perigee_a * harmonic_corrections_a.j3_cos_initial_argument_km - cos_argument_of_perigee_a * harmonic_corrections_a.j3_sin_initial_argument_km;
                const float j3_cosine_projection_a = harmonic_corrections_a.j3_amplitude_km - (cos_argument_of_perigee_a * harmonic_corrections_a.j3_cos_initial_argument_km + sin_argument_of_perigee_a * harmonic_corrections_a.j3_sin_initial_argument_km);
                const float j3_x_correction_a = j3_sine_projection_a * cos_argument_of_perigee_a + j3_cosine_projection_a * sin_argument_of_perigee_a;
                const float j3_y_correction_a = j3_sine_projection_a * sin_argument_of_perigee_a - j3_cosine_projection_a * cos_argument_of_perigee_a;
                orbital_plane_position_x_a += -1.5f * j3_x_correction_a;
                orbital_plane_position_y_a += 1.5f * j3_y_correction_a;
                x_cosine_second_harmonic_km_a += 0.5f * j3_x_correction_a;
                x_sine_second_harmonic_km_a -= 0.5f * j3_y_correction_a;
                y_cosine_second_harmonic_km_a += 0.5f * j3_y_correction_a;
                y_sine_second_harmonic_km_a += 0.5f * j3_x_correction_a;
            }
            {
                const float j3_sine_projection_b = sin_argument_of_perigee_b * harmonic_corrections_b.j3_cos_initial_argument_km - cos_argument_of_perigee_b * harmonic_corrections_b.j3_sin_initial_argument_km;
                const float j3_cosine_projection_b = harmonic_corrections_b.j3_amplitude_km - (cos_argument_of_perigee_b * harmonic_corrections_b.j3_cos_initial_argument_km + sin_argument_of_perigee_b * harmonic_corrections_b.j3_sin_initial_argument_km);
                const float j3_x_correction_b = j3_sine_projection_b * cos_argument_of_perigee_b + j3_cosine_projection_b * sin_argument_of_perigee_b;
                const float j3_y_correction_b = j3_sine_projection_b * sin_argument_of_perigee_b - j3_cosine_projection_b * cos_argument_of_perigee_b;
                orbital_plane_position_x_b += -1.5f * j3_x_correction_b;
                orbital_plane_position_y_b += 1.5f * j3_y_correction_b;
                x_cosine_second_harmonic_km_b += 0.5f * j3_x_correction_b;
                x_sine_second_harmonic_km_b -= 0.5f * j3_y_correction_b;
                y_cosine_second_harmonic_km_b += 0.5f * j3_y_correction_b;
                y_sine_second_harmonic_km_b += 0.5f * j3_x_correction_b;
            }

            // Adds the k=2 harmonic, now carrying the folded J3 drift. Differentiating cos(2M) or
            // sin(2M) with respect to M brings down a factor of 2 once and 4 twice, which is why
            // the first and second derivative accumulators take those scales.
            orbital_plane_position_x_a += x_cosine_second_harmonic_km_a * cos_double_mean_anomaly_a + x_sine_second_harmonic_km_a * sin_double_mean_anomaly_a;
            orbital_plane_position_y_a += y_cosine_second_harmonic_km_a * cos_double_mean_anomaly_a + y_sine_second_harmonic_km_a * sin_double_mean_anomaly_a;
            orbital_plane_derivative_wrt_mean_anomaly_x_a += 2.0f * (x_sine_second_harmonic_km_a * cos_double_mean_anomaly_a - x_cosine_second_harmonic_km_a * sin_double_mean_anomaly_a);
            orbital_plane_derivative_wrt_mean_anomaly_y_a += 2.0f * (y_sine_second_harmonic_km_a * cos_double_mean_anomaly_a - y_cosine_second_harmonic_km_a * sin_double_mean_anomaly_a);
            orbital_plane_negative_second_derivative_x_a += 4.0f * (x_cosine_second_harmonic_km_a * cos_double_mean_anomaly_a + x_sine_second_harmonic_km_a * sin_double_mean_anomaly_a);
            orbital_plane_negative_second_derivative_y_a += 4.0f * (y_cosine_second_harmonic_km_a * cos_double_mean_anomaly_a + y_sine_second_harmonic_km_a * sin_double_mean_anomaly_a);

            orbital_plane_position_x_b += x_cosine_second_harmonic_km_b * cos_double_mean_anomaly_b + x_sine_second_harmonic_km_b * sin_double_mean_anomaly_b;
            orbital_plane_position_y_b += y_cosine_second_harmonic_km_b * cos_double_mean_anomaly_b + y_sine_second_harmonic_km_b * sin_double_mean_anomaly_b;
            orbital_plane_derivative_wrt_mean_anomaly_x_b += 2.0f * (x_sine_second_harmonic_km_b * cos_double_mean_anomaly_b - x_cosine_second_harmonic_km_b * sin_double_mean_anomaly_b);
            orbital_plane_derivative_wrt_mean_anomaly_y_b += 2.0f * (y_sine_second_harmonic_km_b * cos_double_mean_anomaly_b - y_cosine_second_harmonic_km_b * sin_double_mean_anomaly_b);
            orbital_plane_negative_second_derivative_x_b += 4.0f * (x_cosine_second_harmonic_km_b * cos_double_mean_anomaly_b + x_sine_second_harmonic_km_b * sin_double_mean_anomaly_b);
            orbital_plane_negative_second_derivative_y_b += 4.0f * (y_cosine_second_harmonic_km_b * cos_double_mean_anomaly_b + y_sine_second_harmonic_km_b * sin_double_mean_anomaly_b);

            // Instantaneous dM/dt at the cycle center: the secular rate plus the derivative of
            // each drag term. The relative velocity and acceleration below scale by it.
            const float cycle_center_squared = cycle_center_minutes * cycle_center_minutes;
            const float instantaneous_mean_anomaly_rate_a = mean_anomaly_rate_a_fp32
                + 2.0f * half_mean_anomaly_acceleration_a * cycle_center_minutes
                + (3.0f * cubic_phase_coefficient_a * cycle_center_squared - cubic_endpoint_slope_a)
                + (4.0f * quartic_phase_coefficient_a * cycle_center_squared * cycle_center_minutes - quartic_endpoint_slope_a)
                + (5.0f * quintic_phase_coefficient_a * cycle_center_squared * cycle_center_squared - quintic_endpoint_slope_a);
            const float instantaneous_mean_anomaly_rate_b = mean_anomaly_rate_b_fp32
                + 2.0f * half_mean_anomaly_acceleration_b * cycle_center_minutes
                + (3.0f * cubic_phase_coefficient_b * cycle_center_squared - cubic_endpoint_slope_b)
                + (4.0f * quartic_phase_coefficient_b * cycle_center_squared * cycle_center_minutes - quartic_endpoint_slope_b)
                + (5.0f * quintic_phase_coefficient_b * cycle_center_squared * cycle_center_squared - quintic_endpoint_slope_b);
            float instantaneous_mean_anomaly_rate_squared_a = instantaneous_mean_anomaly_rate_a * instantaneous_mean_anomaly_rate_a;
            float instantaneous_mean_anomaly_rate_squared_b = instantaneous_mean_anomaly_rate_b * instantaneous_mean_anomaly_rate_b;

            // Out-of-plane J2 short-period 1u wave: z(u) = -wamp * sin(u), along normal axis W.
            float sin_argument_of_latitude_a = sin_argument_of_perigee_a * cos_mean_anomaly_a + cos_argument_of_perigee_a * sin_mean_anomaly_a;
            float cos_argument_of_latitude_a = cos_argument_of_perigee_a * cos_mean_anomaly_a - sin_argument_of_perigee_a * sin_mean_anomaly_a;
            float sin_argument_of_latitude_b = sin_argument_of_perigee_b * cos_mean_anomaly_b + cos_argument_of_perigee_b * sin_mean_anomaly_b;
            float cos_argument_of_latitude_b = cos_argument_of_perigee_b * cos_mean_anomaly_b - sin_argument_of_perigee_b * sin_mean_anomaly_b;
            float out_of_plane_position_a = -confirmation_object_a.out_of_plane_amplitude_km * sin_argument_of_latitude_a;
            float out_of_plane_derivative_wrt_mean_anomaly_a = -confirmation_object_a.out_of_plane_amplitude_km * cos_argument_of_latitude_a;
            float out_of_plane_position_b = -confirmation_object_b.out_of_plane_amplitude_km * sin_argument_of_latitude_b;
            float out_of_plane_derivative_wrt_mean_anomaly_b = -confirmation_object_b.out_of_plane_amplitude_km * cos_argument_of_latitude_b;
            float normal_axis_a[3] = {
                sin_ascending_node_a * sin_inclination_a,
                -cos_ascending_node_a * sin_inclination_a,
                cos_inclination_a
            };
            float normal_axis_b[3] = {
                sin_ascending_node_b * sin_inclination_b,
                -cos_ascending_node_b * sin_inclination_b,
                cos_inclination_b
            };


            // Forms relative position Dr, relative velocity Dv, and relative acceleration Da.
            float relative_position_km[3];
            float relative_velocity_km_per_min[3];
            float relative_acceleration_km_per_min2[3];

            #pragma unroll
            for (int component = 0; component < 3; ++component) {
                relative_position_km[component] = (orbital_plane_position_x_a * primary_axis_a[component] + orbital_plane_position_y_a * secondary_axis_a[component] + out_of_plane_position_a * normal_axis_a[component]) - (orbital_plane_position_x_b * primary_axis_b[component] + orbital_plane_position_y_b * secondary_axis_b[component] + out_of_plane_position_b * normal_axis_b[component]);
                relative_velocity_km_per_min[component] = instantaneous_mean_anomaly_rate_a * (orbital_plane_derivative_wrt_mean_anomaly_x_a * primary_axis_a[component] + orbital_plane_derivative_wrt_mean_anomaly_y_a * secondary_axis_a[component] + out_of_plane_derivative_wrt_mean_anomaly_a * normal_axis_a[component]) - instantaneous_mean_anomaly_rate_b * (orbital_plane_derivative_wrt_mean_anomaly_x_b * primary_axis_b[component] + orbital_plane_derivative_wrt_mean_anomaly_y_b * secondary_axis_b[component] + out_of_plane_derivative_wrt_mean_anomaly_b * normal_axis_b[component]);
                relative_acceleration_km_per_min2[component] = -instantaneous_mean_anomaly_rate_squared_a * (orbital_plane_negative_second_derivative_x_a * primary_axis_a[component] + orbital_plane_negative_second_derivative_y_a * secondary_axis_a[component] + out_of_plane_position_a * normal_axis_a[component]) + instantaneous_mean_anomaly_rate_squared_b * (orbital_plane_negative_second_derivative_x_b * primary_axis_b[component] + orbital_plane_negative_second_derivative_y_b * secondary_axis_b[component] + out_of_plane_position_b * normal_axis_b[component]);
            }

            // Closed-form parabolic TCA step
            // Evaluates q = Dr.Dr, q' = 2*Dr.Dv, and q'' = 2*(Dv.Dv + Dr.Da).
            // Solves for the parabolic stationary point dt = -q' / q'', clamped to the cycle half-width.
            float distance_squared_at_cycle_center_km2 = dot_product_3d(relative_position_km, relative_position_km);
            float distance_squared_rate_km2_per_min = 2.0f * dot_product_3d(relative_position_km, relative_velocity_km_per_min);
            float distance_squared_acceleration_km2_per_min2 = 2.0f * (dot_product_3d(relative_velocity_km_per_min, relative_velocity_km_per_min) + dot_product_3d(relative_position_km, relative_acceleration_km_per_min2));
            float safe_distance_squared_acceleration_km2_per_min2 = (fabsf(distance_squared_acceleration_km2_per_min2) > 1e-20f)
                ? distance_squared_acceleration_km2_per_min2 : 1e-20f;
            // Clamping the step to the cycle half-width keeps this cycle's solve inside its own
            // half of the lattice. Without it a flat or wrong-signed curvature would let the step
            // run into a neighboring cycle, which that neighbor already covers, and the same
            // approach would be confirmed twice while the cycle it left goes unexamined.
            float time_offset_minutes = fmaxf(
                -half_approach_width_minutes,
                fminf(half_approach_width_minutes, -distance_squared_rate_km2_per_min / safe_distance_squared_acceleration_km2_per_min2));
            float minimum_distance_squared_km2 = distance_squared_at_cycle_center_km2
                + distance_squared_rate_km2_per_min * time_offset_minutes
                + 0.5f * distance_squared_acceleration_km2_per_min2 * time_offset_minutes * time_offset_minutes;

            // Dominant-harmonic refinement step
            // When the cycle center is displaced far from the true minimum, local quadratic curvature q''
            // can point away from the minimum. Recasting the separation within the fast cycle as a dominant
            // sinusoid at the approach frequency omega = Mdot_A + Mdot_B:
            //     q(dt) = a + b*cos(omega*dt) + c*sin(omega*dt)
            // Matching derivatives at dt = 0 gives:
            //     q(0) = a + b  ==>  a = q - b
            //     q'(0) = omega*c  ==>  c = q' / omega
            //     q''(0) = -omega^2 * b  ==>  b = -q'' / omega^2
            // The minimum of b*cos(omega*dt) + c*sin(omega*dt) is attained at omega*dt = atan2(-c, -b),
            // yielding minimum squared distance q_min = a - sqrt(b^2 + c^2).
            // Taking the smaller estimate is conservative: the harmonic refinement can widen
            // acceptance, but it cannot reject an approach retained by the parabolic estimate.
            const float harmonic_cosine_coefficient = -distance_squared_acceleration_km2_per_min2 * inverse_fast_angular_rate_squared;
            const float harmonic_sine_coefficient = distance_squared_rate_km2_per_min * inverse_fast_angular_rate;
            const float harmonic_constant = distance_squared_at_cycle_center_km2 - harmonic_cosine_coefficient;
            const float harmonic_time_offset_minutes = approximate_harmonic_minimum_phase(-harmonic_sine_coefficient, -harmonic_cosine_coefficient) * inverse_fast_angular_rate;
            const float harmonic_minimum_distance_squared_km2 = harmonic_constant - sqrtf(harmonic_cosine_coefficient * harmonic_cosine_coefficient + harmonic_sine_coefficient * harmonic_sine_coefficient);
            const bool use_harmonic_refinement = (harmonic_minimum_distance_squared_km2 < minimum_distance_squared_km2);
            time_offset_minutes = use_harmonic_refinement ? harmonic_time_offset_minutes : time_offset_minutes;
            minimum_distance_squared_km2 = use_harmonic_refinement
                ? harmonic_minimum_distance_squared_km2
                : minimum_distance_squared_km2;

            // Second closed-form refinement pass re-anchored at initial minimum
            // If the initial solve predicts a substantial offset (|dt1| > half_width / 8) and the
            // initial minimum still exceeds the confirmation threshold, re-evaluate exact kinematics
            // at t_refine = t_c + dt1 to compute a secondary displacement within the remaining cycle span.
            // Retaining the smallest distance from both passes prevents refinement from turning an
            // accepted approach into a rejection.
            {
                const float initial_time_offset_minutes = time_offset_minutes;
                // The parabolic fit's truncation error grows with the cube of the step, so a first
                // offset under an eighth of the half-width carries at most 1/512 of the error at
                // the full width. The primary solve is already accurate there and the second pass
                // is skipped; it runs only when the offset is large and the pair is still outside
                // the threshold.
                if ((minimum_distance_squared_km2 > screening_radius_squared_km2)
                    && (fabsf(initial_time_offset_minutes) > 0.125f * half_approach_width_minutes)) {
                    const float refinement_time_minutes = cycle_center_minutes + initial_time_offset_minutes;
                    float position_a_km[3];
                    float velocity_a_km_per_min[3];
                    float acceleration_a_km_per_min2[3];
                    float position_b_km[3];
                    float velocity_b_km_per_min[3];
                    float acceleration_b_km_per_min2[3];

                    evaluate_orbital_state(
                        screening_object_a, confirmation_object_a, harmonic_corrections_a,
                        horizon_cubed_fp32, horizon_fourth_fp32, refinement_time_minutes,
                        position_a_km, velocity_a_km_per_min, acceleration_a_km_per_min2);
                    evaluate_orbital_state(
                        screening_object_b, confirmation_object_b, harmonic_corrections_b,
                        horizon_cubed_fp32, horizon_fourth_fp32, refinement_time_minutes,
                        position_b_km, velocity_b_km_per_min, acceleration_b_km_per_min2);

                    float relative_position_at_refinement_km[3];
                    float relative_velocity_at_refinement_km_per_min[3];
                    float relative_acceleration_at_refinement_km_per_min2[3];

                    #pragma unroll
                    for (int component = 0; component < 3; ++component) {
                        relative_position_at_refinement_km[component] = position_a_km[component] - position_b_km[component];
                        relative_velocity_at_refinement_km_per_min[component] = velocity_a_km_per_min[component] - velocity_b_km_per_min[component];
                        relative_acceleration_at_refinement_km_per_min2[component] = acceleration_a_km_per_min2[component] - acceleration_b_km_per_min2[component];
                    }

                    const float distance_squared_at_refinement_km2 = dot_product_3d(relative_position_at_refinement_km, relative_position_at_refinement_km);
                    const float distance_squared_rate_at_refinement_km2_per_min = 2.0f * dot_product_3d(relative_position_at_refinement_km, relative_velocity_at_refinement_km_per_min);
                    const float distance_squared_acceleration_at_refinement_km2_per_min2 = 2.0f * (
                        dot_product_3d(relative_velocity_at_refinement_km_per_min, relative_velocity_at_refinement_km_per_min)
                        + dot_product_3d(relative_position_at_refinement_km, relative_acceleration_at_refinement_km_per_min2));
                    const float safe_distance_squared_acceleration_at_refinement_km2_per_min2 =
                        (fabsf(distance_squared_acceleration_at_refinement_km2_per_min2) > 1e-20f)
                        ? distance_squared_acceleration_at_refinement_km2_per_min2 : 1e-20f;

                    // Keep the second displacement inside the portion of this cycle remaining after
                    // the first displacement, so refinement cannot jump into a neighboring cycle.
                    const float second_time_offset_minutes = fmaxf(
                        -half_approach_width_minutes - initial_time_offset_minutes,
                        fminf(
                            half_approach_width_minutes - initial_time_offset_minutes,
                            -distance_squared_rate_at_refinement_km2_per_min / safe_distance_squared_acceleration_at_refinement_km2_per_min2));
                    const float second_distance_squared_km2 = distance_squared_at_refinement_km2
                        + distance_squared_rate_at_refinement_km2_per_min * second_time_offset_minutes
                        + 0.5f * distance_squared_acceleration_at_refinement_km2_per_min2 * second_time_offset_minutes * second_time_offset_minutes;

                    if (distance_squared_at_refinement_km2 < minimum_distance_squared_km2) {
                        minimum_distance_squared_km2 = distance_squared_at_refinement_km2;
                        time_offset_minutes = initial_time_offset_minutes;
                    }
                    if (second_distance_squared_km2 < minimum_distance_squared_km2) {
                        minimum_distance_squared_km2 = second_distance_squared_km2;
                        time_offset_minutes = initial_time_offset_minutes + second_time_offset_minutes;
                    }
                }
            }

            ConfirmedApproach confirmed_approach;
            confirmed_approach.object_a_index = arc.object_a_index;
            confirmed_approach.object_b_index = arc.object_b_index;
            confirmed_approach.tca_minutes = cycle_center_minutes + time_offset_minutes;
            confirmed_approach.minimum_distance_squared_km2 = minimum_distance_squared_km2;

            // Every lane calls in; the ballot inside decides which of them actually write, so
            // only the cycles that closed to within the threshold reach the output queue.
            emit_confirmed_records_warp_compacted(
                __activemask(),
                confirmed_approaches,
                confirmed_approach_count,
                confirmed_approach_capacity,
                minimum_distance_squared_km2 <= screening_radius_squared_km2,
                confirmed_approach);
        }
    }
}

// ============================================================================
// Kernel: Initialize K3 Arc Indices
// ============================================================================
__global__ void initialize_k3_arc_indices(int* arc_indices, int arc_count) {
    int arc_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (arc_index < arc_count) {
        arc_indices[arc_index] = arc_index;
    }
}

// ============================================================================
// Host Interface: Run K3 Confirmation And Scratch Allocation
// ============================================================================
// Scratch storage is allocated by the caller in a single contiguous arena to avoid
// device memory allocation and deallocation overheads on the execution path.
// Layout of the arena: [arc_indices_in | arc_indices_out | sort_keys_out | 256B-aligned radix temp]
static inline size_t k3_radix_sort_scratch_bytes(int arc_count) {
    size_t scratch_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        (void*)nullptr,
        scratch_bytes,
        (const int*)nullptr,
        (int*)nullptr,
        (const int*)nullptr,
        (int*)nullptr,
        arc_count,
        0,
        K3_APPROACH_COUNT_KEY_BITS);
    return scratch_bytes;
}

// Total contiguous bytes the caller must allocate for K3: the three int arrays the sort works
// over, plus CUB's own temporary buffer. The trailing 256 covers the alignment padding
// run_k3_confirmation inserts before the CUB region, which can be up to 255 bytes.
size_t k3_sort_scratch_bytes(int arc_count) {
    if (arc_count <= 0) return 256;
    return (size_t)3 * arc_count * sizeof(int) + k3_radix_sort_scratch_bytes(arc_count) + 256;
}

void run_k3_confirmation(
    const CandidateArc* device_arcs,
    int arc_count,
    const K2ScreeningObject* device_screening_objects,
    const double* device_mean_anomaly_rates,
    float screening_radius_km,
    double horizon_minutes,
    int* device_approach_count_sort_keys,
    long long* device_approach_total_storage,
    void* device_sort_scratch,
    size_t sort_scratch_bytes,
    ConfirmedApproach* device_confirmed_approaches,
    int* device_confirmed_approach_count,
    int confirmed_approach_capacity) {
    cudaMemset(device_confirmed_approach_count, 0, sizeof(int));
    if (arc_count <= 0) return;
    const int count_kernel_block_count = (arc_count + K3_COUNT_THREADS_PER_BLOCK - 1) / K3_COUNT_THREADS_PER_BLOCK;

    // Partitions caller-allocated arena with 256-byte alignment for CUB temporary buffers.
    int* device_arc_indices_in = (int*)device_sort_scratch;
    int* device_arc_indices_out = device_arc_indices_in + arc_count;
    int* device_approach_count_sort_keys_out = device_arc_indices_out + arc_count;
    size_t radix_sort_offset_bytes = ((size_t)3 * arc_count * sizeof(int) + 255u) & ~(size_t)255u;
    void* device_radix_sort_scratch = (void*)((char*)device_sort_scratch + radix_sort_offset_bytes);
    size_t radix_sort_scratch_bytes = sort_scratch_bytes - radix_sort_offset_bytes;

    // 1. Computes per-arc approach count sort keys and accumulates total count via block reduction.
    cudaMemset(device_approach_total_storage + arc_count, 0, sizeof(long long));
    build_k3_approach_count_sort_keys<<<count_kernel_block_count, K3_COUNT_THREADS_PER_BLOCK>>>(
        device_arcs,
        arc_count,
        device_mean_anomaly_rates,
        device_approach_count_sort_keys,
        (unsigned long long*)(device_approach_total_storage + arc_count));

    // 2. Radix sorts arcs by approach count to homogenize warp loop iterations.
    // Grouping arcs with comparable cycle counts ensures warps complete iterations synchronously
    // without execution lanes idling while waiting for longer arcs in the same warp.
    initialize_k3_arc_indices<<<count_kernel_block_count, K3_COUNT_THREADS_PER_BLOCK>>>(
        device_arc_indices_in,
        arc_count);
    cub::DeviceRadixSort::SortPairs(
        device_radix_sort_scratch,
        radix_sort_scratch_bytes,
        device_approach_count_sort_keys,
        device_approach_count_sort_keys_out,
        device_arc_indices_in,
        device_arc_indices_out,
        arc_count,
        0,
        K3_APPROACH_COUNT_KEY_BITS);
    int* device_sorted_arc_indices = device_arc_indices_out;

    // 3. Evaluates per-arc kinematic confirmation across a grid-stride loop using sorted arc IDs.
    long long requested_confirm_block_count = (arc_count + K3_CONFIRM_THREADS_PER_BLOCK - 1) / K3_CONFIRM_THREADS_PER_BLOCK;
    int confirm_block_count = (int)(requested_confirm_block_count < K3_CONFIRM_GRID_BLOCK_LIMIT
        ? requested_confirm_block_count : K3_CONFIRM_GRID_BLOCK_LIMIT);
    confirm_k3_arc_approaches<<<confirm_block_count, K3_CONFIRM_THREADS_PER_BLOCK>>>(
        device_arcs,
        device_sorted_arc_indices,
        arc_count,
        device_screening_objects,
        active_k3_harmonic_corrections(),
        active_k3_confirmation_object_table(),
        screening_radius_km,
        horizon_minutes,
        device_confirmed_approaches,
        device_confirmed_approach_count,
        confirmed_approach_capacity);
}

}  // namespace screening
