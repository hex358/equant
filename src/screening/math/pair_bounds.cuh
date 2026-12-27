// ============================================================================
// K1 Pair Bounds and Harmonic Filter Screening
// ============================================================================

#pragma once

#include "../types/constants.h"
#include "angle.cuh"

namespace screening {

// Objects per K1 tile. One warp wide, so a tile row is loaded by a single warp with each lane
// taking one object, and the ballots that compact survivors cover exactly one tile row.
constexpr int K1_TILE_SIZE = 32;

// ============================================================================
// K1 Shared Object Tile
// ============================================================================
// One K1 tile in shared memory, stored as parallel arrays rather than an array of structs: the
// tile is loaded cooperatively once per tile pair and then read many times, so the layout is
// chosen so that consecutive lanes touch consecutive addresses. The two rate fields use FP64;
// the remaining fields use FP32.
struct K1SharedObjectTile {
    double argument_latitude_rate_rad_per_min[K1_TILE_SIZE];
    float nodal_precession_rate_rad_per_min[K1_TILE_SIZE];
    float initial_raan_radians[K1_TILE_SIZE];
    float minimum_radius_km[K1_TILE_SIZE];
    float maximum_radius_km[K1_TILE_SIZE];
    float mean_anomaly_acceleration_rad_per_min2[K1_TILE_SIZE];
    float mean_anomaly_cubic_coefficient_rad_per_min3[K1_TILE_SIZE];
    float mean_anomaly_quartic_coefficient_rad_per_min4[K1_TILE_SIZE];
    float mean_anomaly_quintic_coefficient_rad_per_min5[K1_TILE_SIZE];
    float harmonic_amplitude_sum_km[K1_TILE_SIZE];
    float prograde_amplitude_km[K1_TILE_SIZE];
    float retrograde_amplitude_km[K1_TILE_SIZE];
    float inclination_amplitude_km[K1_TILE_SIZE];
    // Phase of the object's dominant k=1 prograde harmonic, atan2 of that Fourier coefficient,
    // built in prepare_k1_object_bounds (src/screening/stages/k1_prune.cu). Only its difference
    // between two objects is used, as the starting phase of the three tracked cosine modes below.
    float dominant_phase_radians[K1_TILE_SIZE];
    float sine_inclination[K1_TILE_SIZE];
    float residual_radius_km[K1_TILE_SIZE];
    float annulus_lower_bound_km[K1_TILE_SIZE];
    float annulus_upper_bound_km[K1_TILE_SIZE];
    int emitted_object_id[K1_TILE_SIZE];
};

// ============================================================================
// Widened Phase Interval Cosine Bounding
// ============================================================================
// Evaluates the maximum cosine contribution A*cos(phi) over a phase interval
// widened on both sides by the nonlinear drag phase excursion.
__device__ __forceinline__ float maximum_cosine_over_widened_phase_interval(
    float amplitude_km2,
    float linear_phase_span_turns,
    float initial_phase_turns,
    float phase_window_radius_turns) {
    const float interval_start_turns = fminf(0.0f, linear_phase_span_turns) - phase_window_radius_turns;
    const float interval_end_turns = fmaxf(0.0f, linear_phase_span_turns) + phase_window_radius_turns;
    return maximum_scaled_cosine_over_turn_interval(
        amplitude_km2,
        interval_end_turns - interval_start_turns,
        initial_phase_turns + interval_start_turns);
}

// ============================================================================
// K1 Pair Survival Test
// ============================================================================
// Evaluates the K1 pair screening lower bound. Combines radial annulus separation
// with a 3-mode harmonic phase-alignment test to prune non-conjunction pairs in closed form.
__device__ __forceinline__ bool pair_survives_k1_bound(
    const K1SharedObjectTile& tile_a,
    const K1SharedObjectTile& tile_b,
    int tile_index_a,
    int tile_index_b,
    float horizon_turns,
    float screening_radius_km,
    float horizon_squared_turns,
    float horizon_cubed_turns,
    float horizon_fourth_turns,
    float horizon_fifth_turns) {
    double relative_argument_latitude_rate_rad_per_min =
        tile_a.argument_latitude_rate_rad_per_min[tile_index_a]
        - tile_b.argument_latitude_rate_rad_per_min[tile_index_b];
    float relative_argument_latitude_turns = (float)(relative_argument_latitude_rate_rad_per_min) * horizon_turns;
    float relative_nodal_precession_turns = (
        tile_a.nodal_precession_rate_rad_per_min[tile_index_a]
        - tile_b.nodal_precession_rate_rad_per_min[tile_index_b]) * horizon_turns;

    // Widens the linear phase interval by the maximum possible nonlinear excursion
    // from quadratic (Mddot), cubic (c3), quartic (c4), and quintic (c5) drag terms.
    // This encloses the full continuous phase trajectory without taking time steps.
    const float nonlinear_phase_window_turns =
        fabsf(0.5f * (tile_a.mean_anomaly_acceleration_rad_per_min2[tile_index_a]
                    - tile_b.mean_anomaly_acceleration_rad_per_min2[tile_index_b])
                    * horizon_squared_turns)
        + fabsf((tile_a.mean_anomaly_cubic_coefficient_rad_per_min3[tile_index_a]
               - tile_b.mean_anomaly_cubic_coefficient_rad_per_min3[tile_index_b])
               * horizon_cubed_turns) * K1_CUBIC_PHASE_WINDOW_FACTOR
        + fabsf((tile_a.mean_anomaly_quartic_coefficient_rad_per_min4[tile_index_a]
               - tile_b.mean_anomaly_quartic_coefficient_rad_per_min4[tile_index_b])
               * horizon_fourth_turns) * K1_QUARTIC_PHASE_WINDOW_FACTOR
        + fabsf((tile_a.mean_anomaly_quintic_coefficient_rad_per_min5[tile_index_a]
               - tile_b.mean_anomaly_quintic_coefficient_rad_per_min5[tile_index_b])
               * horizon_fifth_turns) * K1_QUINTIC_PHASE_WINDOW_FACTOR;

    float relative_dominant_phase_radians = tile_a.dominant_phase_radians[tile_index_a] - tile_b.dominant_phase_radians[tile_index_b];
    float relative_raan_radians = tile_a.initial_raan_radians[tile_index_a] - tile_b.initial_raan_radians[tile_index_b];
    const float inverse_two_pi_float = (float)INV_TWO_PI;
    float prograde_phase_turns = (relative_dominant_phase_radians + relative_raan_radians) * inverse_two_pi_float;
    float retrograde_phase_turns = (relative_dominant_phase_radians - relative_raan_radians) * inverse_two_pi_float;
    float inclination_phase_turns = relative_dominant_phase_radians * inverse_two_pi_float;

    // An upper bound on r_a . r_b over the horizon, without propagating either orbit. Each
    // position is a sum of circular harmonics, so the dot product is a sum of cosine terms, one
    // per pair of harmonics.
    //
    // The base term below assumes every such pair is perfectly aligned at once: summing the
    // amplitudes first and multiplying gives the product of the two sums, with the
    // (1 + sin i_a * sin i_b) factor covering the out-of-plane part. That is a true bound but a
    // loose one. Three modes carry most of the magnitude and have phases this stage can track,
    // so each is subtracted back out of the worst case and re-added at its actual maximum over
    // the phase interval the horizon allows:
    //   prograde-prograde      at Delta(omega_u) + Delta(Omega_dot)
    //   retrograde-retrograde  at Delta(omega_u) - Delta(Omega_dot)
    //   cross-inclination      at Delta(omega_u)
    // Replacing a worst case by a true maximum can only lower the result, so it stays a bound.
    //
    // The phase variables above are per-object dominant-harmonic phase and RAAN differences in
    // turns, built in prepare_k1_object_bounds (src/screening/stages/k1_prune.cu).
    float sine_inclination_product = tile_a.sine_inclination[tile_index_a] * tile_b.sine_inclination[tile_index_b];
    float prograde_amplitude_product = tile_a.prograde_amplitude_km[tile_index_a] * tile_b.prograde_amplitude_km[tile_index_b];
    float retrograde_amplitude_product = tile_a.retrograde_amplitude_km[tile_index_a] * tile_b.retrograde_amplitude_km[tile_index_b];
    float inclination_amplitude_product = tile_a.inclination_amplitude_km[tile_index_a] * tile_b.inclination_amplitude_km[tile_index_b];
    float maximum_dot_product =
        2.0f * (1.0f + sine_inclination_product)
        * tile_a.harmonic_amplitude_sum_km[tile_index_a]
        * tile_b.harmonic_amplitude_sum_km[tile_index_b]
        - (2.0f * prograde_amplitude_product
           + 2.0f * retrograde_amplitude_product
           + inclination_amplitude_product);

    maximum_dot_product += maximum_cosine_over_widened_phase_interval(
        2.0f * prograde_amplitude_product,
        relative_argument_latitude_turns + relative_nodal_precession_turns,
        prograde_phase_turns,
        nonlinear_phase_window_turns);
    maximum_dot_product += maximum_cosine_over_widened_phase_interval(
        2.0f * retrograde_amplitude_product,
        relative_argument_latitude_turns - relative_nodal_precession_turns,
        retrograde_phase_turns,
        nonlinear_phase_window_turns);
    maximum_dot_product += maximum_cosine_over_widened_phase_interval(
        inclination_amplitude_product,
        relative_argument_latitude_turns,
        inclination_phase_turns,
        nonlinear_phase_window_turns);

    float dot_product_ceiling = 2.0f * tile_a.maximum_radius_km[tile_index_a] * tile_b.maximum_radius_km[tile_index_b];
    if (maximum_dot_product > dot_product_ceiling) {
        maximum_dot_product = dot_product_ceiling;
    }

    // Accumulates the squared separation lower bound r_minA^2 + r_minB^2 - 2 * max(r_A . r_B)
    // using double-single arithmetic to prevent loss of precision when subtracting large
    // nearly-equal squared geocentric distances.
    float radius_a_squared_hi;
    float radius_a_squared_lo;
    float radius_b_squared_hi;
    float radius_b_squared_lo;
    float squared_radius_sum_hi;
    float squared_radius_sum_lo;
    double_single_multiply(
        tile_a.minimum_radius_km[tile_index_a],
        tile_a.minimum_radius_km[tile_index_a],
        radius_a_squared_hi,
        radius_a_squared_lo);
    double_single_multiply(
        tile_b.minimum_radius_km[tile_index_b],
        tile_b.minimum_radius_km[tile_index_b],
        radius_b_squared_hi,
        radius_b_squared_lo);
    double_single_add(
        radius_a_squared_hi,
        radius_a_squared_lo,
        radius_b_squared_hi,
        radius_b_squared_lo,
        squared_radius_sum_hi,
        squared_radius_sum_lo);

    float harmonic_distance_squared_hi;
    float harmonic_distance_squared_lo;
    double_single_add(
        squared_radius_sum_hi,
        squared_radius_sum_lo,
        -maximum_dot_product,
        0.0f,
        harmonic_distance_squared_hi,
        harmonic_distance_squared_lo);
    float harmonic_distance_squared_km2 = harmonic_distance_squared_hi + harmonic_distance_squared_lo;

    // Intersects the harmonic phase bound with the radial annulus overlap bound.
    float permitted_distance_km =
        screening_radius_km
        + tile_a.residual_radius_km[tile_index_a]
        + tile_b.residual_radius_km[tile_index_b];
    float permitted_distance_squared_km2 = permitted_distance_km * permitted_distance_km;
    float radial_gap_km = fmaxf(
        fmaxf(
            tile_a.minimum_radius_km[tile_index_a] - tile_b.maximum_radius_km[tile_index_b],
            tile_b.minimum_radius_km[tile_index_b] - tile_a.maximum_radius_km[tile_index_a]),
        0.0f);
    float annulus_distance_squared_km2 = radial_gap_km * radial_gap_km;

    float distance_lower_bound_squared_km2 = (harmonic_distance_squared_km2 > annulus_distance_squared_km2)
        ? harmonic_distance_squared_km2 : annulus_distance_squared_km2;
    return distance_lower_bound_squared_km2 <= permitted_distance_squared_km2;
}

}  // namespace screening
