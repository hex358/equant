// ============================================================================
// Angle Math and Orbital Trigonometry Primitives
// ============================================================================

#pragma once

#include <cmath>

#include "../types/constants.h"
#include "double_single.cuh"

namespace screening {

// ============================================================================
// Vector Primitives
// ============================================================================

// Computes the 3D Cartesian dot product of two 3-element vectors.
HD inline float dot_product_3d(const float left_vector[3], const float right_vector[3]) {
    return left_vector[0] * right_vector[0] + left_vector[1] * right_vector[1] + left_vector[2] * right_vector[2];
}

// ============================================================================
// Angle Wrapping Helpers
// ============================================================================

// Wraps an angle in radians to the interval [0, 2*pi).
HD inline double wrap_radians_zero_to_two_pi(double angle_radians) {
    angle_radians = fmod(angle_radians, TWO_PI);
    if (angle_radians < 0.0) angle_radians += TWO_PI;
    return angle_radians;
}

// Wraps an angle difference in radians to the interval (-pi, pi].
HD inline double wrap_radians_minus_pi_to_pi(double angle_difference_radians) {
    angle_difference_radians = fmod(angle_difference_radians, TWO_PI);
    if (angle_difference_radians > PI) angle_difference_radians -= TWO_PI;
    if (angle_difference_radians <= -PI) angle_difference_radians += TWO_PI;
    return angle_difference_radians;
}

// ============================================================================
// Kepler Equation of Center
// ============================================================================

// Evaluates the equation of center, nu - M, for eccentricity e at mean anomaly M.
// Solves Kepler's equation M = E - e*sin(E) for the eccentric anomaly E with eight fixed
// Newton-Raphson iterations, then forms the true anomaly nu = 2*atan2(...). The count is fixed
// rather than tested for convergence so every lane runs the same trip count. Only objects that
// stayed in harmonic screening reach this path, so e is below the routing threshold of 0.5,
// where Newton from E = M converges quadratically and eight steps are well past enough.
// Used during frame re-anchoring, converting the true argument of latitude to the mean one.
HD inline double equation_of_center_radians(double mean_anomaly_radians, double eccentricity) {
    double eccentric_anomaly_radians = mean_anomaly_radians;
    for (int iteration = 0; iteration < 8; ++iteration) {
        const double denominator = 1.0 - eccentricity * cos(eccentric_anomaly_radians);
        // The derivative 1 - e*cos(E) approaches zero only as e approaches 1 with E near zero,
        // which is perigee of a near-parabolic orbit. Bailing out there leaves the current
        // estimate in place rather than dividing by it. Objects that eccentric are routed out of
        // screening before this point, so the guard is a safety net, not a working path.
        if (fabs(denominator) < 1e-12) break;
        eccentric_anomaly_radians -=
            (eccentric_anomaly_radians
             - eccentricity * sin(eccentric_anomaly_radians)
             - mean_anomaly_radians) / denominator;
    }
    const double true_anomaly_radians =
        2.0 * atan2(sqrt(1.0 + eccentricity) * sin(0.5 * eccentric_anomaly_radians),
                    sqrt(1.0 - eccentricity) * cos(0.5 * eccentric_anomaly_radians));
    return wrap_radians_minus_pi_to_pi(true_anomaly_radians - mean_anomaly_radians);
}

// ============================================================================
// Trigonometric Evaluation on Turn Intervals
// ============================================================================

// Evaluates cos(2*pi * turns) with FP64 range reduction and hardware FP32 cosine.
// Range-reducing the turn count in FP64 to (-0.5, 0.5] turns prevents catastrophic
// precision loss when the cumulative phase is large, after which the hardware FP32
// cosine unit evaluates the reduced angle at full throughput.
HD inline double cosine_of_turns_mixed_precision(double angle_turns) {
    double reduced_turns = angle_turns - floor(angle_turns + 0.5);
    float angle_radians = (float)(reduced_turns * TWO_PI);
#ifdef __CUDA_ARCH__
    return (double)__cosf(angle_radians);
#else
    return (double)cosf(angle_radians);
#endif
}

// Evaluates cos(2*pi * turns) in FP32 for arguments with bounded or pre-reduced turn intervals.
HD inline float cosine_of_turns_float(float angle_turns) {
    float reduced_turns = angle_turns - floorf(angle_turns + 0.5f);
    float angle_radians = reduced_turns * (float)TWO_PI;
#ifdef __CUDA_ARCH__
    return __cosf(angle_radians);
#else
    return cosf(angle_radians);
#endif
}

// ============================================================================
// Scaled Cosine Bounding over Time and Turn Intervals
// ============================================================================

// Closed-form maximum of amplitude * cos(rate*t + phase) for t in [0, horizon_minutes].
// If an integer turn count falls within the phase span [phi / (2*pi), (rate*H + phi) / (2*pi)],
// the cosine peak (+1) is achieved inside the interval and the function returns the full
// amplitude. Otherwise, the maximum is strictly attained at one of the two window endpoints.
// A rate below 1e-30 rad/min is treated as static across the horizon.
HD inline double maximum_scaled_cosine_over_minutes(
    double cosine_amplitude,
    double rate_radians_per_minute,
    double phase_radians,
    double horizon_minutes) {
    if (cosine_amplitude <= 0.0) return 0.0;
    if (rate_radians_per_minute < 0.0) {
        rate_radians_per_minute = -rate_radians_per_minute;
        phase_radians = -phase_radians;
    }
    const double phase_turns = phase_radians * INV_TWO_PI;
    if (rate_radians_per_minute < 1e-30) {
        return cosine_amplitude * cosine_of_turns_mixed_precision(phase_turns);
    }
    const double end_turns = (rate_radians_per_minute * horizon_minutes + phase_radians) * INV_TWO_PI;
    if (ceil(phase_turns) <= floor(end_turns)) return cosine_amplitude;
    const double start_cosine = cosine_of_turns_mixed_precision(phase_turns);
    const double end_cosine = cosine_of_turns_mixed_precision(end_turns);
    return cosine_amplitude * (start_cosine > end_cosine ? start_cosine : end_cosine);
}

// FP32 closed-form maximum of amplitude * cos(phase) over a turn interval.
// The integer containment check is conservatively widened by peak_interval_epsilon_turns
// (1e-4 turns) so floating-point rounding near turn boundaries never excludes a valid
// peak, preserving the necessary-condition guarantee of the screening filter.
HD inline float maximum_scaled_cosine_over_turn_interval(
    float cosine_amplitude,
    float phase_interval_turns,
    float initial_phase_turns) {
    // Reflects a backwards interval to a forwards one. Cosine is even, so negating both the span
    // and the starting phase traverses the same set of angles, and the containment test below
    // then only has to handle an increasing interval.
    float interval_direction = copysignf(1.0f, phase_interval_turns);
    phase_interval_turns *= interval_direction;
    initial_phase_turns *= interval_direction;

    const float end_turns = phase_interval_turns + initial_phase_turns;
    const float peak_interval_epsilon_turns = 1e-4f;

    float start_cosine = cosine_of_turns_float(initial_phase_turns);
    float end_cosine = cosine_of_turns_float(end_turns);
    bool contains_cosine_peak =
        floorf(end_turns + peak_interval_epsilon_turns)
        >= ceilf(initial_phase_turns - peak_interval_epsilon_turns);

    return cosine_amplitude * (contains_cosine_peak ? 1.0f : fmaxf(start_cosine, end_cosine));
}

}  // namespace screening
