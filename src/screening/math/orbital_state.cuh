// ============================================================================
// K3 Analytical Orbital Kinematics and State Evaluation
// ============================================================================

#pragma once

#include "../types/screening_object.h"
#include "angle.cuh"

namespace screening {

// ============================================================================
// Reduced Mean Anomaly Evaluation
// ============================================================================
// Evaluates reduced mean anomaly via double-single arithmetic to preserve
// low-order phase bits during whole-revolution reduction.
__device__ __forceinline__ float evaluate_reduced_mean_anomaly(
    float initial_mean_anomaly_high_radians,
    float initial_mean_anomaly_low_radians,
    float mean_anomaly_rate_high_rad_per_min,
    float mean_anomaly_rate_low_rad_per_min,
    float half_mean_anomaly_acceleration,
    float cubic_phase_coefficient,
    float cubic_endpoint_slope,
    float quartic_phase_coefficient,
    float quartic_endpoint_slope,
    float quintic_phase_coefficient,
    float quintic_endpoint_slope,
    float time_minutes) {
    float motion_phase_high;
    float motion_phase_low;
    double_single_multiply(mean_anomaly_rate_high_rad_per_min, time_minutes, motion_phase_high, motion_phase_low);

    // Accumulates the secular rate and the phase polynomials into the low limb.
    motion_phase_low += mean_anomaly_rate_low_rad_per_min * time_minutes;
    motion_phase_low = __fmaf_rn(
        half_mean_anomaly_acceleration * time_minutes,
        time_minutes,
        motion_phase_low);
    motion_phase_low = __fmaf_rn(
        __fmaf_rn(cubic_phase_coefficient * time_minutes, time_minutes, -cubic_endpoint_slope),
        time_minutes,
        motion_phase_low);

    // Endpoint-preserving fourth- and fifth-order drag terms: c4*(t^4 - H^3*t) and c5*(t^5 - H^4*t).
    // Two explicit FMAs each. Both forms vanish at t=0 and t=H, which is what keeps the endpoint
    // rate fit intact when they are added on top of it.
    {
        const float time_squared = time_minutes * time_minutes;
        motion_phase_low = __fmaf_rn(
            __fmaf_rn(quartic_phase_coefficient * time_squared, time_minutes, -quartic_endpoint_slope),
            time_minutes,
            motion_phase_low);
        motion_phase_low = __fmaf_rn(
            __fmaf_rn(quintic_phase_coefficient * time_squared, time_squared, -quintic_endpoint_slope),
            time_minutes,
            motion_phase_low);
    }

    // Adds initial mean anomaly limbs to form the unreduced phase.
    float phase_high;
    float phase_low;
    double_single_add(
        motion_phase_high,
        motion_phase_low,
        initial_mean_anomaly_high_radians,
        initial_mean_anomaly_low_radians,
        phase_high,
        phase_low);

    // Subtracts whole revolutions. 2*pi is not representable in FP32, so subtracting a rounded
    // 2*pi once per revolution would leave an error that grows with the revolution count; over a
    // full horizon that reaches thousands of revolutions and would swamp the phase. Splitting it
    // into high and low limbs and subtracting both keeps the reduction exact to FP32.
    const float two_pi_high = 6.2831855f;
    const float two_pi_low = -1.7484555e-7f;
    const float inverse_two_pi = 0.15915494f;
    float nearest_revolution = rintf(phase_high * inverse_two_pi);
    float revolution_phase_high;
    float revolution_phase_low;
    double_single_multiply(nearest_revolution, two_pi_high, revolution_phase_high, revolution_phase_low);
    revolution_phase_low += nearest_revolution * two_pi_low;

    float reduced_phase_high;
    float reduced_phase_low;
    double_single_add(
        phase_high,
        phase_low,
        -revolution_phase_high,
        -revolution_phase_low,
        reduced_phase_high,
        reduced_phase_low);

    // Only the high limb is returned. The low limb still had to be carried, because the two-sum
    // above is what folds it into the high limb; dropping it earlier would lose the correction
    // rather than defer it. What the caller does with the result is __sincosf, which takes FP32.
    return reduced_phase_high;
}


// ============================================================================
// Complete 3D Orbital State Evaluation (Position, Velocity, Acceleration)
// ============================================================================
// Evaluates one object's modeled inertial position, velocity, and acceleration at time_minutes.
// Forms the complete analytical kinematic state used by K3 parabolic and harmonic refinement.
__device__ __forceinline__ void evaluate_orbital_state(
    const K2ScreeningObject& screening_object,
    const K3ConfirmationObject& confirmation_object,
    const K3HarmonicCorrections& harmonic_corrections,
    float horizon_cubed_fp32,
    float horizon_fourth_fp32,
    float time_minutes,
    float position_km[3],
    float velocity_km_per_min[3],
    float acceleration_km_per_min2[3]) {
    // Orbital frame angles: argument of perigee omega(t) and RAAN Omega(t). The RAAN term
    // carries secular precession plus quadratic endpoint-preserving curvature.
    float sin_argument_of_perigee;
    float cos_argument_of_perigee;
    __sincosf(
        confirmation_object.initial_argument_of_perigee_radians + screening_object.argument_of_perigee_rate_rad_per_min * time_minutes,
        &sin_argument_of_perigee,
        &cos_argument_of_perigee);

    float sin_ascending_node;
    float cos_ascending_node;
    __sincosf(
        confirmation_object.initial_raan_radians + screening_object.nodal_precession_rate_rad_per_min * time_minutes
        + (confirmation_object.raan_quadratic_coefficient_rad_per_min2 * time_minutes - confirmation_object.raan_endpoint_slope_rad_per_min) * time_minutes,
        &sin_ascending_node,
        &cos_ascending_node);

    // Linearized inclination expansion about horizon midpoint (H/2), evaluated via two explicit FMAs.
    const float inclination_delta = __fmaf_rn(
        confirmation_object.inclination_rate_rad_per_min,
        time_minutes,
        -confirmation_object.midpoint_inclination_offset_radians);
    const float cos_inclination = confirmation_object.cos_inclination - confirmation_object.sin_inclination * inclination_delta;
    const float sin_inclination = confirmation_object.sin_inclination + confirmation_object.cos_inclination * inclination_delta;

    // Reduced mean anomaly evaluated via double-single arithmetic including drag polynomial terms.
    const float mean_anomaly = evaluate_reduced_mean_anomaly(
        screening_object.initial_mean_anomaly_high_radians,
        screening_object.initial_mean_anomaly_low_radians,
        screening_object.mean_anomaly_rate_high_rad_per_min,
        screening_object.mean_anomaly_rate_low_rad_per_min,
        screening_object.half_mean_anomaly_acceleration_rad_per_min2,
        screening_object.cubic_phase_coefficient_rad_per_min3,
        confirmation_object.cubic_endpoint_cancellation_rad_per_min,
        screening_object.quartic_phase_coefficient_rad_per_min4,
        screening_object.quartic_phase_coefficient_rad_per_min4 * horizon_cubed_fp32,
        screening_object.quintic_phase_coefficient_rad_per_min5,
        screening_object.quintic_phase_coefficient_rad_per_min5 * horizon_fourth_fp32,
        time_minutes);

    float sin_mean_anomaly;
    float cos_mean_anomaly;
    __sincosf(mean_anomaly, &sin_mean_anomaly, &cos_mean_anomaly);

    // Perifocal basis vectors: P (primary axis towards perigee) and Q (secondary in-plane axis).
    const float primary_axis[3] = {
        cos_ascending_node * cos_argument_of_perigee - sin_ascending_node * sin_argument_of_perigee * cos_inclination,
        sin_ascending_node * cos_argument_of_perigee + cos_ascending_node * sin_argument_of_perigee * cos_inclination,
        sin_argument_of_perigee * sin_inclination
    };
    const float secondary_axis[3] = {
        -cos_ascending_node * sin_argument_of_perigee - sin_ascending_node * cos_argument_of_perigee * cos_inclination,
        -sin_ascending_node * sin_argument_of_perigee + cos_ascending_node * cos_argument_of_perigee * cos_inclination,
        cos_argument_of_perigee * sin_inclination
    };

    // In-plane fundamental harmonic (k=0 and k=1) coordinates and derivatives with respect to mean anomaly:
    // p_x = x0 + Xc*cos(M) + Xs*sin(M),  p_y = y0 + Yc*cos(M) + Ys*sin(M).
    // First derivative:  dp/dM = Xs*cos(M) - Xc*sin(M).
    // Second derivative: d2p/dM2 = -(Xc*cos(M) + Xs*sin(M)) = -(p - p0).
    float orbital_plane_position_x = screening_object.perifocal_offset_x_km
        + confirmation_object.x_cosine_harmonic_km * cos_mean_anomaly
        + confirmation_object.x_sine_harmonic_km * sin_mean_anomaly;
    float orbital_plane_position_y = screening_object.perifocal_offset_y_km
        + confirmation_object.y_cosine_harmonic_km * cos_mean_anomaly
        + confirmation_object.y_sine_harmonic_km * sin_mean_anomaly;
    float orbital_plane_derivative_wrt_mean_anomaly_x = confirmation_object.x_sine_harmonic_km * cos_mean_anomaly
        - confirmation_object.x_cosine_harmonic_km * sin_mean_anomaly;
    float orbital_plane_derivative_wrt_mean_anomaly_y = confirmation_object.y_sine_harmonic_km * cos_mean_anomaly
        - confirmation_object.y_cosine_harmonic_km * sin_mean_anomaly;
    float orbital_plane_negative_second_derivative_x = confirmation_object.x_cosine_harmonic_km * cos_mean_anomaly
        + confirmation_object.x_sine_harmonic_km * sin_mean_anomaly;
    float orbital_plane_negative_second_derivative_y = confirmation_object.y_cosine_harmonic_km * cos_mean_anomaly
        + confirmation_object.y_sine_harmonic_km * sin_mean_anomaly;

    // Evaluates second harmonic (k=2) via double-angle trigonometric identities without extra sincos calls.
    const float cos_double_mean_anomaly = cos_mean_anomaly * cos_mean_anomaly - sin_mean_anomaly * sin_mean_anomaly;
    const float sin_double_mean_anomaly = 2.0f * sin_mean_anomaly * cos_mean_anomaly;
    float x_cos_second_harmonic = harmonic_corrections.x_cosine_second_harmonic_km;
    float x_sin_second_harmonic = harmonic_corrections.x_sine_second_harmonic_km;
    float y_cos_second_harmonic = harmonic_corrections.y_cosine_second_harmonic_km;
    float y_sin_second_harmonic = harmonic_corrections.y_sine_second_harmonic_km;

    // Folds the J3 long-period eccentricity drift delta_e(t) = (R(omega_dot*t) - I)*j into the
    // k=0 and k=2 harmonic slots.
    {
        const float j3_sine_projection = sin_argument_of_perigee * harmonic_corrections.j3_cos_initial_argument_km
            - cos_argument_of_perigee * harmonic_corrections.j3_sin_initial_argument_km;
        const float j3_cosine_projection = harmonic_corrections.j3_amplitude_km
            - (cos_argument_of_perigee * harmonic_corrections.j3_cos_initial_argument_km
               + sin_argument_of_perigee * harmonic_corrections.j3_sin_initial_argument_km);
        const float j3_x_correction = j3_sine_projection * cos_argument_of_perigee
            + j3_cosine_projection * sin_argument_of_perigee;
        const float j3_y_correction = j3_sine_projection * sin_argument_of_perigee
            - j3_cosine_projection * cos_argument_of_perigee;

        // Projecting the drifting eccentricity vector onto the perifocal axes gives a product of
        // two sinusoids in the mean anomaly, and the product-to-sum expansion lands entirely in
        // the k=0 offset and the k=2 harmonic, both of which already exist. The 3/2 and 1/2
        // weights are that expansion's coefficients. confirm_k3_arc_approaches in
        // src/screening/stages/k3_confirm.cu
        // applies the same expansion inline.
        orbital_plane_position_x += -1.5f * j3_x_correction;
        orbital_plane_position_y += 1.5f * j3_y_correction;
        x_cos_second_harmonic += 0.5f * j3_x_correction;
        x_sin_second_harmonic -= 0.5f * j3_y_correction;
        y_cos_second_harmonic += 0.5f * j3_y_correction;
        y_sin_second_harmonic += 0.5f * j3_x_correction;
    }

    // Accumulates the combined k=2 harmonic and J3 drift contributions, scaled by 2 for the
    // first derivative and 4 for the second.
    orbital_plane_position_x += x_cos_second_harmonic * cos_double_mean_anomaly + x_sin_second_harmonic * sin_double_mean_anomaly;
    orbital_plane_position_y += y_cos_second_harmonic * cos_double_mean_anomaly + y_sin_second_harmonic * sin_double_mean_anomaly;
    orbital_plane_derivative_wrt_mean_anomaly_x += 2.0f * (x_sin_second_harmonic * cos_double_mean_anomaly - x_cos_second_harmonic * sin_double_mean_anomaly);
    orbital_plane_derivative_wrt_mean_anomaly_y += 2.0f * (y_sin_second_harmonic * cos_double_mean_anomaly - y_cos_second_harmonic * sin_double_mean_anomaly);
    orbital_plane_negative_second_derivative_x += 4.0f * (x_cos_second_harmonic * cos_double_mean_anomaly + x_sin_second_harmonic * sin_double_mean_anomaly);
    orbital_plane_negative_second_derivative_y += 4.0f * (y_cos_second_harmonic * cos_double_mean_anomaly + y_sin_second_harmonic * sin_double_mean_anomaly);

    // Instantaneous dM/dt: the secular rate plus the time derivative of each drag term. The
    // velocity and acceleration below are chain-rule products with this rate, so it has to be
    // the instantaneous value and not the mean one.
    const float time_squared_for_rate = time_minutes * time_minutes;
    const float mean_anomaly_rate = (float)confirmation_object.mean_anomaly_rate_rad_per_min
        + 2.0f * screening_object.half_mean_anomaly_acceleration_rad_per_min2 * time_minutes
        + (3.0f * screening_object.cubic_phase_coefficient_rad_per_min3 * time_squared_for_rate - confirmation_object.cubic_endpoint_cancellation_rad_per_min)
        + (4.0f * screening_object.quartic_phase_coefficient_rad_per_min4 * time_squared_for_rate * time_minutes - screening_object.quartic_phase_coefficient_rad_per_min4 * horizon_cubed_fp32)
        + (5.0f * screening_object.quintic_phase_coefficient_rad_per_min5 * time_squared_for_rate * time_squared_for_rate - screening_object.quintic_phase_coefficient_rad_per_min5 * horizon_fourth_fp32);
    const float mean_anomaly_rate_squared = mean_anomaly_rate * mean_anomaly_rate;

    // Out-of-plane J2 short-period wave at one cycle per revolution: z(u) = -A * sin(u), with
    // u = omega + M the argument of latitude and A the object's out_of_plane_amplitude_km.
    // Formed by angle-sum identities from the perigee and mean anomaly sines and cosines already
    // computed above, so no further sincos call is needed.
    const float sin_argument_of_latitude = sin_argument_of_perigee * cos_mean_anomaly + cos_argument_of_perigee * sin_mean_anomaly;
    const float cos_argument_of_latitude = cos_argument_of_perigee * cos_mean_anomaly - sin_argument_of_perigee * sin_mean_anomaly;
    const float out_of_plane_position = -confirmation_object.out_of_plane_amplitude_km * sin_argument_of_latitude;
    const float out_of_plane_derivative_wrt_mean_anomaly = -confirmation_object.out_of_plane_amplitude_km * cos_argument_of_latitude;
    const float normal_axis[3] = {
        sin_ascending_node * sin_inclination,
        -cos_ascending_node * sin_inclination,
        cos_inclination
    };

    // Synthesizes 3D Cartesian position, velocity, and acceleration vectors in TEME:
    // r = p_x * P + p_y * Q + z * W
    // v = (dM/dt) * (dp_x/dM * P + dp_y/dM * Q + dz/dM * W)
    // a = -(dM/dt)^2 * (d2p_x/dM2 * P + d2p_y/dM2 * Q + z * W)
    #pragma unroll
    for (int component = 0; component < 3; ++component) {
        position_km[component] = orbital_plane_position_x * primary_axis[component]
            + orbital_plane_position_y * secondary_axis[component]
            + out_of_plane_position * normal_axis[component];
        velocity_km_per_min[component] = mean_anomaly_rate * (
            orbital_plane_derivative_wrt_mean_anomaly_x * primary_axis[component]
            + orbital_plane_derivative_wrt_mean_anomaly_y * secondary_axis[component]
            + out_of_plane_derivative_wrt_mean_anomaly * normal_axis[component]);
        acceleration_km_per_min2[component] = -mean_anomaly_rate_squared * (
            orbital_plane_negative_second_derivative_x * primary_axis[component]
            + orbital_plane_negative_second_derivative_y * secondary_axis[component]
            + out_of_plane_position * normal_axis[component]);
    }
}

}  // namespace screening
