// ============================================================================
// Harmonic Descriptor Generation and SGP4 Classification
// ============================================================================

#pragma once

#include "../types/descriptor.h"
#include "bessel.h"
#include "angle.cuh"

namespace screening {

// ============================================================================
// K0 Descriptor Construction and Classification
// ============================================================================
// Constructs a HarmonicDescriptor from RawInit data and assigns its classification.
//
// RawInit holds singly-averaged mean elements at epoch t0 and effective secular rates.
// Three components of the harmonic model are derived from SGP4's internal parameters:
//
// 1. J3 long-period perturbations, which set the effective eccentricity vector and
//    a J2-secular scaled radius for the ellipse.
// 2. Fundamental and center terms, taken in closed form at low eccentricity to avoid
//    the projection entirely.
// 3. Bessel eccentricity harmonics, projected when the closed-form threshold is exceeded.
//
// The J2 short-period out-of-plane term is modeled; the radial and along-track parts of
// that perturbation stay inside the residual bound.
// Returns the classification; on ROUTE the descriptor is left unfilled.
HD DescriptorClass build_and_classify_k0_descriptor(
    const RawInit& initialization,
    const K0Config& config,
    HarmonicDescriptor& descriptor) {
    // Enforce hard routes: propagation failures or eccentricity exceeding limits.
    if (initialization.initialization_status != 0) {
        return DescriptorClass::ROUTE;
    }

    // Deep space orbits are evaluated based on their residual bounds rather than
    // a rigid classification constraint. Eccentric deep space objects will self-route
    // if the required harmonics exceed K_MAX.
    if (initialization.eccentricity > config.eccentricity_route_threshold) {
        return DescriptorClass::ROUTE;
    }

    // Secular rates in FP64. These multiply the horizon to give phase, so a float here would
    // cost accuracy that grows with the horizon length.
    descriptor.mean_anomaly_rate_rad_per_min = initialization.mean_anomaly_rate_rad_per_min;
    descriptor.mean_anomaly_acceleration_rad_per_min2 = 0.0;
    descriptor.arg_latitude_rate = initialization.mean_anomaly_rate_rad_per_min
                                 + initialization.argument_of_perigee_rate_rad_per_min;
    descriptor.nodal_precession_rate = initialization.raan_rate_rad_per_min;

    // For deep space, the frame follows the osculating plane, which propagate_to_common_epoch
    // re-anchors at the horizon midpoint.
    const bool is_deep_space = (initialization.sgp4_method == 'd');

    // Re-expands the SGP4 drag polynomial about epoch t0. SGP4 forms the anomalies from powers
    // of the time elapsed since the TLE epoch; shifting the origin by
    // minutes_from_tle_epoch_to_common_epoch re-derives the series coefficients in terms of
    // time relative to t0, exactly, through the quintic term.
    const double epoch_offset_minutes = initialization.minutes_from_tle_epoch_to_common_epoch;
    const double epoch_offset_squared_minutes2 = epoch_offset_minutes * epoch_offset_minutes;
    const double epoch_offset_cubed_minutes3 = epoch_offset_squared_minutes2 * epoch_offset_minutes;
    const double quadratic_drag_phase_coefficient = initialization.unkozai_mean_motion_rad_per_min
        * (initialization.sgp4_phase_quadratic_coefficient_per_min2
           + 3.0 * epoch_offset_minutes * initialization.sgp4_phase_cubic_coefficient_per_min3
           + 6.0 * epoch_offset_squared_minutes2 * initialization.sgp4_phase_quartic_coefficient_per_min4
           + 10.0 * epoch_offset_cubed_minutes3 * initialization.sgp4_phase_quintic_coefficient_per_min5);
    const double cubic_drag_phase_coefficient = initialization.unkozai_mean_motion_rad_per_min
        * (initialization.sgp4_phase_cubic_coefficient_per_min3
           + 4.0 * epoch_offset_minutes * initialization.sgp4_phase_quartic_coefficient_per_min4
           + 10.0 * epoch_offset_squared_minutes2 * initialization.sgp4_phase_quintic_coefficient_per_min5);
    const double quartic_drag_phase_coefficient = initialization.unkozai_mean_motion_rad_per_min
        * (initialization.sgp4_phase_quartic_coefficient_per_min4
           + 5.0 * epoch_offset_minutes * initialization.sgp4_phase_quintic_coefficient_per_min5);
    const double quintic_drag_phase_coefficient = initialization.unkozai_mean_motion_rad_per_min
        * initialization.sgp4_phase_quintic_coefficient_per_min5;

    const double cos_inclination = is_deep_space
        ? cos(initialization.midpoint_osculating_inclination_radians)
        : initialization.cos_inclination;
    const double sin_inclination = is_deep_space
        ? sin(initialization.midpoint_osculating_inclination_radians)
        : initialization.sin_inclination;
    const double initial_raan_radians = is_deep_space
        ? initialization.osculating_raan_at_common_epoch_radians
        : initialization.raan_at_common_epoch_radians;

    descriptor.prograde_inclination_factor = (float)(0.5 * (1.0 + cos_inclination));
    descriptor.retrograde_inclination_factor = (float)(0.5 * (1.0 - cos_inclination));
    descriptor.sin_inclination = (float)sin_inclination;

    // J3 long-period perturbation: effective eccentricity vector from SGP4.
    // Coefficients are SGP4's own (near-earth, computed at init); recomputed here
    // from inclination for the mean elements at t0.
    const double j3_eccentricity_y_coefficient = -0.5 * J3OJ2 * sin_inclination;
    // 1.5e-12 limit prevents the J3 longitude singularity for exactly equatorial retrograde
    // orbits (cos i = -1) from dividing by zero, while preserving bounded physics for non-singular orbits.
    const double inclination_denominator = (fabs(1.0 + cos_inclination) > 1.5e-12)
        ? (1.0 + cos_inclination) : 1.5e-12;
    const double j3_mean_longitude_coefficient = -0.25 * J3OJ2 * sin_inclination * (3.0 + 5.0 * cos_inclination) / inclination_denominator;

    const double semi_major_axis_earth_radii = initialization.semi_major_axis_km / R_EARTH_KM;
    const double mean_eccentricity = initialization.eccentricity;
    const double initial_semi_latus_rectum_earth_radii = semi_major_axis_earth_radii * (1.0 - mean_eccentricity * mean_eccentricity);
    const double effective_eccentricity_x = mean_eccentricity * cos(initialization.argument_of_perigee_at_common_epoch_radians);
    const double effective_eccentricity_y = mean_eccentricity * sin(initialization.argument_of_perigee_at_common_epoch_radians)
        + j3_eccentricity_y_coefficient / initial_semi_latus_rectum_earth_radii;
    const double effective_eccentricity = sqrt(effective_eccentricity_x * effective_eccentricity_x + effective_eccentricity_y * effective_eccentricity_y);
    const double effective_argument_of_perigee_radians = atan2(effective_eccentricity_y, effective_eccentricity_x);

    // SGP4's modified Kepler gives u = omega_eff + M_eff exactly, so M_eff = u - omega_eff.
    const double mean_longitude_radians = initialization.mean_anomaly_at_common_epoch_radians
        + initialization.argument_of_perigee_at_common_epoch_radians
        + initialization.raan_at_common_epoch_radians
        + (j3_mean_longitude_coefficient * effective_eccentricity_x) / initial_semi_latus_rectum_earth_radii;
    const double mean_argument_of_latitude_radians = mean_longitude_radians - initialization.raan_at_common_epoch_radians;
    const double effective_mean_anomaly_radians = mean_argument_of_latitude_radians - effective_argument_of_perigee_radians;

    // Shifts the semi-major axis by the mean of the J2 short-period radial oscillation, so the
    // circle the harmonic model draws sits at the orbit's actual average radius rather than at
    // the osculating value. What remains of that oscillation is bounded below as a residual.
    const double effective_eccentricity_squared = effective_eccentricity * effective_eccentricity;
    const double effective_semi_latus_rectum_earth_radii = semi_major_axis_earth_radii * (1.0 - effective_eccentricity_squared);
    const double effective_minor_axis_ratio = sqrt(1.0 - effective_eccentricity_squared);
    const double j2_short_period_scale = 0.5 * J2_WGS72 / (effective_semi_latus_rectum_earth_radii * effective_semi_latus_rectum_earth_radii);
    const double j2_inclination_factor = 3.0 * cos_inclination * cos_inclination - 1.0;
    const double semi_major_axis_scale = 1.0 - 1.5 * j2_short_period_scale * effective_minor_axis_ratio * j2_inclination_factor;
    const double effective_semi_major_axis_km = initialization.semi_major_axis_km * semi_major_axis_scale;

    descriptor.effective_semi_major_axis_km = (float)effective_semi_major_axis_km;
    descriptor.effective_eccentricity = (float)effective_eccentricity;

    // For deep space objects, the argument of latitude must be aligned with the perturbed plane.
    // Computes the true argument of latitude (u_osc) and maps it back to a mean anomaly offset.
    // Evaluating this at the horizon midpoint anchors the position accurately, effectively resolving
    // the equation of center deviation without altering harmonic amplitude characteristics.
    double deep_space_argument_of_latitude_correction_radians = 0.0;
    if (is_deep_space) {
        const double midpoint_time_minutes = 0.5 * config.horizon_minutes;
        const double mean_anomaly_acceleration_rad_per_min2 = 2.0 * quadratic_drag_phase_coefficient;
        const double midpoint_mean_anomaly_radians = effective_mean_anomaly_radians
            + initialization.mean_anomaly_rate_rad_per_min * midpoint_time_minutes
            + 0.5 * mean_anomaly_acceleration_rad_per_min2 * midpoint_time_minutes * midpoint_time_minutes;
        deep_space_argument_of_latitude_correction_radians = wrap_radians_minus_pi_to_pi(
            initialization.osculating_argument_of_latitude_at_common_epoch_radians
            - equation_of_center_radians(midpoint_mean_anomaly_radians, effective_eccentricity)
            - mean_argument_of_latitude_radians);
    }
    descriptor.initial_mean_anomaly = wrap_radians_zero_to_two_pi(effective_mean_anomaly_radians);
    descriptor.initial_arg_perigee = wrap_radians_zero_to_two_pi(effective_argument_of_perigee_radians + deep_space_argument_of_latitude_correction_radians);
    descriptor.initial_raan = wrap_radians_zero_to_two_pi(initial_raan_radians);

    // Harmonic coefficients bucket selection.
    // Closed-form gate: computes the k=2 position amplitude as a*e/sqrt(2).
    // If below tolerance, the fundamental+center closed form suffices (K=1, no
    // projection). Otherwise runs the Bessel projection for the exact bucket.
    const double second_harmonic_amplitude_km = INV_SQRT_2 * effective_semi_major_axis_km * effective_eccentricity;
    for (int harmonic_index = 0; harmonic_index < N_HARM; ++harmonic_index) {
        descriptor.Xre[harmonic_index] = 0.0f;
        descriptor.Xim[harmonic_index] = 0.0f;
        descriptor.Yre[harmonic_index] = 0.0f;
        descriptor.Yim[harmonic_index] = 0.0f;
    }
    double k1_k2_truncation_margin_km;
    double k3_truncation_margin_km;
    int retained_harmonic_count;

    if (second_harmonic_amplitude_km <= config.harmonic_tolerance_km) {
        // K=1 closed-form: X_0 = -1.5 * a * e, X_1 = a, Y_1 = -i * a (perifocal).
        retained_harmonic_count = 1;
        descriptor.Xre[0] = (float)(-1.5 * effective_semi_major_axis_km * effective_eccentricity);
        descriptor.Xre[1] = (float)effective_semi_major_axis_km;
        descriptor.Yim[1] = (float)(-effective_semi_major_axis_km);
        k1_k2_truncation_margin_km = second_harmonic_amplitude_km;

        // Expanding the ellipse to O(e^2) gives the k=2 harmonic in closed form, so no projection
        // is needed. The truncation term then moves from k=2 to k=3, where the factorial decay of
        // the remaining harmonics leaves the bound below with margin to spare.
        descriptor.Xre[2] = (float)(0.5 * effective_semi_major_axis_km * effective_eccentricity);
        descriptor.Yim[2] = -(float)(0.5 * effective_semi_major_axis_km * effective_eccentricity);
        k3_truncation_margin_km = 1.5 * effective_semi_major_axis_km * effective_eccentricity * effective_eccentricity * (1.0 + HARM_GUARD);
    } else {
        double x_real[N_TAIL + 1];
        double x_imaginary[N_TAIL + 1];
        double y_real[N_TAIL + 1];
        double y_imaginary[N_TAIL + 1];
        compute_fourier_bessel_coefficients(effective_semi_major_axis_km, effective_eccentricity, N_TAIL, x_real, x_imaginary, y_real, y_imaginary);
        double harmonic_amplitudes_km[N_TAIL + 1];
        for (int harmonic_index = 0; harmonic_index <= N_TAIL; ++harmonic_index) {
            harmonic_amplitudes_km[harmonic_index] = harmonic_amplitude(x_real[harmonic_index], x_imaginary[harmonic_index], y_real[harmonic_index], y_imaginary[harmonic_index]);
        }
        retained_harmonic_count = choose_retained_harmonic_count(harmonic_amplitudes_km, config.harmonic_tolerance_km);
        if (retained_harmonic_count > K_MAX) {
            return DescriptorClass::ROUTE;
        }
        for (int harmonic_index = 0; harmonic_index < N_HARM; ++harmonic_index) {
            descriptor.Xre[harmonic_index] = (float)x_real[harmonic_index];
            descriptor.Xim[harmonic_index] = (float)x_imaginary[harmonic_index];
            descriptor.Yre[harmonic_index] = (float)y_real[harmonic_index];
            descriptor.Yim[harmonic_index] = (float)y_imaginary[harmonic_index];
        }
        k1_k2_truncation_margin_km = compute_truncation_margin_km(harmonic_amplitudes_km, retained_harmonic_count, effective_semi_major_axis_km, effective_eccentricity);
        // On the Bessel path k=2 is already stored and eps carries it, so K3's truncation term
        // is unchanged - eps3 (k>=3) is what removes the modeled harmonic there.
        k3_truncation_margin_km = k1_k2_truncation_margin_km;
    }
    descriptor.retained_harmonic_count = (uint8_t)retained_harmonic_count;

    // Residual radius bounds. Each term below is an upper bound on one unmodeled perturbation.
    // The J2 short-period effects are bounded by summing the radial, along-track, and
    // cross-track magnitudes formed from the standard SGP4 coefficients.
    const double j2_radial_scale = 0.5 * J2_WGS72 / effective_semi_latus_rectum_earth_radii;
    const double sin_inclination_squared = 1.0 - cos_inclination * cos_inclination;
    const double abs_seven_cos_squared_minus_one = fabs(7.0 * cos_inclination * cos_inclination - 1.0);
    const double j2_radial_residual_km = 0.5 * j2_radial_scale * sin_inclination_squared * R_EARTH_KM;
    const double j2_along_track_residual_km = 0.25 * j2_short_period_scale * abs_seven_cos_squared_minus_one * effective_semi_major_axis_km;

    // The cross-track out-of-plane displacement is modeled explicitly: the J2 short-period node
    // and inclination perturbations collapse into a single term, which costs less residual
    // allowance than summing the two component magnitudes separately.
    descriptor.out_of_plane_amplitude_km = (float)(1.5 * j2_short_period_scale * cos_inclination * sin_inclination * effective_semi_major_axis_km);
    const double j2_cross_track_residual_km = fabs((double)descriptor.out_of_plane_amplitude_km);
    const double k3_j2_cross_track_residual_km = D_WAMP_RESID * fabs((double)descriptor.out_of_plane_amplitude_km);

    // Along-track drag drift. The SGP4 drag polynomial is expanded through the quintic term and
    // carried directly in the phase polynomial, so the drag drift leaves no residual to bound
    // and objects are not routed for drag alone.
    const double horizon_minutes = config.horizon_minutes;
    const double horizon_squared_minutes2 = horizon_minutes * horizon_minutes;

    // Plane secular drift and quadratic node variations are maintained as frame coefficients.
    descriptor.inclination_rate_rad_per_min = initialization.inclination_rate_rad_per_min;
    descriptor.raan_quadratic_coefficient_rad_per_min2 = initialization.raan_quadratic_coefficient_rad_per_min2;
    descriptor.mean_anomaly_acceleration_rad_per_min2 = 2.0 * quadratic_drag_phase_coefficient;

    // Higher-order drag phase coefficients (cubic, quartic, quintic).
    // These terms capture the nonlinear along-track evolution described by SGP4.
    descriptor.mean_anomaly_cubic_coefficient_rad_per_min3 = cubic_drag_phase_coefficient;
    descriptor.mean_anomaly_quartic_coefficient_rad_per_min4 = quartic_drag_phase_coefficient;
    descriptor.mean_anomaly_quintic_coefficient_rad_per_min5 = quintic_drag_phase_coefficient;

    // Incorporates deep-space along-track perturbations into the phase polynomial.
    // The cubic representation of the perturbation is folded into the mean anomaly
    // coefficients to align the analytical model with the reference trajectory.
    const double half_horizon_minutes = 0.5 * horizon_minutes;
    double lunar_solar_phase_amplitude_radians = 0.0;
    {
        const double lunar_solar_linear_coefficient = initialization.lunar_solar_phase_linear_coefficient;
        const double lunar_solar_quadratic_coefficient = initialization.lunar_solar_phase_quadratic_coefficient;
        const double lunar_solar_cubic_coefficient = initialization.lunar_solar_phase_cubic_coefficient;
        const double half_horizon_squared = half_horizon_minutes * half_horizon_minutes;
        const double half_horizon_cubed = half_horizon_squared * half_horizon_minutes;
        const double midpoint_linear_rate = lunar_solar_linear_coefficient
            - 2.0 * lunar_solar_quadratic_coefficient * half_horizon_minutes
            + 3.0 * lunar_solar_cubic_coefficient * half_horizon_squared
            + lunar_solar_cubic_coefficient * horizon_squared_minutes2;
        descriptor.initial_mean_anomaly = wrap_radians_zero_to_two_pi(
            descriptor.initial_mean_anomaly - lunar_solar_linear_coefficient * half_horizon_minutes
            + lunar_solar_quadratic_coefficient * half_horizon_squared
            - lunar_solar_cubic_coefficient * half_horizon_cubed);
        descriptor.mean_anomaly_rate_rad_per_min += midpoint_linear_rate;
        descriptor.mean_anomaly_acceleration_rad_per_min2 += 2.0 * (lunar_solar_quadratic_coefficient - 3.0 * lunar_solar_cubic_coefficient * half_horizon_minutes);
        descriptor.mean_anomaly_cubic_coefficient_rad_per_min3 += lunar_solar_cubic_coefficient;

        // Applies the same linear coefficient adjustment to the frame rate to
        // preserve the radial/along-track basis alignment.
        descriptor.arg_latitude_rate += midpoint_linear_rate;
        lunar_solar_phase_amplitude_radians = fabs(lunar_solar_linear_coefficient) * half_horizon_minutes
            + fabs(lunar_solar_quadratic_coefficient) * half_horizon_squared
            + fabs(lunar_solar_cubic_coefficient) * half_horizon_cubed;
    }

    // Since the drag polynomial and perturbations up to quintic order are explicitly
    // evaluated in the phase model, no unmodeled drag polynomial residual remains.
    const double k1_k2_drag_residual_km = 0.0;
    const double k3_drag_residual_km = 0.0;

    // Bounds the semi-major axis decay over the full horizon interval [b, b+H].
    // SGP4 evaluates scale tempa at t = b + tau. Because the local model freezes 'a'
    // at common epoch t0, the orbital shrinkage represents an unmodeled radial error.
    // Precondition: interval_start_minutes >= 0. Each monomial u^k in tempa is strictly monotone
    // for u >= 0, so taking each term's endpoint extremes and summing encloses the whole
    // polynomial's variation over [b, b+H]. The enclosure is needed because the combined
    // polynomial can have interior extrema, for instance when BSTAR is negative.
    const double interval_start_minutes = initialization.minutes_from_tle_epoch_to_common_epoch;
    const double interval_end_minutes = interval_start_minutes + horizon_minutes;
    double tempa_lower_bound = 1.0;
    double tempa_upper_bound = 1.0;
    const double decay_coefficients[4] = {
        -initialization.sgp4_tempa_linear_coefficient_per_min,
        -initialization.sgp4_tempa_quadratic_coefficient_per_min2,
        -initialization.sgp4_tempa_cubic_coefficient_per_min3,
        -initialization.sgp4_tempa_quartic_coefficient_per_min4
    };
    double start_time_power = 1.0;
    double end_time_power = 1.0;
    for (int coefficient_index = 0; coefficient_index < 4; ++coefficient_index) {
        start_time_power *= interval_start_minutes;
        end_time_power *= interval_end_minutes;
        const double start_contribution = decay_coefficients[coefficient_index] * start_time_power;
        const double end_contribution = decay_coefficients[coefficient_index] * end_time_power;
        tempa_lower_bound += (start_contribution < end_contribution) ? start_contribution : end_contribution;
        tempa_upper_bound += (start_contribution < end_contribution) ? end_contribution : start_contribution;
    }

    // a(t) is proportional to tempa^2, so squares the interval - allowing for it to straddle zero,
    // where the squared range reaches down to 0 rather than to min(endpoint^2).
    const double tempa_at_common_epoch = 1.0
        - initialization.sgp4_tempa_linear_coefficient_per_min * interval_start_minutes
        - initialization.sgp4_tempa_quadratic_coefficient_per_min2 * interval_start_minutes * interval_start_minutes
        - initialization.sgp4_tempa_cubic_coefficient_per_min3 * interval_start_minutes * interval_start_minutes * interval_start_minutes
        - initialization.sgp4_tempa_quartic_coefficient_per_min4 * interval_start_minutes * interval_start_minutes * interval_start_minutes * interval_start_minutes;
    const double tempa_squared_at_common_epoch = tempa_at_common_epoch * tempa_at_common_epoch;
    const double squared_lower_endpoint = tempa_lower_bound * tempa_lower_bound;
    const double squared_upper_endpoint = tempa_upper_bound * tempa_upper_bound;
    const double tempa_squared_upper_bound = (squared_lower_endpoint > squared_upper_endpoint) ? squared_lower_endpoint : squared_upper_endpoint;
    const double tempa_squared_lower_bound = (tempa_lower_bound <= 0.0 && tempa_upper_bound >= 0.0)
        ? 0.0 : ((squared_lower_endpoint < squared_upper_endpoint) ? squared_lower_endpoint : squared_upper_endpoint);
    // The model holds a at its t0 value while SGP4 shrinks it, so the whole excursion lands here.
    // EQUANT_ABLATE_DECAY_BOUND zeroes it to measure what modelling a(t) would recover; the
    // result is not conservative.
#ifdef EQUANT_ABLATE_DECAY_BOUND
    const double semi_major_axis_decay_bound_km = 0.0;
#else
    const double semi_major_axis_decay_bound_km = (tempa_squared_at_common_epoch > 1e-12)
        ? initialization.semi_major_axis_km * fmax(fabs(tempa_squared_upper_bound / tempa_squared_at_common_epoch - 1.0), fabs(tempa_squared_lower_bound / tempa_squared_at_common_epoch - 1.0))
        : initialization.semi_major_axis_km;
#endif


    // Lunar-solar / resonance shape and plane wobble: e and i are frozen at t0 in the ellipse, so
    // their measured excursion is a direct position error (radial approx a*de, cross-track approx a*di).
    // Physical mapping uses the same first-order Keplerian pair the J3 drift term below uses:
    //     r = a*(1 - e*cos(M))      -> radial        a*de
    //     s = a*(M + 2*e*sin(M))    -> along-track   2*a*de
    const double lunar_solar_radial_residual_km = effective_semi_major_axis_km * initialization.eccentricity_excursion_bound;
    const double lunar_solar_along_track_residual_km = 2.0 * effective_semi_major_axis_km * initialization.eccentricity_excursion_bound;

    // Cross-track plane residual bounds.
    // Deep-space objects use the bounded plane perturbation directly.
    double effective_plane_excursion_bound_radians = initialization.plane_excursion_bound_radians;

    if (initialization.sgp4_method != 'd') {
        // Near-earth plane residual bounds.
        // Calculates the drift of the unmodeled J2 short-period components.
        // While the secular node drift is explicitly bounded by frame coefficients,
        // the amplitude of the short-period perturbations evolves due to semi-major
        // axis decay and eccentricity drift. This formulation bounds the resulting
        // cross-track error geometrically based on the conservative decay bounds.
        const double j2_plane_amplitude = 1.5 * j2_short_period_scale * cos_inclination;
        const double j2_along_track_amplitude = 0.25 * j2_short_period_scale * abs_seven_cos_squared_minus_one;
        const double temp_one_minus_ecc = 1.0 - effective_eccentricity * effective_eccentricity;
        const double one_minus_eccentricity_squared = temp_one_minus_ecc > 1e-9 ? temp_one_minus_ecc : 1e-9;
        const double temp_semi_major = initialization.semi_major_axis_km;
        const double semi_latus_rectum_fractional_change = semi_major_axis_decay_bound_km / (temp_semi_major > 1e-9 ? temp_semi_major : 1e-9)
            + 2.0 * effective_eccentricity * initialization.eccentricity_excursion_bound / one_minus_eccentricity_squared;
        effective_plane_excursion_bound_radians = fabs(j2_plane_amplitude) * sin_inclination
            * (2.0 * semi_latus_rectum_fractional_change + 2.0 * j2_along_track_amplitude * j2_along_track_amplitude);
    }
    // Inclination and node motion are combined in plane_wobble_cross_track_residual_km below;
    // the separate inclination channel therefore contributes zero here.
    const double lunar_solar_cross_track_residual_km = 2.0 * effective_semi_major_axis_km * initialization.inclination_excursion_bound_radians;
    // Bounds accumulated FP32 roundoff errors in Cartesian coordinate synthesis (approximately 1 meter).
    const double floating_point_residual_km = 1e-3;

    // J3 long-period drift bounds.
    // The model evaluates the eccentricity vector at the epoch t0. However, SGP4 applies
    // a rotating correction to the eccentricity vector. Since this rotation is not
    // captured continuously, a drift residual accumulates.
    // Computes the magnitude of this drift based on the argument of perigee rate.
    // The resulting error maps to radial and along-track components.
    const double j3_eccentricity_vector_magnitude = fabs(j3_eccentricity_y_coefficient) / initial_semi_latus_rectum_earth_radii;
    const double half_j3_rotation_radians = fabs(0.50 * initialization.argument_of_perigee_rate_rad_per_min * config.horizon_minutes);
    const double j3_eccentricity_vector_excursion = 2.0 * j3_eccentricity_vector_magnitude * ((half_j3_rotation_radians >= 0.5 * PI) ? 1.0 : sin(half_j3_rotation_radians));

    // Two separate things set the numbers below. The 1:2 split between the radial and along-track
    // components is the first-order Keplerian mapping used above, a*de against 2*a*de. The common
    // factor of one third on top of it is a retention fraction: K1 and K2 evaluate part of the
    // drift explicitly through the effective eccentricity vector, and carry only the remainder as
    // a bound. K3 evaluates it more completely still, which is why it keeps D_J3_RESID of the
    // full excursion rather than a third of it.
    const double k1_k2_j3_radial_residual_km = (1.0 / 3.0) * effective_semi_major_axis_km * j3_eccentricity_vector_excursion;
    const double k1_k2_j3_along_track_residual_km = (2.0 / 3.0) * effective_semi_major_axis_km * j3_eccentricity_vector_excursion;
    const double full_j3_radial_excursion_km = effective_semi_major_axis_km * j3_eccentricity_vector_excursion;
    const double full_j3_along_track_excursion_km = 2.0 * effective_semi_major_axis_km * j3_eccentricity_vector_excursion;
    const double k3_j3_radial_residual_km = D_J3_RESID * full_j3_radial_excursion_km;
    const double k3_j3_along_track_residual_km = D_J3_RESID * full_j3_along_track_excursion_km;

    // Deep-space lunar-solar in-plane periodics are modeled as a cubic polynomial. What
    // remains is the interpolation remainder plus the phase-channel gain mismatch, the latter
    // bounded from the analytic sensitivity of the true anomaly to the mean anomaly.
    const double one_plus_eccentricity = 1.0 + effective_eccentricity;
    const double one_minus_eccentricity = fmax(1.0 - effective_eccentricity, 1e-12);
    const double lunar_solar_phase_gain = fmax(
        sqrt(one_plus_eccentricity) / (one_minus_eccentricity * sqrt(one_minus_eccentricity)) - 1.0,
        1.0 - sqrt(one_minus_eccentricity) / (one_plus_eccentricity * sqrt(one_plus_eccentricity)));
    const double lunar_solar_unmodeled_along_track_residual_km = effective_semi_major_axis_km
        * (initialization.lunar_solar_unmodeled_along_track_angle_radians + lunar_solar_phase_gain * lunar_solar_phase_amplitude_radians);

    // Maps deep-space resonance perturbation entirely into the along-track axis,
    // reflecting its predominant long-period behavior.
    const double resonance_along_track_residual_km = effective_semi_major_axis_km * initialization.resonance_along_track_allowance_radians;
    const double k1_k2_radial_residual_km = j2_radial_residual_km + semi_major_axis_decay_bound_km + lunar_solar_radial_residual_km + k1_k2_j3_radial_residual_km;

    // Total along-track residual. For deep-space objects the modeled phase remainder and the
    // resonance bound together have to enclose the whole along-track excursion.
    const double k1_k2_along_track_residual_km = j2_along_track_residual_km + k1_k2_drag_residual_km + k1_k2_j3_along_track_residual_km + lunar_solar_unmodeled_along_track_residual_km + lunar_solar_along_track_residual_km + resonance_along_track_residual_km;

    // K3 carries the full amplitude of the unmodeled in-plane short-period perturbations.
    const double k3_radial_residual_km = j2_radial_residual_km + semi_major_axis_decay_bound_km + lunar_solar_radial_residual_km + k3_j3_radial_residual_km;
    const double k3_along_track_residual_km = j2_along_track_residual_km + k3_drag_residual_km + k3_j3_along_track_residual_km + lunar_solar_unmodeled_along_track_residual_km + lunar_solar_along_track_residual_km + resonance_along_track_residual_km;

    // Residual deep-space plane wobble about the re-anchored frame: a pure cross-track error.
    const double plane_wobble_cross_track_residual_km = 1.5 * effective_semi_major_axis_km * effective_plane_excursion_bound_radians;
    const double k1_k2_cross_track_residual_km = j2_cross_track_residual_km + lunar_solar_cross_track_residual_km + plane_wobble_cross_track_residual_km;
    const double k3_cross_track_residual_km = k3_j2_cross_track_residual_km + lunar_solar_cross_track_residual_km + plane_wobble_cross_track_residual_km;
    // Composes the residual as a vector in the RSW frame. Each unmodeled term bounds one
    // orthogonal axis, so the Euclidean norm of the three bounds the total error, which is
    // tighter than summing them as scalars.
    const double k1_k2_geometric_residual_km = sqrt(
        k1_k2_radial_residual_km * k1_k2_radial_residual_km
        + k1_k2_along_track_residual_km * k1_k2_along_track_residual_km
        + k1_k2_cross_track_residual_km * k1_k2_cross_track_residual_km);
    const double k3_geometric_residual_km = sqrt(
        k3_radial_residual_km * k3_radial_residual_km
        + k3_along_track_residual_km * k3_along_track_residual_km
        + k3_cross_track_residual_km * k3_cross_track_residual_km);

    // Deep-space-only pads cover resonance and third-body variation not represented by the
    // harmonic model without widening the near-earth bounds.
    const double deep_space_model_allowance_km = is_deep_space ? config.sgp4_model_allowance_km : 0.0;
    // K3 carries an additional deep-space pad because it uses the tighter stage-specific residual.
    constexpr double D3_DEEP_PAD = 0.4;
    const double k3_deep_space_padding_km = is_deep_space ? D3_DEEP_PAD : 0.0;

    // Isotropic residual bounds for truncation and unmodeled perturbations.
    descriptor.k1_k2_residual_radius_km = (float)(k1_k2_truncation_margin_km + k1_k2_geometric_residual_km + deep_space_model_allowance_km + floating_point_residual_km);
    descriptor.k3_residual_radius_km = (float)(k3_truncation_margin_km + k3_geometric_residual_km + deep_space_model_allowance_km + floating_point_residual_km + k3_deep_space_padding_km);

    // Routing condition for high-drag or decaying orbits. An object whose residual bound exceeds
    // the threshold leaves harmonic screening: every pair involving it is treated as a candidate
    // over the whole horizon instead. Screening it would mean inflating its screening radius by
    // the residual, which admits so much of pair space that it costs more than skipping the
    // filter for that object outright.
    //
    // The test uses the unrounded FP64 value so classification cannot change solely because the
    // residual is later stored as FP32. The verifier maps stable truth NORAD IDs to the resulting
    // near-earth slots for the active routing configuration.
    const double routing_residual_radius_km = k1_k2_truncation_margin_km + k1_k2_geometric_residual_km + deep_space_model_allowance_km + floating_point_residual_km;
    if (routing_residual_radius_km > config.residual_route_threshold_km) {
        return DescriptorClass::ROUTE;
    }

    return (DescriptorClass)retained_harmonic_count;
}

}  // namespace screening
