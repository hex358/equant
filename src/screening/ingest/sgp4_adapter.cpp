// ============================================================================
// SGP4 Adapter Implementation
// ============================================================================

#include "sgp4_adapter.h"
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace screening;

// ============================================================================
// NORAD Catalogue Number Formatting
// ============================================================================

// Formats a NORAD catalogue identifier into the 5-character field sgp4init expects.
// Identifiers below 100,000 are plain digits. Above that, Alpha-5 replaces the leading digit
// with a letter carrying 10 per unit, starting at 'A' for 100,000, and skips 'I' and 'O'
// because they are unreadable next to 1 and 0. That leaves 'Z' as the last usable letter, so
// 339,999 is the largest representable identifier and anything beyond it clamps.
static void format_alpha5_catalogue_number(int norad_catalogue_id, char output[6]) {
    std::memset(output, 0, 6);
    if (norad_catalogue_id < 0) {
        std::snprintf(output, 6, "00000");
        return;
    }
    if (norad_catalogue_id < 100000) {
        std::snprintf(output, 6, "%05d", norad_catalogue_id);
        return;
    }
    if (norad_catalogue_id > 339999) {
        std::snprintf(output, 6, "99999");
        return;
    }
    char alpha5_prefix = (char)('A' + norad_catalogue_id / 10000 - 10);
    if (alpha5_prefix > 'I') ++alpha5_prefix;
    if (alpha5_prefix > 'O') ++alpha5_prefix;
    output[0] = alpha5_prefix;
    std::snprintf(output + 1, 5, "%04d", norad_catalogue_id % 10000);
}

// ============================================================================
// SGP4 Record Initialization
// ============================================================================

// Initializes an SGP4 elsetrec record and populates RawInit coefficients from
// unpacked TLE input parameters using the Vallado SGP4 core library.
int initialize_satrec_from_tle(const TleInput& input, elsetrec& satrec,
                               RawInit& output_initialization) {
    // Only the fields sgp4init does not set itself are cleared here. Zeroing the whole record
    // would cost a memset per object across the catalogue for no benefit.
    satrec.meanonly = 0;
    satrec.error = 0;
    output_initialization.initialization_status = 0;
    output_initialization.sgp4_method = 0;
    output_initialization.uses_simplified_drag_model = 0;
    if (!input.is_valid) {
        output_initialization.initialization_status = -101;
        return output_initialization.initialization_status;
    }

    const double radians_per_degree = PI / 180.0;
    // Temporal unit conversions: 1440.0 minutes per day, 720.0 minutes per half-day.
    // 2.0 * PI / 1440.0 evaluates to radians per minute per (revolutions per day).
    const double unkozai_mean_motion_rad_per_min = input.mean_motion_revolutions_per_day * PI / 720.0;
    const double mean_motion_rate_rad_per_min2 = input.mean_motion_first_derivative_revolutions_per_day2
                                               * 2.0 * PI / (1440.0 * 1440.0);
    const double mean_motion_acceleration_rad_per_min3 = input.mean_motion_second_derivative_revolutions_per_day3
                                                       * 2.0 * PI / (1440.0 * 1440.0 * 1440.0);
    char alpha5_catalogue_number[6];
    format_alpha5_catalogue_number(input.norad_catalogue_id, alpha5_catalogue_number);

    const bool initialization_succeeded = SGP4Funcs::sgp4init(
        wgs72, 'i', alpha5_catalogue_number,
        // Vallado SGP4 epoch origin offset: Dec 31, 1949 (JD 2433281.5)
        input.epoch_julian_date + input.epoch_julian_fraction - 2433281.5,
        input.bstar_drag_term, mean_motion_rate_rad_per_min2,
        mean_motion_acceleration_rad_per_min3, input.eccentricity,
        input.argument_of_perigee_degrees * radians_per_degree,
        input.inclination_degrees * radians_per_degree,
        input.mean_anomaly_degrees * radians_per_degree, unkozai_mean_motion_rad_per_min,
        input.raan_degrees * radians_per_degree, satrec);
    satrec.jdsatepoch = input.epoch_julian_date;
    satrec.jdsatepochF = input.epoch_julian_fraction;

    output_initialization.mean_anomaly_rate_rad_per_min = satrec.mdot;
    output_initialization.argument_of_perigee_rate_rad_per_min = satrec.argpdot;
    output_initialization.raan_rate_rad_per_min = satrec.nodedot;
    output_initialization.unkozai_mean_motion_rad_per_min = satrec.no_unkozai;
    output_initialization.sgp4_tempa_linear_coefficient_per_min = satrec.cc1;
    output_initialization.sgp4_phase_quadratic_coefficient_per_min2 = satrec.t2cof;
    // Higher-order drag coefficients, which evaluate to zero under the simplified SGP4 model (isimp == 1).
    output_initialization.sgp4_phase_cubic_coefficient_per_min3 = satrec.t3cof;
    output_initialization.sgp4_phase_quartic_coefficient_per_min4 = satrec.t4cof;
    output_initialization.sgp4_phase_quintic_coefficient_per_min5 = satrec.t5cof;
    output_initialization.sgp4_tempa_quadratic_coefficient_per_min2 = satrec.d2;
    output_initialization.sgp4_tempa_cubic_coefficient_per_min3 = satrec.d3;
    output_initialization.sgp4_tempa_quartic_coefficient_per_min4 = satrec.d4;
    output_initialization.uses_simplified_drag_model = satrec.isimp;
    output_initialization.raan_quadratic_coefficient_rad_per_min2 = satrec.nodecf;
    output_initialization.inclination_rate_rad_per_min = 0.0;
    output_initialization.tle_epoch_julian_date = input.epoch_julian_date;
    output_initialization.tle_epoch_julian_fraction = input.epoch_julian_fraction;
    output_initialization.norad_catalogue_id = input.norad_catalogue_id;
    output_initialization.sgp4_method = satrec.method;
    if (satrec.method == 'd') output_initialization.inclination_rate_rad_per_min = satrec.didt;
    output_initialization.initialization_status = initialization_succeeded
        ? satrec.error : (satrec.error ? satrec.error : -109);
    return output_initialization.initialization_status;
}

// ============================================================================
// dpper Lunar-Solar In-Plane Perturbation Correction
// ============================================================================

// Returns the in-plane along-track angle correction that dpper applies, as a change in
// u = argpp + mp. Reproduces dpper's own arithmetic rather than calling it, because dpper
// writes its result into locals that never reach the caller.
//
// Both of dpper's formulations are covered: the standard one, and the Lyddane one that SGP4
// switches to below 0.2 rad inclination to avoid dividing by sin(inclp).
//
// Requires the mean elements SGP4Funcs::sgp4() leaves in satrec, so it must run after it.
double compute_dpper_along_track_angle_correction(const elsetrec& satrec,
                                                   double time_minutes) {
    const double two_pi = 2.0 * PI;
    // Mean motion and orbital eccentricity of the Sun and Moon as seen from Earth, in SGP4's
    // own WGS-72 values. The rates advance each body's mean phase; the eccentricities convert
    // that mean phase to a true phase through a first-order equation of center.
    const double solar_phase_rate_rad_per_min = 1.19459e-5;
    const double solar_phase_eccentricity = 0.01675;
    const double lunar_phase_rate_rad_per_min = 1.5835218e-4;
    const double lunar_phase_eccentricity = 0.05490;

    // Solar terms. Each element's correction is the same second-harmonic pair in the body's
    // true phase, weighted by coefficients SGP4 precomputed at initialization: a cos(2f)-like
    // basis, a sin(2f)-like basis, and for two elements a plain sin(f) term.
    // The lunar block below repeats this with the Moon's phase, reusing these locals.
    double mean_phase_radians = satrec.zmos + solar_phase_rate_rad_per_min * time_minutes;
    double perturbed_phase_radians = mean_phase_radians
                                     + 2.0 * solar_phase_eccentricity
                                     * std::sin(mean_phase_radians);
    double sin_perturbed_phase = std::sin(perturbed_phase_radians);
    double second_harmonic_cosine_basis = 0.5 * sin_perturbed_phase * sin_perturbed_phase - 0.25;
    double second_harmonic_sine_basis = -0.5 * sin_perturbed_phase
                                        * std::cos(perturbed_phase_radians);
    const double solar_mean_longitude_correction =
        satrec.sl2 * second_harmonic_cosine_basis
        + satrec.sl3 * second_harmonic_sine_basis + satrec.sl4 * sin_perturbed_phase;
    const double solar_argument_of_perigee_correction =
        satrec.sgh2 * second_harmonic_cosine_basis
        + satrec.sgh3 * second_harmonic_sine_basis + satrec.sgh4 * sin_perturbed_phase;
    const double solar_raan_correction = satrec.sh2 * second_harmonic_cosine_basis
                                       + satrec.sh3 * second_harmonic_sine_basis;
    const double solar_inclination_correction = satrec.si2 * second_harmonic_cosine_basis
                                              + satrec.si3 * second_harmonic_sine_basis;
    const double solar_eccentricity_correction = satrec.se2 * second_harmonic_cosine_basis
                                               + satrec.se3 * second_harmonic_sine_basis;

    // Lunar periodic perturbation terms
    mean_phase_radians = satrec.zmol + lunar_phase_rate_rad_per_min * time_minutes;
    perturbed_phase_radians = mean_phase_radians
                              + 2.0 * lunar_phase_eccentricity * std::sin(mean_phase_radians);
    sin_perturbed_phase = std::sin(perturbed_phase_radians);
    second_harmonic_cosine_basis = 0.5 * sin_perturbed_phase * sin_perturbed_phase - 0.25;
    second_harmonic_sine_basis = -0.5 * sin_perturbed_phase
                                 * std::cos(perturbed_phase_radians);
    const double lunar_mean_longitude_correction =
        satrec.xl2 * second_harmonic_cosine_basis
        + satrec.xl3 * second_harmonic_sine_basis + satrec.xl4 * sin_perturbed_phase;
    const double lunar_argument_of_perigee_correction =
        satrec.xgh2 * second_harmonic_cosine_basis
        + satrec.xgh3 * second_harmonic_sine_basis + satrec.xgh4 * sin_perturbed_phase;
    const double lunar_raan_correction = satrec.xh2 * second_harmonic_cosine_basis
                                       + satrec.xh3 * second_harmonic_sine_basis;
    const double lunar_inclination_correction = satrec.xi2 * second_harmonic_cosine_basis
                                              + satrec.xi3 * second_harmonic_sine_basis;
    const double lunar_eccentricity_correction = satrec.ee2 * second_harmonic_cosine_basis
                                               + satrec.e3 * second_harmonic_sine_basis;

    double inclination_correction_radians = solar_inclination_correction
                                          + lunar_inclination_correction - satrec.pinco;
    double mean_longitude_correction_radians = solar_mean_longitude_correction
                                             + lunar_mean_longitude_correction - satrec.plo;
    double argument_of_perigee_correction_radians = solar_argument_of_perigee_correction
                                                  + lunar_argument_of_perigee_correction
                                                  - satrec.pgho;
    double raan_correction_radians = solar_raan_correction
                                   + lunar_raan_correction - satrec.pho;
    const double eccentricity_correction = solar_eccentricity_correction
                                         + lunar_eccentricity_correction - satrec.peo;
    // dpper also perturbs eccentricity (ep += pe). To first order a change in the eccentricity
    // vector shifts the along-track position by 2 * a * delta_e, so an angular correction of
    // 2 * pe joins the along-track total. It matters most for near-circular orbits under the
    // Lyddane formulation, where the node contribution is the part that goes away.
    const double eccentricity_along_track_angle_correction = 2.0 * eccentricity_correction;

    const double perturbed_inclination_radians = satrec.im + inclination_correction_radians;
    const double sin_perturbed_inclination = std::sin(perturbed_inclination_radians);
    const double cos_perturbed_inclination = std::cos(perturbed_inclination_radians);

    // Both branches return the total variation in the along-track invariant
    // xls = mp + argpp + cos(i)*nodep, where mp is the perturbed mean anomaly, argpp the
    // perturbed argument of perigee and nodep the perturbed RAAN.
    // The node rotational adjustment is projected along-track by cos(i)*dOm. For the standard branch,
    // the ph adjustment cancels out, yielding d(xls) = pl + pgh. For the Lyddane branch, the extra
    // inclination-dependent component equates to d(cos(i)*nodep). Both branches compute the same invariant.
    // The 0.2 rad (11.46 deg) threshold matches Vallado's SGP4 dpper logic, switching to the Lyddane
    // formulation to prevent singularities when dividing by sin(inclp) at small inclinations.
    if (perturbed_inclination_radians >= 0.2) {
        return mean_longitude_correction_radians + argument_of_perigee_correction_radians
             + eccentricity_along_track_angle_correction;
    }

    // Lyddane small-inclination formulation. Order matters: sin/cos(nodep) use the unwrapped node,
    // dls the wrapped one.
    const double unwrapped_raan_radians = satrec.Om;
    const double sin_unwrapped_raan = std::sin(unwrapped_raan_radians);
    const double cos_unwrapped_raan = std::cos(unwrapped_raan_radians);
    double wrapped_raan_radians = std::fmod(unwrapped_raan_radians, two_pi);
    if (wrapped_raan_radians < 0.0 && satrec.operationmode == 'a') wrapped_raan_radians += two_pi;
    
    const double lyddane_longitude_correction_radians = mean_longitude_correction_radians
        + argument_of_perigee_correction_radians
        - inclination_correction_radians * wrapped_raan_radians * sin_perturbed_inclination;

    // In the Lyddane formulation, SGP4 relies on longitude rather than strictly maintaining argpp + mp,
    // accommodating nodal swing near the equator where the node definition becomes singular.
    // The relevant in-plane correction is the perturbation of the longitude xls, yielding d(xls) = dls.
    // Preserving longitude avoids incorporating unphysical node swings into the along-track error budget.
    return lyddane_longitude_correction_radians + eccentricity_along_track_angle_correction;
}

// ============================================================================
// dpper Out-of-Plane Excursion Bound
// ============================================================================

// Bounds the deep-space lunar-solar cross-track excursion in closed form, about the midpoint
// H/2 where the deep-space frame is re-anchored. A quadrature-pair identity gives the maximum
// displacement of the inclination and node channels over the horizon, and the differential
// rotation between them is bounded by the fastest phase rate any of the terms can sweep.
//
// The short-period J2 coupling is left out here; the standard cross-track term covers it.
double compute_dpper_plane_excursion_bound(const elsetrec& satrec,
                                           double horizon_minutes) {
    // Solar and lunar mean motion and eccentricity, as above. The phase rate is inflated by
    // (1 + 2e) to its maximum: the true phase runs fastest at perihelion, and a bound must use
    // the fastest sweep the horizon can contain.
    const double solar_phase_rate_rad_per_min = 1.19459e-5;
    const double solar_phase_eccentricity = 0.01675;
    const double lunar_phase_rate_rad_per_min = 1.5835218e-4;
    const double lunar_phase_eccentricity = 0.05490;
    const double maximum_solar_phase_rate = solar_phase_rate_rad_per_min
                                           * (1.0 + 2.0 * solar_phase_eccentricity);
    const double maximum_lunar_phase_rate = lunar_phase_rate_rad_per_min
                                           * (1.0 + 2.0 * lunar_phase_eccentricity);
    // Peak of |sin| reached by a sinusoid whose phase advances by angle_radians over the
    // interval. A sweep of at least a quarter turn passes the crest, so the term attains its
    // full amplitude; a shorter sweep stops early and peaks at its endpoint. Without the cap
    // a long horizon would fold back past the crest and understate the excursion.
    auto bounded_half_cycle_excursion = [](double angle_radians) {
        return (angle_radians >= 0.5 * PI) ? 1.0 : std::sin(angle_radians);
    };
    const double inclination_excursion_radians =
          0.5 * std::hypot(satrec.si2, satrec.si3)
        * bounded_half_cycle_excursion(maximum_solar_phase_rate * horizon_minutes * 0.5)
        + 0.5 * std::hypot(satrec.xi2, satrec.xi3)
        * bounded_half_cycle_excursion(maximum_lunar_phase_rate * horizon_minutes * 0.5);
    const double raan_excursion_radians =
          0.5 * std::hypot(satrec.sh2, satrec.sh3)
        * bounded_half_cycle_excursion(maximum_solar_phase_rate * horizon_minutes * 0.5)
        + 0.5 * std::hypot(satrec.xh2, satrec.xh3)
        * bounded_half_cycle_excursion(maximum_lunar_phase_rate * horizon_minutes * 0.5);
    return std::hypot(inclination_excursion_radians, raan_excursion_radians);
}

// ============================================================================
// dpper Along-Track Excursion Bound
// ============================================================================

// Bounds the deep-space lunar-solar along-track excursion in closed form. The bound is taken on
// the combined invariant xls = mp + argpp + cos(i)*nodep rather than on each perturbation term
// separately, so cancellations between terms that move in phase are kept rather than discarded.
// Returns the maximum angular variation in radians over the horizon.
double compute_dpper_along_track_excursion_bound(const elsetrec& satrec,
                                                 double horizon_minutes) {
    // Perturbing-body rates and the half-cycle excursion bound, as in
    // compute_dpper_plane_excursion_bound above.
    const double solar_phase_rate_rad_per_min = 1.19459e-5;
    const double solar_phase_eccentricity = 0.01675;
    const double lunar_phase_rate_rad_per_min = 1.5835218e-4;
    const double lunar_phase_eccentricity = 0.05490;
    const double maximum_solar_phase_rate = solar_phase_rate_rad_per_min
                                           * (1.0 + 2.0 * solar_phase_eccentricity);
    const double maximum_lunar_phase_rate = lunar_phase_rate_rad_per_min
                                           * (1.0 + 2.0 * lunar_phase_eccentricity);
    auto bounded_half_cycle_excursion = [](double angle_radians) {
        return (angle_radians >= 0.5 * PI) ? 1.0 : std::sin(angle_radians);
    };

    // The invariant xls = mp + argpp + cos(i)*nodep moves with both the mean-longitude and the
    // perigee channels, so their coefficients add before the bound is taken. Bounding the sum
    // keeps cancellation between the two; bounding each separately would discard it.
    const double solar_second_cosine_coefficient = satrec.sl2 + satrec.sgh2;
    const double solar_second_sine_coefficient = satrec.sl3 + satrec.sgh3;
    const double solar_first_sine_coefficient = satrec.sl4 + satrec.sgh4;
    const double lunar_second_cosine_coefficient = satrec.xl2 + satrec.xgh2;
    const double lunar_second_sine_coefficient = satrec.xl3 + satrec.xgh3;
    const double lunar_first_sine_coefficient = satrec.xl4 + satrec.xgh4;

    double excursion_bound_radians =
          0.5 * std::hypot(solar_second_cosine_coefficient, solar_second_sine_coefficient)
        * bounded_half_cycle_excursion(maximum_solar_phase_rate * horizon_minutes * 0.5)
        + 2.0 * std::fabs(solar_first_sine_coefficient)
        * bounded_half_cycle_excursion(maximum_solar_phase_rate * horizon_minutes * 0.25)
        + 0.5 * std::hypot(lunar_second_cosine_coefficient, lunar_second_sine_coefficient)
        * bounded_half_cycle_excursion(maximum_lunar_phase_rate * horizon_minutes * 0.5)
        + 2.0 * std::fabs(lunar_first_sine_coefficient)
        * bounded_half_cycle_excursion(maximum_lunar_phase_rate * horizon_minutes * 0.25);

    // The Lyddane formulation adds an inclination-node cross term to the along-track invariant.
    // Its excursion is bounded from the phase rates of the inclination and node channels.
    if (satrec.im < 0.2) {
        const double solar_inclination_excursion = 0.5 * std::hypot(satrec.si2, satrec.si3)
            * bounded_half_cycle_excursion(maximum_solar_phase_rate * horizon_minutes * 0.5);
        const double lunar_inclination_excursion = 0.5 * std::hypot(satrec.xi2, satrec.xi3)
            * bounded_half_cycle_excursion(maximum_lunar_phase_rate * horizon_minutes * 0.5);
        const double inclination_amplitude =
            0.25 * (std::hypot(satrec.si2, satrec.si3) + std::hypot(satrec.xi2, satrec.xi3))
            + std::fabs(satrec.pinco);
        const double sin_lyddane_threshold = std::sin(0.2);
        excursion_bound_radians += (solar_inclination_excursion + lunar_inclination_excursion)
            * 2.0 * PI * sin_lyddane_threshold
            + inclination_amplitude * std::fabs(satrec.nodedot) * horizon_minutes
            * sin_lyddane_threshold;
    }
    return excursion_bound_radians;
}

// ============================================================================
// dpper Along-Track Cubic Polynomial Fit
// ============================================================================

// Fits a cubic polynomial to the deep-space along-track deviation, so the perturbation of the
// invariant xls = mp + argpp + cos(i)*nodep can be evaluated at arbitrary times without calling
// dpper again. Four nodes placed symmetrically about the interval midpoint are enough for the
// slowly varying lunar-solar cycles. Every evaluation is relative to that midpoint, so the
// constant offset cancels by construction and only the linear, quadratic, and cubic terms remain.
bool fit_dpper_along_track_angle_cubic(elsetrec& satrec, double base_minutes,
                                       double horizon_minutes, double& linear_coefficient,
                                       double& quadratic_coefficient, double& cubic_coefficient) {
    linear_coefficient = quadratic_coefficient = cubic_coefficient = 0.0;
    const double half_horizon_minutes = 0.5 * horizon_minutes;
    const double one_sixth_horizon_minutes = horizon_minutes / 6.0;
    double angle_samples[4];
    double position_km[3], velocity_km_per_second[3];
    const double sample_times_minutes[4] = {
        base_minutes, base_minutes + horizon_minutes / 3.0,
        base_minutes + 2.0 * horizon_minutes / 3.0, base_minutes + horizon_minutes
    };
    for (int sample_index = 0; sample_index < 4; ++sample_index) {
        if (!SGP4Funcs::sgp4(satrec, sample_times_minutes[sample_index], position_km,
                             velocity_km_per_second) || satrec.error != 0) {
            satrec.error = 0;
            return false;
        }
        angle_samples[sample_index] = compute_dpper_along_track_angle_correction(
            satrec, sample_times_minutes[sample_index]);
    }
    // Even components evaluated at offsets hh = H/2 and h6 = H/6 from the midpoint:
    // (g0 + g3)/2 = a0 + a2*hh^2 ; (g1 + g2)/2 = a0 + a2*h6^2
    const double outer_even_component = 0.5 * (angle_samples[0] + angle_samples[3]);
    const double inner_even_component = 0.5 * (angle_samples[1] + angle_samples[2]);
    const double even_denominator = half_horizon_minutes * half_horizon_minutes
                                  - one_sixth_horizon_minutes * one_sixth_horizon_minutes;
    const double fitted_quadratic_coefficient = (even_denominator != 0.0)
        ? (outer_even_component - inner_even_component) / even_denominator : 0.0;

    // Odd components evaluated at offsets hh = H/2 and h6 = H/6 from the midpoint:
    // (g3 - g0)/2 = a1*hh + a3*hh^3 ; (g2 - g1)/2 = a1*h6 + a3*h6^3
    const double outer_odd_component = 0.5 * (angle_samples[3] - angle_samples[0]);
    const double inner_odd_component = 0.5 * (angle_samples[2] - angle_samples[1]);
    const double odd_determinant = half_horizon_minutes * one_sixth_horizon_minutes
                                 * one_sixth_horizon_minutes * one_sixth_horizon_minutes
                                 - one_sixth_horizon_minutes * half_horizon_minutes
                                 * half_horizon_minutes * half_horizon_minutes;
    double fitted_linear_coefficient = 0.0;
    double fitted_cubic_coefficient = 0.0;
    if (odd_determinant != 0.0) {
        fitted_linear_coefficient =
            (outer_odd_component * one_sixth_horizon_minutes * one_sixth_horizon_minutes
             * one_sixth_horizon_minutes
             - inner_odd_component * half_horizon_minutes * half_horizon_minutes
             * half_horizon_minutes) / odd_determinant;
        fitted_cubic_coefficient =
            (half_horizon_minutes * inner_odd_component
             - one_sixth_horizon_minutes * outer_odd_component) / odd_determinant;
    }
    linear_coefficient = fitted_linear_coefficient;
    quadratic_coefficient = fitted_quadratic_coefficient;
    cubic_coefficient = fitted_cubic_coefficient;
    return true;
}

// ============================================================================
// dpper Along-Track Cubic Remainder Bound
// ============================================================================

// Returns the closed-form Lagrange remainder of the cubic fit above, from the maximum fourth
// derivative of the combined lunar-solar forcing terms over the horizon. The resulting remainder
// is the portion not represented by the fit and is carried in the along-track residual budget.
double compute_dpper_along_track_cubic_remainder_bound(const elsetrec& satrec,
                                                       double horizon_minutes) {
    // Perturbing-body rates, as in compute_dpper_plane_excursion_bound above.
    const double solar_phase_rate_rad_per_min = 1.19459e-5;
    const double solar_phase_eccentricity = 0.01675;
    const double lunar_phase_rate_rad_per_min = 1.5835218e-4;
    const double lunar_phase_eccentricity = 0.05490;
    const double maximum_solar_phase_rate = solar_phase_rate_rad_per_min
                                           * (1.0 + 2.0 * solar_phase_eccentricity);
    const double maximum_lunar_phase_rate = lunar_phase_rate_rad_per_min
                                           * (1.0 + 2.0 * lunar_phase_eccentricity);
    const double maximum_double_solar_phase_rate = 2.0 * maximum_solar_phase_rate;
    const double maximum_double_lunar_phase_rate = 2.0 * maximum_lunar_phase_rate;
    auto fourth_power = [](double value) {
        const double squared = value * value;
        return squared * squared;
    };
    const double solar_second_cosine_coefficient = satrec.sl2 + satrec.sgh2;
    const double solar_second_sine_coefficient = satrec.sl3 + satrec.sgh3;
    const double solar_first_sine_coefficient = satrec.sl4 + satrec.sgh4;
    const double lunar_second_cosine_coefficient = satrec.xl2 + satrec.xgh2;
    const double lunar_second_sine_coefficient = satrec.xl3 + satrec.xgh3;
    const double lunar_first_sine_coefficient = satrec.xl4 + satrec.xgh4;
    double fourth_derivative_bound =
          0.25 * std::hypot(solar_second_cosine_coefficient, solar_second_sine_coefficient)
        * fourth_power(maximum_double_solar_phase_rate)
        + std::fabs(solar_first_sine_coefficient) * fourth_power(maximum_solar_phase_rate)
        + 0.25 * std::hypot(lunar_second_cosine_coefficient, lunar_second_sine_coefficient)
        * fourth_power(maximum_double_lunar_phase_rate)
        + std::fabs(lunar_first_sine_coefficient) * fourth_power(maximum_lunar_phase_rate);
    // The eccentricity channel enters the invariant as 2 * pe, for the reason given in
    // compute_dpper_along_track_angle_correction, so its fourth derivative is added at that weight.
    fourth_derivative_bound += 2.0 * (0.25 * std::hypot(satrec.se2, satrec.se3)
        * fourth_power(maximum_double_solar_phase_rate)
        + 0.25 * std::hypot(satrec.ee2, satrec.e3)
        * fourth_power(maximum_double_lunar_phase_rate));
    // Lagrange remainder for the four-node cubic: |f - P3| <= max|f''''| * max|prod(t - t_i)| / 4!.
    // With nodes at 0, H/3, 2H/3 and H the node product peaks at H^4/81, so the strict divisor
    // would be 4! * 81 = 1944. Using 1728 = 4! * 72 instead keeps the bound 12.5 percent above
    // the strict value, which is the direction a residual budget has to err in.
    double remainder_bound_radians = fourth_derivative_bound
                                   * fourth_power(horizon_minutes) / 1728.0;
    // Below the Lyddane threshold the invariant picks up an inclination-node cross term, which
    // has no cubic fit of its own and is bounded by its excursion instead.
    if (satrec.im < 0.2) {
        auto bounded_half_cycle_excursion = [](double angle_radians) {
            return (angle_radians >= 0.5 * PI) ? 1.0 : std::sin(angle_radians);
        };
        const double solar_inclination_excursion = 0.5 * std::hypot(satrec.si2, satrec.si3)
            * bounded_half_cycle_excursion(maximum_solar_phase_rate * horizon_minutes * 0.5);
        const double lunar_inclination_excursion = 0.5 * std::hypot(satrec.xi2, satrec.xi3)
            * bounded_half_cycle_excursion(maximum_lunar_phase_rate * horizon_minutes * 0.5);
        const double inclination_amplitude =
            0.25 * (std::hypot(satrec.si2, satrec.si3) + std::hypot(satrec.xi2, satrec.xi3))
            + std::fabs(satrec.pinco);
        const double sin_lyddane_threshold = std::sin(0.2);
        remainder_bound_radians += (solar_inclination_excursion + lunar_inclination_excursion)
            * 2.0 * PI * sin_lyddane_threshold
            + inclination_amplitude * std::fabs(satrec.nodedot) * horizon_minutes
            * sin_lyddane_threshold;
    }
    return remainder_bound_radians;
}

// ============================================================================
// Mean-Only Propagation RAII Guard
// ============================================================================

// Restores elsetrec::meanonly on scope exit. An early return from propagate_to_common_epoch
// must not leave the flag set, which would silently restrict every later propagation of this
// object to mean elements.
struct MeanOnlyGuard {
    elsetrec& satrec;
    const int previous_meanonly;
    MeanOnlyGuard(elsetrec& guarded_satrec, int meanonly)
        : satrec(guarded_satrec), previous_meanonly(guarded_satrec.meanonly) {
        satrec.meanonly = meanonly;
    }
    ~MeanOnlyGuard() { satrec.meanonly = previous_meanonly; }
    void set(int meanonly) { satrec.meanonly = meanonly; }
};

// ============================================================================
// Epoch Propagation and Rate Fitting
// ============================================================================

// Propagates an object state to a common reference epoch (t0) and evaluates
// secular rates, drag accelerations, and perturbation bounds across [0, H].
void propagate_to_common_epoch(elsetrec& satrec, double common_epoch_jd,
                               double horizon_minutes, RawInit& initialization) {
    if (initialization.initialization_status != 0) return;

    // Propagates using singly-averaged mean elements (am, em, im, Om, om, mm).
    // State vectors are evaluated only for deep-space orbits to determine the osculating plane.
    const bool requires_state_vectors = (initialization.sgp4_method == 'd');
    MeanOnlyGuard mean_only_guard(satrec, 1);

    const double tle_epoch_julian_date = satrec.jdsatepoch + satrec.jdsatepochF;
    const double common_epoch_offset_minutes =
        (common_epoch_jd - tle_epoch_julian_date) * 1440.0;
    double position_km[3], velocity_km_per_second[3];

    if (!SGP4Funcs::sgp4(satrec, common_epoch_offset_minutes, position_km,
                         velocity_km_per_second) || satrec.error != 0) {
        initialization.initialization_status = satrec.error ? satrec.error : -200;
        return;
    }
    initialization.minutes_from_tle_epoch_to_common_epoch = common_epoch_offset_minutes;
    initialization.semi_major_axis_km = satrec.am * satrec.radiusearthkm;
    initialization.eccentricity = satrec.em;
    initialization.cos_inclination = std::cos(satrec.im);
    initialization.sin_inclination = std::sin(satrec.im);
    const double initial_mean_anomaly_radians = satrec.mm;
    const double initial_argument_of_perigee_radians = satrec.om;
    const double initial_raan_radians = satrec.Om;
    initialization.mean_anomaly_at_common_epoch_radians = initial_mean_anomaly_radians;
    initialization.argument_of_perigee_at_common_epoch_radians =
        initial_argument_of_perigee_radians;
    initialization.raan_at_common_epoch_radians = initial_raan_radians;
    initialization.plane_excursion_bound_radians = 0.0;
    initialization.midpoint_osculating_inclination_radians = 0.0;
    initialization.osculating_raan_at_common_epoch_radians = 0.0;
    initialization.osculating_argument_of_latitude_at_common_epoch_radians = 0.0;

    // Deep-space frame correction: anchoring to the osculating plane, which contains the position
    // vector exactly. Carrying the orientation angles without the matching argument of latitude
    // u_osc shifts the reconstructed position along-track, so both are taken together. Taking them
    // at the horizon midpoint puts the linear drift fit in the middle of [0, H] rather than at one
    // end, which halves the extrapolation distance.
    //
    // Recovers the osculating plane from one state vector. The angular momentum h = r x v is
    // normal to the orbit plane, so its tilt from the z axis is the inclination and its
    // equatorial projection fixes the node: i = acos(h_z / |h|), Omega = atan2(h_x, -h_y).
    // A degenerate state with |h| = 0 returns i = 0 rather than dividing by zero.
    auto extract_orbital_plane = [](const double position_km[3],
                                    const double velocity_km_per_second[3],
                                    double& inclination_radians, double& raan_radians) {
        const double angular_momentum_x = position_km[1] * velocity_km_per_second[2]
                                        - position_km[2] * velocity_km_per_second[1];
        const double angular_momentum_y = position_km[2] * velocity_km_per_second[0]
                                        - position_km[0] * velocity_km_per_second[2];
        const double angular_momentum_z = position_km[0] * velocity_km_per_second[1]
                                        - position_km[1] * velocity_km_per_second[0];
        const double angular_momentum_norm = std::sqrt(
              angular_momentum_x * angular_momentum_x
            + angular_momentum_y * angular_momentum_y
            + angular_momentum_z * angular_momentum_z);
        inclination_radians = (angular_momentum_norm > 0.0)
            ? std::acos(std::fmax(-1.0, std::fmin(1.0,
                angular_momentum_z / angular_momentum_norm))) : 0.0;
        raan_radians = std::atan2(angular_momentum_x, -angular_momentum_y);
    };
    // Measures the argument of latitude: the angle from the ascending node to the object,
    // within the orbit plane. The node line n points at the ascending node in the equatorial
    // plane, and t = h_hat x n completes a right-handed pair lying in the orbit plane, so
    // atan2(r . t, r . n) gives the angle without building a rotation matrix.
    auto argument_of_latitude_in_plane = [](const double position_km[3],
                                            const double velocity_km_per_second[3],
                                            double raan_radians) {
        const double angular_momentum_x = position_km[1] * velocity_km_per_second[2]
                                        - position_km[2] * velocity_km_per_second[1];
        const double angular_momentum_y = position_km[2] * velocity_km_per_second[0]
                                        - position_km[0] * velocity_km_per_second[2];
        const double angular_momentum_z = position_km[0] * velocity_km_per_second[1]
                                        - position_km[1] * velocity_km_per_second[0];
        const double angular_momentum_norm = std::sqrt(
              angular_momentum_x * angular_momentum_x
            + angular_momentum_y * angular_momentum_y
            + angular_momentum_z * angular_momentum_z);
        const double orbit_normal_x = angular_momentum_x / angular_momentum_norm;
        const double orbit_normal_y = angular_momentum_y / angular_momentum_norm;
        const double orbit_normal_z = angular_momentum_z / angular_momentum_norm;
        const double node_line_x = std::cos(raan_radians);
        const double node_line_y = std::sin(raan_radians);
        const double node_line_z = 0.0;
        const double transverse_axis_x = orbit_normal_y * node_line_z - orbit_normal_z * node_line_y;
        const double transverse_axis_y = orbit_normal_z * node_line_x - orbit_normal_x * node_line_z;
        const double transverse_axis_z = orbit_normal_x * node_line_y - orbit_normal_y * node_line_x;
        return std::atan2(position_km[0] * transverse_axis_x + position_km[1] * transverse_axis_y
                        + position_km[2] * transverse_axis_z,
                          position_km[0] * node_line_x + position_km[1] * node_line_y
                        + position_km[2] * node_line_z);
    };
    const bool is_deep_space = (initialization.sgp4_method == 'd');
    double midpoint_inclination_radians = 0.0;
    double midpoint_raan_radians = 0.0;
    double midpoint_argument_of_latitude_radians = 0.0;

    // Near-earth objects get no lunar-solar phase terms at all, since dpper does not run for
    // them. For deep space the cubic fit is preferred and only its remainder is charged to the
    // residual budget. When the fit fails, usually because a sample would not propagate, the
    // coefficients are cleared and the full excursion is charged instead: no model, so the
    // whole swing has to be covered.
    if (satrec.method == 'd') {
        if (fit_dpper_along_track_angle_cubic(satrec, common_epoch_offset_minutes, horizon_minutes,
                            initialization.lunar_solar_phase_linear_coefficient,
                            initialization.lunar_solar_phase_quadratic_coefficient,
                            initialization.lunar_solar_phase_cubic_coefficient)) {
            initialization.lunar_solar_unmodeled_along_track_angle_radians =
                compute_dpper_along_track_cubic_remainder_bound(satrec, horizon_minutes);
        } else {
            initialization.lunar_solar_phase_linear_coefficient =
                initialization.lunar_solar_phase_quadratic_coefficient =
                initialization.lunar_solar_phase_cubic_coefficient = 0.0;
            initialization.lunar_solar_unmodeled_along_track_angle_radians =
                compute_dpper_along_track_excursion_bound(satrec, horizon_minutes);
        }
    } else {
        initialization.lunar_solar_phase_linear_coefficient =
            initialization.lunar_solar_phase_quadratic_coefficient =
            initialization.lunar_solar_phase_cubic_coefficient = 0.0;
        initialization.lunar_solar_unmodeled_along_track_angle_radians = 0.0;
    }

    // State vector evaluation for deep-space orbits to extract osculating elements at anchors.
    if (requires_state_vectors) mean_only_guard.set(0);
    initialization.eccentricity_excursion_bound = 0.0;
    // Plane excursion is charged through the combined inclination/node bound for deep-space
    // objects and through the J2 short-period drift bound for near-earth objects. The separate
    // inclination-only contribution therefore remains zero.
    initialization.inclination_excursion_bound_radians = 0.0;
    double anchor_times_minutes[4];
    int anchor_count = 0;
    double anchor_mean_anomalies_radians[4] = {0.0, 0.0, 0.0, 0.0};
    for (int anchor_quarter_index = 1; anchor_quarter_index <= 3; ++anchor_quarter_index) {
        double propagation_time_minutes = common_epoch_offset_minutes
                                        + horizon_minutes * (double)anchor_quarter_index * 0.25;
        if (!SGP4Funcs::sgp4(satrec, propagation_time_minutes, position_km,
                             velocity_km_per_second) || satrec.error != 0) {
            initialization.initialization_status = satrec.error ? satrec.error : -202;
            return;
        }
        // Time and mean anomaly samples for unwrapped endpoint rate fit.
        anchor_times_minutes[anchor_count] = horizon_minutes * (double)anchor_quarter_index * 0.25;
        anchor_mean_anomalies_radians[anchor_count] = satrec.mm;
        // Osculating plane orientation is extracted at the horizon midpoint (H / 2) for deep-space orbits.
        if (is_deep_space && anchor_quarter_index == 2) {
            extract_orbital_plane(position_km, velocity_km_per_second,
                                  midpoint_inclination_radians, midpoint_raan_radians);
            midpoint_argument_of_latitude_radians = argument_of_latitude_in_plane(
                position_km, velocity_km_per_second, midpoint_raan_radians);
        }
        ++anchor_count;
    }

    if (!SGP4Funcs::sgp4(satrec, common_epoch_offset_minutes + horizon_minutes,
                         position_km, velocity_km_per_second) || satrec.error != 0) {
        initialization.initialization_status = satrec.error ? satrec.error : -201;
        return;
    }

    // Determines the maximum eccentricity excursion over the integration horizon.
    // Relies on bounding the individual analytical components of the SGP4 eccentricity equation.
    // The deep-space secular variation and basic drag terms are linear, bounded exactly as |coeff|*H.
    // The short-period oscillatory term driven by cc5 is bounded using the absolute amplitude limit.
    {
        const double absolute_bstar = std::fabs(satrec.bstar);
        double eccentricity_excursion_bound = absolute_bstar * std::fabs(satrec.cc4)
                                             * horizon_minutes;
        if (satrec.method == 'd') {
            eccentricity_excursion_bound += std::fabs(satrec.dedt) * horizon_minutes;
        }
        if (satrec.isimp != 1) {
            eccentricity_excursion_bound += 2.0 * absolute_bstar * std::fabs(satrec.cc5);
        }
        initialization.eccentricity_excursion_bound = eccentricity_excursion_bound;
    }
    anchor_times_minutes[anchor_count] = horizon_minutes;
    anchor_mean_anomalies_radians[anchor_count] = satrec.mm;
    ++anchor_count;
    auto wrapped_angle_difference = [](double angle_radians, double reference_radians) {
        double difference_radians = std::fmod(angle_radians - reference_radians, 2.0 * PI);
        if (difference_radians >  PI) difference_radians -= 2.0 * PI;
        if (difference_radians < -PI) difference_radians += 2.0 * PI;
        return difference_radians;
    };

    // The mean anomaly is modeled as M(t) = M0 + M_dot*t + 0.5*M_ddot*t^2, where the quadratic
    // term is SGP4's own secular drag drift (n0 * t2cof * t^2). Because that drag term is
    // evaluated up front relative to the epoch origin, the fitted M_dot only has to absorb what
    // the model does not already carry, which keeps the residual well below a half cycle and
    // leaves the unwrapping below unambiguous.
    const double epoch_offset_minutes = common_epoch_offset_minutes;
    const double epoch_offset_squared_minutes2 = epoch_offset_minutes * epoch_offset_minutes;
    const double epoch_offset_cubed_minutes3 = epoch_offset_squared_minutes2 * epoch_offset_minutes;
    const double fitted_mean_anomaly_acceleration_rad_per_min2 =
        2.0 * initialization.unkozai_mean_motion_rad_per_min
        * (initialization.sgp4_phase_quadratic_coefficient_per_min2
           + 3.0 * epoch_offset_minutes * initialization.sgp4_phase_cubic_coefficient_per_min3
           + 6.0 * epoch_offset_squared_minutes2 * initialization.sgp4_phase_quartic_coefficient_per_min4
           + 10.0 * epoch_offset_cubed_minutes3 * initialization.sgp4_phase_quintic_coefficient_per_min5);

    // Sequentially unwraps the mean anomaly residual across intermediate anchors
    // to prevent phase folding when drift exceeds pi radians.
    {
        double accumulated_phase_residual_radians = 0.0;
        double previous_folded_residual_radians = 0.0;
        for (int anchor_index = 0; anchor_index < anchor_count; ++anchor_index) {
            const double anchor_time_minutes = anchor_times_minutes[anchor_index];
            const double modeled_mean_anomaly_radians = initial_mean_anomaly_radians
                + initialization.mean_anomaly_rate_rad_per_min * anchor_time_minutes
                + 0.5 * fitted_mean_anomaly_acceleration_rad_per_min2
                * anchor_time_minutes * anchor_time_minutes;
            const double folded_residual_radians = wrapped_angle_difference(
                anchor_mean_anomalies_radians[anchor_index], modeled_mean_anomaly_radians);
            double unwrapped_residual_step_radians = folded_residual_radians
                                                    - previous_folded_residual_radians;
            unwrapped_residual_step_radians -= 2.0 * PI * std::rint(
                unwrapped_residual_step_radians / (2.0 * PI));
            accumulated_phase_residual_radians += unwrapped_residual_step_radians;
            previous_folded_residual_radians = folded_residual_radians;
        }
        initialization.mean_anomaly_rate_rad_per_min +=
            accumulated_phase_residual_radians / horizon_minutes;
    }
    initialization.argument_of_perigee_rate_rad_per_min += wrapped_angle_difference(
        satrec.om, initial_argument_of_perigee_radians
                 + initialization.argument_of_perigee_rate_rad_per_min * horizon_minutes)
        / horizon_minutes;
    initialization.raan_rate_rad_per_min += wrapped_angle_difference(
        satrec.Om, initial_raan_radians + initialization.raan_rate_rad_per_min * horizon_minutes)
        / horizon_minutes;

    // Projects the osculating reference parameters from the midpoint anchor back to the
    // initialization epoch t0 using the secular rates fitted from the horizon anchors.
    if (is_deep_space) {
        const double midpoint_time_minutes = 0.5 * horizon_minutes;
        initialization.midpoint_osculating_inclination_radians = midpoint_inclination_radians;
        initialization.osculating_raan_at_common_epoch_radians = midpoint_raan_radians
            - initialization.raan_rate_rad_per_min * midpoint_time_minutes;
        initialization.osculating_argument_of_latitude_at_common_epoch_radians =
            midpoint_argument_of_latitude_radians
            - (initialization.mean_anomaly_rate_rad_per_min
               + initialization.argument_of_perigee_rate_rad_per_min) * midpoint_time_minutes;
        initialization.cos_inclination = std::cos(midpoint_inclination_radians);
        initialization.sin_inclination = std::sin(midpoint_inclination_radians);
        // Bounds the unmodeled deep-space out-of-plane perturbation. The short-period J2
        // variation is handled the same way for every orbit class and is excluded here, so what
        // remains is the lunar-solar periodic excursion (pinc, ph), bounded above.
        initialization.plane_excursion_bound_radians =
            compute_dpper_plane_excursion_bound(satrec, horizon_minutes);
    }
}
