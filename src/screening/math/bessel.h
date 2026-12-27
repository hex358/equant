// ============================================================================
// Fourier-Bessel Expansion of the Kepler Ellipse
// ============================================================================

// For one orbit (semi-major axis a, eccentricity e) this computes the analytic
// Fourier coefficients of the perifocal position clocked by the mean anomaly M:
//
//     x_p(E) = a*(cos E - e),   y_p(E) = a*sqrt(1 - e^2)*sin E,   M = E - e*sin E
//
//     x_p(M) = Re sum_{k >= 0} X_k e^{ikM},   y_p(M) = Re sum_{k >= 0} Y_k e^{ikM}
//
// X_k and Y_k are the one-sided coefficients of the two real signals x_p and y_p.
// Each is integrated over a uniform grid in eccentric anomaly. The inner loop runs
// in FP32 and resolves amplitudes to roughly 1e-5 relative error; HARM_GUARD absorbs
// that error where harmonics are retained or dropped.
#pragma once

#include <cmath>

#include "../types/constants.h"

namespace screening {

// ============================================================================
// Fourier-Bessel Coefficients
// ============================================================================
// Writes X_k and Y_k for k = 0 .. highest_harmonic into the four output arrays.
// Cost is O(highest_harmonic * N_E) per object, O(N) across the catalogue.
HD inline void compute_fourier_bessel_coefficients(
        double semi_major_axis_km, double eccentricity, int highest_harmonic,
        double* x_real, double* x_imaginary, double* y_real, double* y_imaginary) {
    const float minor_axis_ratio = sqrtf(1.0f - (float)eccentricity * (float)eccentricity);
    const float eccentric_anomaly_step_radians = (float)TWO_PI / (float)N_E;
    for (int harmonic_index = 0; harmonic_index <= highest_harmonic; ++harmonic_index) {
        x_real[harmonic_index] = x_imaginary[harmonic_index] = y_real[harmonic_index] = y_imaginary[harmonic_index] = 0.0;
    }

    float semi_major_axis_fp32_km = (float)semi_major_axis_km;
    float eccentricity_fp32 = (float)eccentricity;

    // The coefficients are integrals over M, but the quadrature grid is uniform in E, because
    // E is what gives x_p and y_p in closed form while inverting Kepler's equation for E(M) at
    // every node would not. Kepler's equation supplies M(E) directly, and the change of variable
    // dM = (1 - e*cos E) dE is the Jacobian each sample is weighted by below.
    for (int sample_index = 0; sample_index < N_E; ++sample_index) {
        const float eccentric_anomaly_radians = sample_index * eccentric_anomaly_step_radians;
        float sin_eccentric_anomaly, cos_eccentric_anomaly;
#ifdef __CUDA_ARCH__
        __sincosf(eccentric_anomaly_radians, &sin_eccentric_anomaly, &cos_eccentric_anomaly);
#else
        sin_eccentric_anomaly = sinf(eccentric_anomaly_radians);
        cos_eccentric_anomaly = cosf(eccentric_anomaly_radians);
#endif
        const float mean_anomaly_radians = eccentric_anomaly_radians - eccentricity_fp32 * sin_eccentric_anomaly;
        const float anomaly_jacobian = 1.0f - eccentricity_fp32 * cos_eccentric_anomaly;
        const float perifocal_x_km = semi_major_axis_fp32_km * (cos_eccentric_anomaly - eccentricity_fp32);
        const float perifocal_y_km = semi_major_axis_fp32_km * minor_axis_ratio * sin_eccentric_anomaly;

        float harmonic_step_real, harmonic_step_imaginary;
#ifdef __CUDA_ARCH__
        __sincosf(-mean_anomaly_radians, &harmonic_step_imaginary, &harmonic_step_real);
#else
        harmonic_step_real = cosf(-mean_anomaly_radians);
        harmonic_step_imaginary = sinf(-mean_anomaly_radians);
#endif
        float harmonic_real = 1.0f, harmonic_imaginary = 0.0f;

        // Advances the phasor e^{-ikM} by one complex multiply per harmonic instead of
        // calling sincos for each k. Every contribution carries the Jacobian dM/dE.
        for (int harmonic_index = 0; harmonic_index <= highest_harmonic; ++harmonic_index) {
            x_real[harmonic_index] += (double)(perifocal_x_km * harmonic_real * anomaly_jacobian);
            x_imaginary[harmonic_index] += (double)(perifocal_x_km * harmonic_imaginary * anomaly_jacobian);
            y_real[harmonic_index] += (double)(perifocal_y_km * harmonic_real * anomaly_jacobian);
            y_imaginary[harmonic_index] += (double)(perifocal_y_km * harmonic_imaginary * anomaly_jacobian);

            float next_harmonic_real = harmonic_real * harmonic_step_real - harmonic_imaginary * harmonic_step_imaginary;
            float next_harmonic_imaginary = harmonic_real * harmonic_step_imaginary + harmonic_imaginary * harmonic_step_real;
            harmonic_real = next_harmonic_real;
            harmonic_imaginary = next_harmonic_imaginary;
        }
    }

    // Normalizes the quadrature sums into coefficients. The factor of 2 on every k >= 1 is the
    // one-sided convention: a real signal's spectrum is symmetric, so folding the negative
    // frequency onto the positive one doubles each oscillating coefficient, while the k=0 term
    // has no partner to fold and keeps the plain mean.
    const double quadrature_normalization = 1.0 / (double)N_E;
    for (int harmonic_index = 0; harmonic_index <= highest_harmonic; ++harmonic_index) {
        const double coefficient_scale = (harmonic_index == 0) ? quadrature_normalization : 2.0 * quadrature_normalization;
        x_real[harmonic_index] *= coefficient_scale;
        x_imaginary[harmonic_index] *= coefficient_scale;
        y_real[harmonic_index] *= coefficient_scale;
        y_imaginary[harmonic_index] *= coefficient_scale;
    }
}

// ============================================================================
// Harmonic Amplitude
// ============================================================================
// Position amplitude of harmonic k (km): the radius of the 2D ellipse that the
// k-th harmonic traces as M advances, bounded by sqrt(|X_k|^2 + |Y_k|^2). For small e:
//   A_1 approx a*sqrt(2), A_2 approx 0.707*a*e, A_k approx a*(e/2)^(k-1)/(k-1)! (factorial decay).
HD inline double harmonic_amplitude(double x_real, double x_imaginary,
                                    double y_real, double y_imaginary) {
    return sqrt(x_real * x_real + x_imaginary * x_imaginary + y_real * y_real + y_imaginary * y_imaginary);
}

// ============================================================================
// Harmonic Retention Bucket
// ============================================================================
// Returns the number of oscillating harmonics to keep, K = highest k (>= 1) whose
// amplitude exceeds tolerance_km. If K exceeds K_MAX, returns K_MAX+1 to signal ROUTE.
HD inline int choose_retained_harmonic_count(const double* harmonic_amplitudes_km,
                                             double tolerance_km) {
    // Widens the threshold by the guard band, so a harmonic sitting within FP32
    // quadrature noise of tolerance_km is retained rather than dropped.
    const double guarded_retention_tolerance_km = tolerance_km * (1.0 - HARM_GUARD);
    int retained_harmonic_count = 1;            // the fundamental is always kept
    for (int harmonic_index = 2; harmonic_index <= N_TAIL; ++harmonic_index)
        if (harmonic_amplitudes_km[harmonic_index] > guarded_retention_tolerance_km)
            retained_harmonic_count = harmonic_index;
    if (retained_harmonic_count > K_MAX) return K_MAX + 1;
    return retained_harmonic_count;
}

// ============================================================================
// Truncation Margin
// ============================================================================
// Evaluates the truncation-tail contribution to delta: the sum of dropped harmonic
// amplitudes (k = K+1 .. N_TAIL) plus an analytic geometric bound on the factorially
// decaying tail beyond N_TAIL. The result over-estimates the true tail.
HD inline double compute_truncation_margin_km(const double* harmonic_amplitudes_km,
                                              int retained_harmonic_count,
                                              double semi_major_axis_km,
                                              double eccentricity) {
    double truncation_margin_km = 0.0;
    for (int harmonic_index = retained_harmonic_count + 1; harmonic_index <= N_TAIL; ++harmonic_index)
        truncation_margin_km += harmonic_amplitudes_km[harmonic_index];
    // Bounds the remaining infinite series. For a Kepler ellipse the harmonic amplitudes
    // decay factorially, A_k approx a*(e/2)^(k-1)/(k-1)!, so successive terms shrink by at
    // most (e/2)/k and the tail sums as a geometric series:
    //     sum_{k>N_TAIL} A_k <= a * (e/2)^N_TAIL / N_TAIL! * 1 / (1 - (e/2)/(N_TAIL+1))
    // Evaluating this in closed form avoids reading the higher-order amplitudes, which sit
    // below the quadrature noise floor. The expression stays finite for all e < 1.
    {
        double first_omitted_amplitude_km = semi_major_axis_km;
        double tail_factorial = 1.0;
        for (int harmonic_index = 1; harmonic_index <= N_TAIL; ++harmonic_index) {
            first_omitted_amplitude_km *= 0.5 * eccentricity;
            tail_factorial *= (double)harmonic_index;
        }
        const double tail_geometric_ratio = (0.5 * eccentricity) / (double)(N_TAIL + 1);
        truncation_margin_km += (first_omitted_amplitude_km / tail_factorial) / (1.0 - (tail_geometric_ratio < 0.9 ? tail_geometric_ratio : 0.9));
    }
    // Inflates the margin by the guard band so it still over-estimates after the FP32
    // quadrature error in the amplitudes above.
    return truncation_margin_km * (1.0 + HARM_GUARD);
}

}  // namespace screening
