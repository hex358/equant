// ============================================================================
// Pipeline Constants, Gravitational Models, and Type Aliases
// ============================================================================

#pragma once

// CUDA builds expose shared math helpers to host and device code; host-only tools use the same
// headers with the CUDA annotations removed.
#if defined(__CUDACC__)
  #define HD __host__ __device__
#else
  #define HD
#endif

namespace screening {

using KilometersF = float;
using RadiansD = double;

// ============================================================================
// Compile-Time Dimensional and Harmonic Constants
// ============================================================================

// K_MAX - highest oscillating mean-anomaly harmonic retained (k = 1..K_MAX).
//         k=1 is the fundamental; k>=2 are eccentricity harmonics. Raising it is an ablation:
//         objects needing more harmonics than this are routed, so it bounds that share.
constexpr int    K_MAX      = 3;

// N_HARM - number of stored harmonics per object, indexed by physical harmonic
//          number k = 0..K_MAX. k=0 is the constant center-offset vector.
constexpr int    N_HARM     = K_MAX + 1;       // stored k = 0, 1, 2, 3

// N_TAIL - extra harmonic used to bound the truncation tail in residual radius delta.
constexpr int    N_TAIL     = K_MAX + 2;

// N_E - number of eccentric anomaly quadrature samples for Fourier-Bessel projection.
constexpr int    N_E        = 128;

// HARM_GUARD - relative guard band on harmonic-amplitude threshold decisions.
// Fourier-Bessel projection runs in FP32 with N_E=128 quadrature, carrying approx 1e-6..1e-5
// relative numerical error. This guard forces threshold decisions to round conservatively
// by retaining borderline harmonics and inflating the truncation residual.
constexpr double HARM_GUARD = 1e-3;

// D_WAMP_RESID - fraction of modeled out-of-plane 1u wave amplitude retained in
// the K3 residual radius delta_3 to absorb FP32 rounding and intra-cycle latitude drift.
constexpr double D_WAMP_RESID = 0.15;

// D_J3_RESID - fraction of J3 long-period drift bound retained in delta_3 after
// explicit evaluation in K3, covering first-order Keplerian mapping and true-to-mean anomaly projection.
constexpr double D_J3_RESID = 0.02;

// ============================================================================
// WGS-72 Gravitational Constants
// ============================================================================

// WGS-72 gravitational model constants matching SGP4 (wgs72 mode).
// Earth equatorial radius in kilometers.
constexpr double R_EARTH_KM = 6378.135;

// Earth second zonal harmonic (J2) under WGS-72.
constexpr double J2_WGS72   = 0.001082616;

// Earth third zonal harmonic (J3) under WGS-72.
constexpr double J3_WGS72   = -0.00000253881;

// J3OJ2 - J3 / J2 ratio for long-period eccentricity perturbations.
constexpr double J3OJ2      = J3_WGS72 / J2_WGS72;

// ============================================================================
// Mathematical Constants
// ============================================================================

constexpr double PI     = 3.14159265358979323846;
constexpr double TWO_PI = 2.0 * PI;
constexpr double INV_TWO_PI = 1.0 / TWO_PI;

// INV_SQRT_2 - 1.0 / sqrt(2.0).
// Explicit literal preserves the exact IEEE binary64 representation.
constexpr double INV_SQRT_2 = 0.70710678118654752440;

// ============================================================================
// Polynomial Chord Factors and CUDA Phase Window Constants
// ============================================================================

// Maximum normalized excursion of t^k from the chord joining its values at t=0 and t=1, that is
// max |t^k - t| over [0, 1]. Setting the derivative to zero puts the extremum at t = k^(-1/(k-1)),
// where the excursion is (k-1) * k^(-k/(k-1)):
//   k=2  1/4                     = 0.25
//   k=3  2/(3*sqrt(3))           = 0.384900
//   k=4  3/(4 * 4^(1/3))         = 0.472470
//   k=5  4/(5 * 5^(1/4))         = 0.534992
// These scale drag terms into a phase window that has to enclose the true excursion, so the
// quartic and quintic are stored rounded up. The quadratic is exact. The cubic is stored 2e-7
// below its exact value, a relative shortfall of 5e-7 on that one term of the window.
constexpr double QUADRATIC_ENDPOINT_CHORD_FACTOR = 0.25;
constexpr double CUBIC_ENDPOINT_CHORD_FACTOR     = 0.3849;
constexpr double QUARTIC_ENDPOINT_CHORD_FACTOR   = 0.4725;
constexpr double QUINTIC_ENDPOINT_CHORD_FACTOR   = 0.5350;

// FP32 forms consumed by the K1 CUDA kernels. Kept separately typed: using
// the FP64 constants above would promote intermediate arithmetic to double.
constexpr float K1_CUBIC_PHASE_WINDOW_FACTOR   = 0.3849f;
constexpr float K1_QUARTIC_PHASE_WINDOW_FACTOR = 0.4725f;
constexpr float K1_QUINTIC_PHASE_WINDOW_FACTOR = 0.5350f;

}  // namespace screening
