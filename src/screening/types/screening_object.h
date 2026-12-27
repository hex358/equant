// ============================================================================
// K2 and K3 Per-Object Working Sets
// ============================================================================

// K2 gathers its compact pair-screening record per survivor pair. K3 reads separate state and
// harmonic tables only for emitted candidate arcs, keeping them outside K2's random-read record.
#pragma once

#include "arc.h"

namespace screening {

// ============================================================================
// K2 Screening Object
// ============================================================================
// Per-object AoS cache, packed from SoA descriptors by prepare_k2_objects_into.
// Gathered per surviving candidate pair by (object_a_index, object_b_index).
//
// Unused harmonic coefficient slots beyond the retained harmonic count K are
// zeroed at pack time, allowing downstream kernels to execute a uniform fixed
// loop across harmonics without divergence within a warp.
//
// higher_harmonic_margin_km accumulates truncation error for harmonics k >= 2,
// precomputed once per object to avoid repeated summation during pair screening.
//
// Mean anomaly phases and secular rates are stored as double-single high/low
// limbs to preserve small relative differences under co-orbital subtraction.
struct alignas(16) K2ScreeningObject {
    // K2 gathers this structure for every surviving pair, so it contains only
    // fields required by pair screening. K3-only state is stored separately and
    // gathered per candidate arc to keep the K2 random-read footprint compact.
    //
    // Indexed [anchor][component]. The first index selects one of the three times at which the
    // orbital frame is evaluated exactly -- t = 0, H/2, H -- and the second an inertial axis
    // (x, y, z). Together the three arrays hold the position decomposition
    //     r(t) = offset + cosine * cos(M) + sine * sin(M)
    // in inertial axes at that anchor, so later stages interpolate a parabola through the three
    // anchors per component instead of rebuilding the frame at every cycle.
    float anchor_offset_vector_km[3][3];   // mean-anomaly-independent part of r
    float anchor_cosine_vector_km[3][3];   // coefficient of cos(mean anomaly)
    float anchor_sine_vector_km[3][3];     // coefficient of sin(mean anomaly)

    // Dominant harmonic in the perifocal frame, before rotation into inertial axes. Its
    // magnitude is frame invariant, so it is reused directly as a scalar bound without needing
    // an anchor-by-anchor value.
    float perifocal_offset_x_km;
    float perifocal_offset_y_km;

    // Secular frame rates. The perigee rate is stored net of the mean anomaly rate: the
    // argument of latitude satisfies u = omega + M, so omega_dot = u_dot - M_dot, and it is
    // that difference the anchor evaluation above consumes.
    float argument_of_perigee_rate_rad_per_min;
    float nodal_precession_rate_rad_per_min;

    // Mean anomaly phase and rate, each split into high and low limbs. Co-orbital pairs agree
    // in these to a few parts in 10^7, so their difference is formed limb-wise: the high parts
    // subtract exactly and the low parts carry the correction that single precision would lose.
    float initial_mean_anomaly_high_radians;
    float initial_mean_anomaly_low_radians;
    float mean_anomaly_rate_high_rad_per_min;
    float mean_anomaly_rate_low_rad_per_min;

    // Secular drag phase, as the polynomial added to M0 + M_dot*t. The quadratic coefficient is
    // stored pre-halved so evaluation is a plain Horner step with no factor to reapply.
    float half_mean_anomaly_acceleration_rad_per_min2;
    float cubic_phase_coefficient_rad_per_min3;
    float quartic_phase_coefficient_rad_per_min4;
    float quintic_phase_coefficient_rad_per_min5;

    // Mean squared norm of the first-harmonic position term:
    // S = 0.5 * (|Vc|^2 + |Vs|^2).
    float fundamental_harmonic_energy_km2;

    // Orbit-averaged |r|^2, the constant term of the squared-distance expansion. Frame
    // invariant, so unlike the anchor arrays it needs no interpolation.
    float orbit_average_position_norm_squared_km2;

    // The two conservative margins added to the physical threshold before screening. Both are
    // upper bounds and both only widen the emitted set.
    float screening_residual_radius_km;   // modeling residual against the reference propagator
    float higher_harmonic_margin_km;      // summed magnitude of every harmonic above k=1

    // Amplitude of the 2M self-harmonic of |r|^2. The km2 suffix is the unit of the quantity
    // whose amplitude this is, not an indication that the value is squared: it is formed as a
    // hypotenuse of two km^2 terms and is subtracted directly from the squared-distance bound,
    // so it must not be squared again at the use site.
    float double_mean_anomaly_self_harmonic_amplitude_km2;
};

// K2 reads this block-local table at pair-dependent indices, so a compact record improves L2
// residency. A block-pair gathers both blocks: at the 176-byte cap the working set occupies at
// most 352 * objects_per_block bytes, in addition to the queues selected by the scheduler.
static_assert(sizeof(K2ScreeningObject) <= 176, "K2 screening object holds only the pair-screening working set");

// ============================================================================
// K3 Confirmation Object
// ============================================================================
// Object state required exclusively during K3 confirmation.
// Stored in a parallel table indexed by object slot and gathered per candidate arc
// rather than per screened pair, avoiding cache footprint inflation in K2.
struct alignas(16) K3ConfirmationObject {
    double mean_anomaly_rate_rad_per_min;
    float x_cosine_harmonic_km;
    float y_cosine_harmonic_km;
    float x_sine_harmonic_km;
    float y_sine_harmonic_km;
    float initial_argument_of_perigee_radians;
    float initial_raan_radians;
    float cos_inclination;
    float sin_inclination;
    float inclination_rate_rad_per_min;
    float midpoint_inclination_offset_radians;
    float raan_quadratic_coefficient_rad_per_min2;
    float raan_endpoint_slope_rad_per_min;
    float cubic_endpoint_cancellation_rad_per_min;
    float out_of_plane_amplitude_km;
    float k3_residual_radius_km;
};

static_assert(sizeof(K3ConfirmationObject) <= 80, "K3 confirmation object must fit five 16 B loads");

// ============================================================================
// K3 Harmonic Corrections
// ============================================================================
// k=2 in-plane Fourier harmonics and J3 drift state, held in a parallel table
// gathered per candidate arc. Sized at 32 bytes and 16-byte aligned, so each
// per-arc gather is exactly two 16-byte vector loads.
struct alignas(16) K3HarmonicCorrections {
    float x_cosine_second_harmonic_km;
    float y_cosine_second_harmonic_km;
    float x_sine_second_harmonic_km;
    float y_sine_second_harmonic_km;
    float higher_harmonic_margin_km;
    float j3_amplitude_km;
    float j3_cos_initial_argument_km;
    float j3_sin_initial_argument_km;
};

// ============================================================================
// Numerical Thresholds and Physical Bounds
// ============================================================================
// Maximum allowable 3-point parabolic interpolation relative error for gating the
// tight completing-the-square bound. If interpolation error exceeds this threshold,
// the screener falls back to the conservative loose mode sum.
constexpr float MAX_TIGHT_INTERPOLATION_RELATIVE_ERROR = 1e-4f;

// Mode ratio thresholds detecting degenerate two-wave peel geometry, such as co-orbital pairs
// where one of the two beat modes vanishes. A pair failing either test is routed to a
// PersistentArc spanning the whole horizon [0, H], which cannot drop a cycle.
//
// The two are not symmetric because the modes are not interchangeable. The sigma mode sets the
// cycle lattice the arcs are placed on, so it only has to be non-zero for that lattice to exist:
// 1e-4 is a division guard. The psi mode is the one the arc width is solved from, and a psi
// amplitude far below sigma leaves the alignment angle poorly determined however exactly it is
// computed, so that test rejects much earlier at 0.05.
constexpr float MIN_SIGMA_TO_PSI_MODE_RATIO = 1e-4f;
constexpr float MIN_PSI_TO_SIGMA_MODE_RATIO = 0.05f;

// Shortest orbital period any catalogue object can have, used to cap the fast-cycle count over
// [0, H] without a division. The sigma mode advances at M_dot_A + M_dot_B, so it turns at up to
// twice the rate of a single object, which is where the factor of 2 at the use site comes from.
constexpr double MINIMUM_ORBIT_PERIOD_MINUTES = 84.0;

// Slack added to that cap. The cycle range is widened by one index at each end before counting,
// and the drag phase shifts the lattice slightly off a uniform spacing, so the count can exceed
// the ideal figure by a few. The guard covers that without letting a genuine runaway through:
// a pair whose count still exceeds the cap is handed to the persistent path rather than clamped.
constexpr int FAST_CYCLE_COUNT_GUARD = 16;

}  // namespace screening
