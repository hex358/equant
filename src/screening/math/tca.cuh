// ============================================================================
// K3 TCA Polynomial and Harmonic Refinement Primitives
// ============================================================================

#pragma once

#include "../types/screening_object.h"

namespace screening {

// ============================================================================
// Dominant-Harmonic Minimum Phase Estimation
// ============================================================================
// Branchless atan2 approximation for the dominant-harmonic TCA refinement step.
// Evaluates an odd degree-9 polynomial, five coefficients in u^2, over the range-reduced ratio
// u = min(|y|, |x|) / max(|y|, |x|) in [0, 1]. Measured against atan over that interval its
// maximum error is 1.1e-5 rad. Taking the ratio of the smaller magnitude to the larger is what
// confines u to [0, 1], where the fit is valid; the denominator is floored at 1e-30f so a pair
// of zero components divides safely, and the quadrant adjustments below map the result back to
// (-pi, pi].
__device__ __forceinline__ float approximate_harmonic_minimum_phase(
    float sine_like_component,
    float cosine_like_component) {
    const float absolute_y = fabsf(sine_like_component);
    const float absolute_x = fabsf(cosine_like_component);
    const float maximum_magnitude = fmaxf(absolute_y, absolute_x);
    const float minimum_magnitude = fminf(absolute_y, absolute_x);
    const float reduced_ratio = __fdividef(
        minimum_magnitude,
        fmaxf(maximum_magnitude, 1e-30f));
    const float ratio_squared = reduced_ratio * reduced_ratio;
    float phase_angle = reduced_ratio * (
        0.99986600f + ratio_squared * (
            -0.33029950f + ratio_squared * (
                0.18014100f + ratio_squared * (
                    -0.08513300f + ratio_squared * 0.02083510f))));
    phase_angle = (absolute_y > absolute_x) ? (1.57079633f - phase_angle) : phase_angle;
    phase_angle = (cosine_like_component < 0.0f) ? (3.14159265f - phase_angle) : phase_angle;
    return (sine_like_component < 0.0f) ? -phase_angle : phase_angle;
}

}  // namespace screening
