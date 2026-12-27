// ============================================================================
// K2 Two-Wave Algebraic Peel Vector and Trigonometric Primitives
// ============================================================================

#pragma once

#include "../types/screening_object.h"

namespace screening {

// ============================================================================
// Fast Approximate Atan2
// ============================================================================
// Evaluates a degree-7 odd polynomial approximation to atan2(y, x) with quadrant reduction.
// Measured against atan over the reduced ratio's [0, 1] range its maximum error is 2.0e-4 rad.
// That is twenty times the error of approximate_harmonic_minimum_phase in
// src/screening/math/tca.cuh, but this one only sets a mode phase that later enters an arc bound
// already padded well past 2e-4 rad, while K3's refinement resolves a time of closest approach.
__device__ __forceinline__ float approximate_atan2_radians(float vertical_component, float horizontal_component) {
    float absolute_x = fabsf(horizontal_component);
    float absolute_y = fabsf(vertical_component);
    // Dividing the smaller magnitude by the larger confines the ratio to [0, 1], the interval
    // the polynomial below is fitted over. The added 1e-30f keeps a pair of zero components
    // from dividing by zero.
    float maximum_magnitude = fmaxf(absolute_x, absolute_y);
    float minimum_magnitude = fminf(absolute_x, absolute_y);
    float reduced_ratio = __fdividef(minimum_magnitude, maximum_magnitude + 1e-30f);
    float ratio_squared = reduced_ratio * reduced_ratio;
    float approximate_angle_radians = ((-0.0464964749f * ratio_squared + 0.15931422f) * ratio_squared
        - 0.327622764f) * ratio_squared * reduced_ratio + reduced_ratio;
    if (absolute_y > absolute_x) approximate_angle_radians = 1.57079637f - approximate_angle_radians;
    if (horizontal_component < 0.0f) approximate_angle_radians = 3.14159274f - approximate_angle_radians;
    return (vertical_component < 0.0f) ? -approximate_angle_radians : approximate_angle_radians;
}

// ============================================================================
// 2D Hypotenuse
// ============================================================================
// Evaluates the 2D Euclidean norm sqrt(x^2 + y^2). Orbital coordinates and mode
// amplitudes are bounded well below FP32 overflow limits, allowing direct evaluation
// via sqrtf without branching overhead.
__device__ __forceinline__ float hypotenuse_2d(float first_component, float second_component) {
    return sqrtf(first_component * first_component + second_component * second_component);
}

}  // namespace screening
