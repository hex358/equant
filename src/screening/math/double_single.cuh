// ============================================================================
// Double-Single Arithmetic Primitives
// ============================================================================

#pragma once

#include <cmath>

#include "../types/constants.h"

namespace screening {

// The transformations below are exact only if every operation rounds exactly once, as written.
// nvcc's default FMA contraction breaks that: it may fuse the product that forms product_high
// into a later addition that consumes it, so the sum is formed from the unrounded product while
// the error terms assume the rounded one, and the low limb is lost. Measured on the K3 phase
// reduction this left an error of half an FP32 ulp of the unreduced phase, about 3e-5 rad after
// a week. The _rn intrinsics are never contracted, which pins each step to one rounding.
#ifdef __CUDA_ARCH__
#define DS_MUL(a, b) __fmul_rn((a), (b))
#define DS_ADD(a, b) __fadd_rn((a), (b))
#define DS_SUB(a, b) __fsub_rn((a), (b))
#else
#define DS_MUL(a, b) ((a) * (b))
#define DS_ADD(a, b) ((a) + (b))
#define DS_SUB(a, b) ((a) - (b))
#endif

// Error-free product split using an explicit FMA.
// Computes the exact FP32 product in product_high and the exact rounding error in
// product_low (product_low = fma(left, right, -product_high)), forming a double-single limb pair.
HD inline void double_single_multiply(
    float left_value,
    float right_value,
    float& product_high,
    float& product_low) {
    product_high = DS_MUL(left_value, right_value);
#ifdef __CUDA_ARCH__
    product_low = __fmaf_rn(left_value, right_value, -product_high);
#else
    product_low = fmaf(left_value, right_value, -product_high);
#endif
}

// Double-single addition via Knuth two-sum with error compensation.
// Preserves low-order precision across cancellations without requiring FP64 arithmetic.
HD inline void double_single_add(
    float left_high,
    float left_low,
    float right_high,
    float right_low,
    float& sum_high,
    float& sum_low) {
    float leading_sum = DS_ADD(left_high, right_high);
    float recovered_right = DS_SUB(leading_sum, left_high);
    float leading_error = DS_ADD(DS_SUB(left_high, DS_SUB(leading_sum, recovered_right)),
                                 DS_SUB(right_high, recovered_right));
    float trailing_sum = DS_ADD(left_low, right_low);
    float combined_error = DS_ADD(leading_error, trailing_sum);
    sum_high = DS_ADD(leading_sum, combined_error);
    sum_low = DS_SUB(combined_error, DS_SUB(sum_high, leading_sum));
}

#undef DS_MUL
#undef DS_ADD
#undef DS_SUB

}  // namespace screening
