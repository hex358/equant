// ============================================================================
// K2 Two-Wave Peel Candidate Window Emission and Table Management
// ============================================================================

#include "../types/screening_object.h"
#include "stages.h"
#include <cuda_runtime.h>
#include "../math/angle.cuh"
#include "../math/arc_peel.cuh"

namespace screening {

constexpr int K2_OBJECT_THREADS_PER_BLOCK = 256;

// ============================================================================
// Kernel: Prepare K2 Object Tables
// ============================================================================
// Packs SoA descriptor arrays into K2ScreeningObject AoS.
//
// Evaluates frame vectors V0, Vc, Vs at 3 temporal anchors (t = 0, H/2, H) and
// folds the dominant k=0 member of the J3 long-period eccentricity drift into V0.
// Precomputes the 2M self-harmonic amplitude and higher-harmonic truncation error.
// Unused harmonic slots beyond degree K are zeroed so the downstream loops stay uniform.
__global__ void prepare_k2_object_tables(
    DeviceDescriptorArrays descriptors,
    double horizon_minutes,
    K2ScreeningObject* __restrict__ screening_objects,
    K3HarmonicCorrections* __restrict__ harmonic_corrections,
    K3ConfirmationObject* __restrict__ confirmation_objects) {
    const int object_index = blockIdx.x * K2_OBJECT_THREADS_PER_BLOCK + threadIdx.x;
    if (object_index >= descriptors.n) return;
    const int object_count = descriptors.n;

    K2ScreeningObject screening_object;
    K3ConfirmationObject confirmation_object;
    confirmation_object.mean_anomaly_rate_rad_per_min = descriptors.mean_anomaly_rate_rad_per_min[object_index];
    const double initial_mean_anomaly_radians = descriptors.initial_mean_anomaly[object_index];
    const double mean_anomaly_acceleration_rad_per_min2 = descriptors.mean_anomaly_acceleration_rad_per_min2[object_index];
    const double cubic_phase_coefficient_rad_per_min3 = descriptors.mean_anomaly_cubic_coefficient_rad_per_min3[object_index];
    const double inclination_rate_rad_per_min = descriptors.inclination_rate_rad_per_min[object_index];
    const double raan_quadratic_coefficient_rad_per_min2 = descriptors.raan_quadratic_coefficient_rad_per_min2[object_index];
    const double initial_argument_of_perigee_radians = descriptors.initial_arg_perigee[object_index];
    const double initial_raan_radians = descriptors.initial_raan[object_index];
    const double argument_of_latitude_rate_rad_per_min = descriptors.arg_latitude_rate[object_index];
    const double nodal_precession_rate_rad_per_min = descriptors.nodal_precession_rate[object_index];
    screening_object.screening_residual_radius_km = descriptors.k1_k2_residual_radius_km[object_index];
    confirmation_object.out_of_plane_amplitude_km = descriptors.out_of_plane_amplitude_km[object_index];
    confirmation_object.k3_residual_radius_km = descriptors.k3_residual_radius_km[object_index];

    const int retained_harmonic_count = (int)descriptors.retained_harmonic_count[object_index];
    float higher_harmonic_margin_km = 0.0f;
    float x_offset_km = 0.0f;
    float y_offset_km = 0.0f;
    float x_cosine_km = 0.0f;
    float y_cosine_km = 0.0f;
    float x_sine_km = 0.0f;
    float y_sine_km = 0.0f;
    float k3_higher_harmonic_margin_km = 0.0f;
    float x_cosine_second_km = 0.0f;
    float y_cosine_second_km = 0.0f;
    float x_sine_second_km = 0.0f;
    float y_sine_second_km = 0.0f;

    #pragma unroll
    for (int harmonic_index = 0; harmonic_index < N_HARM; ++harmonic_index) {
        // Multiplying by a 0/1 mask rather than branching keeps every lane on the same trip
        // count. Harmonics above the retained count read as zero and contribute nothing.
        const float retained_mask = (float)(harmonic_index <= retained_harmonic_count);
        const float x_real = descriptors.Xre[(size_t)harmonic_index * object_count + object_index] * retained_mask;
        const float x_imaginary = descriptors.Xim[(size_t)harmonic_index * object_count + object_index] * retained_mask;
        const float y_real = descriptors.Yre[(size_t)harmonic_index * object_count + object_index] * retained_mask;
        const float y_imaginary = descriptors.Yim[(size_t)harmonic_index * object_count + object_index] * retained_mask;
        if (harmonic_index == 0) {
            x_offset_km = x_real;
            y_offset_km = y_real;
        }
        // A one-sided coefficient X_k gives the real signal Re(X_k e^{ikM}), so its real part is
        // the cos(kM) coefficient and the negated imaginary part the sin(kM) one.
        if (harmonic_index == 1) {
            x_cosine_km = x_real;
            y_cosine_km = y_real;
            x_sine_km = -x_imaginary;
            y_sine_km = -y_imaginary;
        }
        // Accumulates displacement envelope sqrt(Xre^2 + Xim^2 + Yre^2 + Yim^2) for dropped harmonics k >= 2.
        if (harmonic_index >= 2) {
            higher_harmonic_margin_km += sqrtf(x_real * x_real + x_imaginary * x_imaginary + y_real * y_real + y_imaginary * y_imaginary);
        }
        // The k=2 coefficients are read without the truncation mask, so every object carries
        // them into K3 regardless of its K bucket.
        if (harmonic_index == 2) {
            x_cosine_second_km = descriptors.Xre[(size_t)2 * object_count + object_index];
            y_cosine_second_km = descriptors.Yre[(size_t)2 * object_count + object_index];
            x_sine_second_km = -descriptors.Xim[(size_t)2 * object_count + object_index];
            y_sine_second_km = -descriptors.Yim[(size_t)2 * object_count + object_index];
        }
        if (harmonic_index >= 3) {
            k3_higher_harmonic_margin_km += sqrtf(x_real * x_real + x_imaginary * x_imaginary + y_real * y_real + y_imaginary * y_imaginary);
        }
    }
    screening_object.higher_harmonic_margin_km = higher_harmonic_margin_km * (1.0f + (float)HARM_GUARD);

    // Parallel array for K3 corrections, gathered per candidate arc.
    K3HarmonicCorrections correction;
    correction.x_cosine_second_harmonic_km = x_cosine_second_km;
    correction.y_cosine_second_harmonic_km = y_cosine_second_km;
    correction.x_sine_second_harmonic_km = x_sine_second_km;
    correction.y_sine_second_harmonic_km = y_sine_second_km;
    correction.higher_harmonic_margin_km = k3_higher_harmonic_margin_km * (1.0f + (float)HARM_GUARD);

    // Evaluates initial J3 long-period eccentricity-vector drift amplitude and perigee projections:
    // A_J3 = a_eff * (-0.5 * (J3/J2) * sin(i)) / p_L0
    {
        const float semi_major_axis_km = descriptors.effective_semi_major_axis_km[object_index];
        const float semi_major_axis_earth_radii = semi_major_axis_km / (float)R_EARTH_KM;
        const float eccentricity = descriptors.effective_eccentricity[object_index];
        const float semi_latus_rectum_earth_radii = semi_major_axis_earth_radii * (1.0f - eccentricity * eccentricity);
        const float j3_eccentricity_vector_coefficient = -0.5f * (float)J3OJ2 * descriptors.sin_inclination[object_index];
        const float j3_amplitude_km = semi_major_axis_km * j3_eccentricity_vector_coefficient / semi_latus_rectum_earth_radii;
        float sin_initial_argument_of_perigee;
        float cos_initial_argument_of_perigee;
        __sincosf((float)initial_argument_of_perigee_radians, &sin_initial_argument_of_perigee, &cos_initial_argument_of_perigee);
        correction.j3_amplitude_km = j3_amplitude_km;
        correction.j3_cos_initial_argument_km = j3_amplitude_km * cos_initial_argument_of_perigee;
        correction.j3_sin_initial_argument_km = j3_amplitude_km * sin_initial_argument_of_perigee;
    }
    harmonic_corrections[object_index] = correction;

    screening_object.fundamental_harmonic_energy_km2 =
        0.5f * (x_cosine_km * x_cosine_km + y_cosine_km * y_cosine_km)
        + 0.5f * (x_sine_km * x_sine_km + y_sine_km * y_sine_km);

    // Orbit-average of |r|^2, the constant term of the squared-distance expansion.
    screening_object.orbit_average_position_norm_squared_km2 =
        x_offset_km * x_offset_km + y_offset_km * y_offset_km
        + screening_object.fundamental_harmonic_energy_km2;

    float initial_cosine_vector_km[3];
    float initial_sine_vector_km[3];
    float prograde_inclination_factor = descriptors.prograde_inclination_factor[object_index];
    float retrograde_inclination_factor = descriptors.retrograde_inclination_factor[object_index];
    float sin_inclination = descriptors.sin_inclination[object_index];
    double argument_of_perigee_rate_rad_per_min = argument_of_latitude_rate_rad_per_min - confirmation_object.mean_anomaly_rate_rad_per_min;
    // The two inclination factors are 0.5*(1 + cos i) and 0.5*(1 - cos i), so their difference
    // returns cos i without storing it separately or calling a trig function.
    float cos_inclination = prograde_inclination_factor - retrograde_inclination_factor;

    // Evaluates frame vectors at 3 temporal anchors: t = 0, H/2, H.
    #pragma unroll
    for (int anchor_index = 0; anchor_index < 3; ++anchor_index) {
        double anchor_time_minutes = (anchor_index == 0) ? 0.0 : ((anchor_index == 1) ? (horizon_minutes * 0.5) : horizon_minutes);
        double argument_of_perigee_radians = initial_argument_of_perigee_radians + argument_of_perigee_rate_rad_per_min * anchor_time_minutes;
        // Node carries quadratic drag in endpoint-preserving form ncf*(t^2 - H*t).
        double raan_radians = initial_raan_radians + nodal_precession_rate_rad_per_min * anchor_time_minutes + raan_quadratic_coefficient_rad_per_min2 * (anchor_time_minutes * anchor_time_minutes - horizon_minutes * anchor_time_minutes);
        // Reduces both angles to (-pi, pi] in FP64 before the FP32 sincos below. At a full
        // horizon these accumulate many turns, and casting an unreduced angle to float would
        // lose the low bits that carry the phase.
        argument_of_perigee_radians -= TWO_PI * rint(argument_of_perigee_radians * INV_TWO_PI);
        raan_radians -= TWO_PI * rint(raan_radians * INV_TWO_PI);
        float sin_argument_of_perigee;
        float cos_argument_of_perigee;
        __sincosf((float)argument_of_perigee_radians, &sin_argument_of_perigee, &cos_argument_of_perigee);
        float sin_raan;
        float cos_raan;
        __sincosf((float)raan_radians, &sin_raan, &cos_raan);

        // Advances inclination at linear rate about the H/2 anchor.
        const float inclination_offset_radians = (float)(inclination_rate_rad_per_min * (anchor_time_minutes - 0.5 * horizon_minutes));
        const float anchor_cos_inclination = cos_inclination - sin_inclination * inclination_offset_radians;
        const float anchor_sin_inclination = sin_inclination + cos_inclination * inclination_offset_radians;
        float primary_axis[3];
        float secondary_axis[3];
        primary_axis[0] = cos_raan * cos_argument_of_perigee - sin_raan * sin_argument_of_perigee * anchor_cos_inclination;
        primary_axis[1] = sin_raan * cos_argument_of_perigee + cos_raan * sin_argument_of_perigee * anchor_cos_inclination;
        primary_axis[2] = sin_argument_of_perigee * anchor_sin_inclination;
        secondary_axis[0] = -cos_raan * sin_argument_of_perigee - sin_raan * cos_argument_of_perigee * anchor_cos_inclination;
        secondary_axis[1] = -sin_raan * sin_argument_of_perigee + cos_raan * cos_argument_of_perigee * anchor_cos_inclination;
        secondary_axis[2] = cos_argument_of_perigee * anchor_sin_inclination;

        // Folds the k=0 member of the J3 long-period eccentricity drift into this anchor's frame
        // offset vector V0. Projecting the drifting eccentricity vector onto the perifocal axes
        // gives a product of two sinusoids in the mean anomaly, and the product-to-sum expansion
        // puts it entirely into the k=0 and k=2 slots that already exist; the 3/2 weight below is
        // that expansion's k=0 coefficient, with the sign difference between the two components
        // coming from the axis convention. evaluate_orbital_state in
        // src/screening/math/orbital_state.cuh applies the same expansion and carries the k=2 half,
        // which this stage does not need because K2 screens on the k=0 and k=1 terms only.
        //
        // At t = 0 the projections cancel, so anchor 0 is left strictly invariant.
        float corrected_x_offset_km = x_offset_km;
        float corrected_y_offset_km = y_offset_km;
        {
            const float j3_sine_projection = sin_argument_of_perigee * correction.j3_cos_initial_argument_km - cos_argument_of_perigee * correction.j3_sin_initial_argument_km;
            const float j3_cosine_projection = correction.j3_amplitude_km - (cos_argument_of_perigee * correction.j3_cos_initial_argument_km + sin_argument_of_perigee * correction.j3_sin_initial_argument_km);
            const float j3_x_correction_km = j3_sine_projection * cos_argument_of_perigee + j3_cosine_projection * sin_argument_of_perigee;
            const float j3_y_correction_km = j3_sine_projection * sin_argument_of_perigee - j3_cosine_projection * cos_argument_of_perigee;
            corrected_x_offset_km += -1.5f * j3_x_correction_km;
            corrected_y_offset_km += 1.5f * j3_y_correction_km;
        }
        for (int component = 0; component < 3; ++component) {
            float offset_component_km = corrected_x_offset_km * primary_axis[component] + corrected_y_offset_km * secondary_axis[component];
            float cosine_component_km = x_cosine_km * primary_axis[component] + y_cosine_km * secondary_axis[component];
            float sine_component_km = x_sine_km * primary_axis[component] + y_sine_km * secondary_axis[component];
            screening_object.anchor_offset_vector_km[anchor_index][component] = offset_component_km;
            screening_object.anchor_cosine_vector_km[anchor_index][component] = cosine_component_km;
            screening_object.anchor_sine_vector_km[anchor_index][component] = sine_component_km;
            if (anchor_index == 0) {
                initial_cosine_vector_km[component] = cosine_component_km;
                initial_sine_vector_km[component] = sine_component_km;
            }
        }
    }

    // Precomputes the time-invariant 2M self-harmonic amplitude:
    // sqrt(0.25 * (|Vc|^2 - |Vs|^2)^2 + (Vc . Vs)^2)
    float cosine_norm_squared_km2 = initial_cosine_vector_km[0] * initial_cosine_vector_km[0] + initial_cosine_vector_km[1] * initial_cosine_vector_km[1] + initial_cosine_vector_km[2] * initial_cosine_vector_km[2];
    float sine_norm_squared_km2 = initial_sine_vector_km[0] * initial_sine_vector_km[0] + initial_sine_vector_km[1] * initial_sine_vector_km[1] + initial_sine_vector_km[2] * initial_sine_vector_km[2];
    float cosine_sine_dot_product_km2 = initial_cosine_vector_km[0] * initial_sine_vector_km[0] + initial_cosine_vector_km[1] * initial_sine_vector_km[1] + initial_cosine_vector_km[2] * initial_sine_vector_km[2];
    screening_object.double_mean_anomaly_self_harmonic_amplitude_km2 = sqrtf(0.25f * (cosine_norm_squared_km2 - sine_norm_squared_km2) * (cosine_norm_squared_km2 - sine_norm_squared_km2) + cosine_sine_dot_product_km2 * cosine_sine_dot_product_km2);

    // Hoists per-object double-single splits for initial mean anomaly and rates.
    screening_object.initial_mean_anomaly_high_radians = (float)initial_mean_anomaly_radians;
    screening_object.initial_mean_anomaly_low_radians = (float)(initial_mean_anomaly_radians - (double)screening_object.initial_mean_anomaly_high_radians);
    screening_object.mean_anomaly_rate_high_rad_per_min = (float)confirmation_object.mean_anomaly_rate_rad_per_min;
    screening_object.mean_anomaly_rate_low_rad_per_min = (float)(confirmation_object.mean_anomaly_rate_rad_per_min - (double)screening_object.mean_anomaly_rate_high_rad_per_min);
    screening_object.half_mean_anomaly_acceleration_rad_per_min2 = 0.5f * (float)mean_anomaly_acceleration_rad_per_min2;

    // Cubic drag phase: endpoint-preserving M(t) += hc*t^3 - (hc*H^2)*t. Precomputes hc*H^2 per object.
    screening_object.cubic_phase_coefficient_rad_per_min3 = (float)cubic_phase_coefficient_rad_per_min3;
    confirmation_object.cubic_endpoint_cancellation_rad_per_min = (float)(cubic_phase_coefficient_rad_per_min3 * horizon_minutes * horizon_minutes);
    screening_object.quartic_phase_coefficient_rad_per_min4 = (float)descriptors.mean_anomaly_quartic_coefficient_rad_per_min4[object_index];
    screening_object.quintic_phase_coefficient_rad_per_min5 = (float)descriptors.mean_anomaly_quintic_coefficient_rad_per_min5[object_index];
    confirmation_object.inclination_rate_rad_per_min = (float)inclination_rate_rad_per_min;
    confirmation_object.midpoint_inclination_offset_radians = (float)(inclination_rate_rad_per_min * horizon_minutes * 0.5);
    confirmation_object.raan_quadratic_coefficient_rad_per_min2 = (float)raan_quadratic_coefficient_rad_per_min2;
    confirmation_object.raan_endpoint_slope_rad_per_min = (float)(raan_quadratic_coefficient_rad_per_min2 * horizon_minutes);
    screening_object.perifocal_offset_x_km = x_offset_km;
    screening_object.perifocal_offset_y_km = y_offset_km;
    confirmation_object.x_cosine_harmonic_km = x_cosine_km;
    confirmation_object.y_cosine_harmonic_km = y_cosine_km;
    confirmation_object.x_sine_harmonic_km = x_sine_km;
    confirmation_object.y_sine_harmonic_km = y_sine_km;
    confirmation_object.initial_argument_of_perigee_radians = (float)initial_argument_of_perigee_radians;
    confirmation_object.initial_raan_radians = (float)initial_raan_radians;
    screening_object.argument_of_perigee_rate_rad_per_min = (float)argument_of_perigee_rate_rad_per_min;
    screening_object.nodal_precession_rate_rad_per_min = (float)nodal_precession_rate_rad_per_min;
    confirmation_object.cos_inclination = cos_inclination;
    confirmation_object.sin_inclination = sin_inclination;

    screening_objects[object_index] = screening_object;
    confirmation_objects[object_index] = confirmation_object;
}

// ============================================================================
// Host Memory Management and Object Preparation
// ============================================================================
// Allocates and populates the K2ScreeningObject and K3 confirmation tables.
//
// The K3-only state is held in file-scope device pointers rather than passed through, in two
// versions. The full table covers the whole catalogue and backs the unblocked path; the block
// table holds just the objects a block-pair reaches and is rewritten by every gather. The
// active pointers name whichever pair the last call produced, which is what
// active_k3_harmonic_corrections and active_k3_confirmation_object_table return and why those
// stay valid only until the next gather.
//
// The reserve helpers below grow their buffer and never shrink it, so a run settles at the
// largest size it needed and stops calling cudaMalloc. Nothing frees them: they live until the
// process exits.
static K3HarmonicCorrections* device_full_harmonic_corrections = nullptr;
static int device_full_harmonic_correction_capacity = 0;
static K3HarmonicCorrections* device_block_harmonic_corrections = nullptr;
static int device_block_harmonic_correction_capacity = 0;
static const K3HarmonicCorrections* device_active_harmonic_corrections = nullptr;
static K3ConfirmationObject* device_full_confirmation_objects = nullptr;
static int device_full_confirmation_object_capacity = 0;
static K3ConfirmationObject* device_block_confirmation_objects = nullptr;
static int device_block_confirmation_object_capacity = 0;
static const K3ConfirmationObject* device_active_confirmation_objects = nullptr;

static void reserve_confirmation_objects(
    K3ConfirmationObject*& device_objects,
    int& object_capacity,
    int required_count) {
    if (object_capacity >= required_count) return;
    if (device_objects) cudaFree(device_objects);
    cudaMalloc(&device_objects, (size_t)required_count * sizeof(K3ConfirmationObject));
    object_capacity = required_count;
}

static void reserve_harmonic_corrections(
    K3HarmonicCorrections*& device_corrections,
    int& correction_capacity,
    int required_count) {
    if (correction_capacity >= required_count) return;
    if (device_corrections) cudaFree(device_corrections);
    cudaMalloc(&device_corrections, (size_t)required_count * sizeof(K3HarmonicCorrections));
    correction_capacity = required_count;
}

const K3HarmonicCorrections* active_k3_harmonic_corrections() {
    return device_active_harmonic_corrections;
}

const K3ConfirmationObject* active_k3_confirmation_object_table() {
    return device_active_confirmation_objects;
}

void prepare_k2_objects_into(
    const DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    K2ScreeningObject* device_objects) {
    reserve_harmonic_corrections(
        device_full_harmonic_corrections,
        device_full_harmonic_correction_capacity,
        descriptors.n);
    reserve_confirmation_objects(
        device_full_confirmation_objects,
        device_full_confirmation_object_capacity,
        descriptors.n);
    device_active_harmonic_corrections = device_full_harmonic_corrections;
    device_active_confirmation_objects = device_full_confirmation_objects;
    prepare_k2_object_tables<<<(descriptors.n + K2_OBJECT_THREADS_PER_BLOCK - 1) / K2_OBJECT_THREADS_PER_BLOCK,
               K2_OBJECT_THREADS_PER_BLOCK>>>(
        descriptors,
        horizon_minutes,
        device_objects,
        device_full_harmonic_corrections,
        device_full_confirmation_objects);
}

K2ScreeningObject* allocate_and_prepare_k2_objects(
    const DeviceDescriptorArrays& descriptors,
    double horizon_minutes) {
    K2ScreeningObject* device_objects = nullptr;
    cudaMalloc(&device_objects, (size_t)descriptors.n * sizeof(K2ScreeningObject));
    prepare_k2_objects_into(descriptors, horizon_minutes, device_objects);
    return device_objects;
}

// ============================================================================
// Kernel: Gather K2 Block Subtable, and Host Interface: K2 Gather Block
// ============================================================================
// Gathers the objects a block-pair can reach into a compact contiguous sub-table, so the random
// lookups K2 and K3 make are bounded by the block size rather than by the catalogue size. The
// sub-table holds the A block followed by the B block, which is the order the emitted object ids
// out of K1 are numbered in. See the working-set size discussion in
// src/screening/types/screening_object.h.
__global__ void gather_k2_block_subtable(
    const K2ScreeningObject* __restrict__ full_device_objects,
    const int* __restrict__ device_radius_order_to_object,
    int first_a_sorted_slot,
    int a_object_count,
    int first_b_sorted_slot,
    int full_object_count,
    int subtable_object_count,
    K2ScreeningObject* __restrict__ block_device_objects,
    double* __restrict__ block_device_mean_anomaly_rates,
    const K3HarmonicCorrections* __restrict__ full_device_corrections,
    K3HarmonicCorrections* __restrict__ block_device_corrections,
    const K3ConfirmationObject* __restrict__ full_device_k3_objects,
    K3ConfirmationObject* __restrict__ block_device_k3_objects) {
    int block_object_index = blockIdx.x * K2_OBJECT_THREADS_PER_BLOCK + threadIdx.x;
    if (block_object_index >= subtable_object_count) return;
    int sorted_slot = (block_object_index < a_object_count)
        ? (first_a_sorted_slot + block_object_index)
        : (first_b_sorted_slot + (block_object_index - a_object_count));
    // A trailing block is short, so its unused slots clamp to the last object rather than
    // reading past the order array. The duplicate is screened against itself and discarded.
    if (sorted_slot >= full_object_count) sorted_slot = full_object_count - 1;
    int source_object_index = device_radius_order_to_object[sorted_slot];
    block_device_objects[block_object_index] = full_device_objects[source_object_index];
    block_device_k3_objects[block_object_index] = full_device_k3_objects[source_object_index];
    block_device_mean_anomaly_rates[block_object_index] = full_device_k3_objects[source_object_index].mean_anomaly_rate_rad_per_min;
    block_device_corrections[block_object_index] = full_device_corrections[source_object_index];
}

extern "C" void k2_gather_block(
    const K2ScreeningObject* full_device_objects,
    const int* device_radius_order_to_object,
    int first_a_sorted_slot,
    int a_object_count,
    int first_b_sorted_slot,
    int b_object_count,
    int full_object_count,
    K2ScreeningObject* block_device_objects,
    double* block_device_mean_anomaly_rates) {
    int subtable_object_count = a_object_count + b_object_count;
    reserve_harmonic_corrections(
        device_block_harmonic_corrections,
        device_block_harmonic_correction_capacity,
        subtable_object_count);
    reserve_confirmation_objects(
        device_block_confirmation_objects,
        device_block_confirmation_object_capacity,
        subtable_object_count);
    device_active_harmonic_corrections = device_block_harmonic_corrections;
    device_active_confirmation_objects = device_block_confirmation_objects;
    gather_k2_block_subtable<<<(subtable_object_count + K2_OBJECT_THREADS_PER_BLOCK - 1) / K2_OBJECT_THREADS_PER_BLOCK,
                               K2_OBJECT_THREADS_PER_BLOCK>>>(
        full_device_objects,
        device_radius_order_to_object,
        first_a_sorted_slot,
        a_object_count,
        first_b_sorted_slot,
        full_object_count,
        subtable_object_count,
        block_device_objects,
        block_device_mean_anomaly_rates,
        device_full_harmonic_corrections,
        device_block_harmonic_corrections,
        device_full_confirmation_objects,
        device_block_confirmation_objects);
}

// ============================================================================
// Warp-Compacted Queue Emission Helper
// ============================================================================
// Appends records to a global queue using warp ballots.
// A ballot assigns each active lane a dense intra-warp rank, and a single elected
// lane issues an atomicAdd to allocate the queue slot.
template <class T>
__device__ __forceinline__ void emit_warp_compacted(
    unsigned active_lane_mask,
    T* __restrict__ output_records,
    int* __restrict__ output_count,
    int output_capacity,
    bool lane_emits,
    const T& record) {
    unsigned emitting_lane_mask = __ballot_sync(active_lane_mask, lane_emits ? 1u : 0u);
    if (emitting_lane_mask == 0u) return;
    int lane_index = threadIdx.x & (warpSize - 1);
    int reservation_lane = __ffs(emitting_lane_mask) - 1;
    int warp_output_begin = 0;
    if (lane_index == reservation_lane) {
        warp_output_begin = atomicAdd(output_count, __popc(emitting_lane_mask));
    }
    warp_output_begin = __shfl_sync(active_lane_mask, warp_output_begin, reservation_lane);
    if (lane_emits) {
        // Rank within the warp is the population count of emitting lanes below this one.
        int output_index = warp_output_begin + __popc(emitting_lane_mask & ((1u << lane_index) - 1));
        // The count was already advanced for every emitting lane, so an overflowing record is
        // dropped while the count still runs past capacity. That is what lets the host detect
        // the overflow afterwards by comparing the count against the capacity.
        if (output_index < output_capacity) {
            output_records[output_index] = record;
        }
    }
}

// Flat safety margin added to both ends of the candidate arc half-width, in fast cycles.
constexpr float K2_ARC_HALF_WIDTH_PADDING_CYCLES = 0.5f;

// Most arcs one pair may emit before it is handed to the persistent path instead. The cap exists
// so a single slow-beat pair cannot fill the candidate queue on its own; the persistent record
// that replaces its arc list still covers every cycle, so nothing is lost by hitting it.
constexpr int K2_MAX_ARC_SEGMENTS_PER_PAIR = 64;

constexpr int K2_EMIT_THREADS_PER_BLOCK = 128;
constexpr int K2_EMIT_MIN_BLOCKS_PER_SM = 8;

// ============================================================================
// Kernel: Emit K2 Arcs
// ============================================================================
// The launch bound constrains per-thread resources to preserve warp residency. K2 repeatedly
// reads the compact block-local object table at pair-dependent indices; keeping that working set
// in L2 avoids a device-memory round trip for each surviving pair.
__launch_bounds__(K2_EMIT_THREADS_PER_BLOCK, K2_EMIT_MIN_BLOCKS_PER_SM)
__global__ void emit_k2_arcs(
    const ObjectPair* __restrict__ surviving_pairs,
    const int* __restrict__ surviving_pair_count,
    const K2ScreeningObject* __restrict__ objects,
    float screening_radius_km,
    double horizon_minutes,
    CandidateArc* __restrict__ candidate_arcs,
    int* __restrict__ candidate_arc_count,
    int candidate_arc_capacity,
    PersistentArc* __restrict__ persistent_arcs,
    int* __restrict__ persistent_arc_count,
    int persistent_arc_capacity) {
    const long pair_count = (long)(*surviving_pair_count);
    const float horizon_float_minutes = (float)horizon_minutes;
    const float half_horizon_minutes = (float)(horizon_minutes * 0.5);
    const float inverse_half_horizon_per_minute = (float)(2.0 / horizon_minutes);
    // Fast-cycle count cap over [0, H] derived from minimum physical orbit period.
    const int maximum_fast_cycle_count = (int)(2.0f * (float)horizon_minutes / (float)MINIMUM_ORBIT_PERIOD_MINUTES) + FAST_CYCLE_COUNT_GUARD;
    const long grid_stride = (long)gridDim.x * K2_EMIT_THREADS_PER_BLOCK;
    const long round_count = (pair_count + grid_stride - 1) / grid_stride;

    for (long round_index = 0; round_index < round_count; ++round_index) {
        long pair_index = (long)blockIdx.x * K2_EMIT_THREADS_PER_BLOCK + threadIdx.x + round_index * grid_stride;
        // Out-of-range lanes stay in the loop with a zeroed pair so the whole warp reaches the
        // ballots below; they are masked out at emission rather than returning early.
        bool pair_is_valid = (pair_index < pair_count);
        ObjectPair object_pair;
        object_pair.object_a_index = 0;
        object_pair.object_b_index = 0;
        if (pair_is_valid) object_pair = surviving_pairs[pair_index];
        const K2ScreeningObject& object_a = objects[object_pair.object_a_index];
        const K2ScreeningObject& object_b = objects[object_pair.object_b_index];

        float model_screening_radius_km = screening_radius_km + object_a.screening_residual_radius_km + object_b.screening_residual_radius_km;
        float higher_harmonic_margin_km = object_a.higher_harmonic_margin_km + object_b.higher_harmonic_margin_km;
        float inflated_screening_radius_km = model_screening_radius_km + higher_harmonic_margin_km;
        float inflated_radius_squared_km2 = inflated_screening_radius_km * inflated_screening_radius_km;

        // Frame-invariant center-offset magnitudes |V0| = hypot(x0, y0).
        float offset_magnitude_a_km = hypotenuse_2d(object_a.perifocal_offset_x_km, object_a.perifocal_offset_y_km);
        float offset_magnitude_b_km = hypotenuse_2d(object_b.perifocal_offset_x_km, object_b.perifocal_offset_y_km);
        // Reverse triangle inequality: the oscillating parts can never carry the separation
        // further than the two center offsets plus the inflated radius, so that sum squared is a
        // threshold the pair must satisfy regardless of phase.
        float tight_threshold_squared_km2 = offset_magnitude_a_km + offset_magnitude_b_km + inflated_screening_radius_km;
        tight_threshold_squared_km2 *= tight_threshold_squared_km2;

        // Error of the 3-point parabolic fit to the amplitude tracks. Lagrange gives
        //     |f - P2| <= max|f'''| * max|prod(t - t_i)| / 3!
        // over the nodes t = 0, H/2, H. With u = t/H the node product is H^3*u(u - 1/2)(u - 1),
        // whose extremum on [0, 1] sits at u = (3 - sqrt(3))/6 and equals 0.0481*H^3. Each track
        // is a sinusoid at the relative frame rate, so max|f'''| = A*w_rel^3 and the bound is
        // A*(w_rel*H)^3 * 0.0481/6; the constant below is 6/0.0481 = 124.7. Capped at 2, since
        // the fit can never be wrong by more than the track's own peak-to-peak range.
        float relative_frame_rate_rad_per_min =
            fabsf(object_a.argument_of_perigee_rate_rad_per_min - object_b.argument_of_perigee_rate_rad_per_min)
            + fabsf(object_a.nodal_precession_rate_rad_per_min - object_b.nodal_precession_rate_rad_per_min);
        float frame_phase_span_radians = relative_frame_rate_rad_per_min * (float)horizon_minutes;
        float interpolation_relative_error = fminf(2.0f, frame_phase_span_radians * frame_phase_span_radians * frame_phase_span_radians * (1.0f / 124.7f));
        float denominator_relative_error = fminf(interpolation_relative_error, 0.99f);

        // Validity gate for the tight completing-the-square bound:
        // When parabolic interpolation relative error exceeds MAX_TIGHT_INTERPOLATION_RELATIVE_ERROR,
        // the denominator guard collapses, and the screener evaluates the conservative loose bound.
        const bool use_tight_bound = (interpolation_relative_error < MAX_TIGHT_INTERPOLATION_RELATIVE_ERROR);
        const float phase_interpolation_relative_error = interpolation_relative_error;
        if (!use_tight_bound) {
            denominator_relative_error = 0.0f;
        }

        // Each track is sampled at the three anchors here, then turned into a parabola in x
        // below. The psi mode beats at M_a - M_b and the sigma mode at M_a + M_b; both amplitudes
        // come from dot products of the two frames, with no frame rebuilt per thread.
        float base_distance_squared_anchors_km2[3];
        float object_a_cross_mode_amplitude_anchors_km2[3];
        float object_b_cross_mode_amplitude_anchors_km2[3];
        float psi_mode_amplitude_anchors_km2[3];
        float sigma_mode_amplitude_anchors_km2[3];
        float psi_phase_anchors_radians[3];
        float threshold_squared_anchors[3];
        float sigma_phase_start_radians;
        float sigma_phase_end_radians;
        float second_mode_a_km2 = object_a.double_mean_anomaly_self_harmonic_amplitude_km2;
        float second_mode_b_km2 = object_b.double_mean_anomaly_self_harmonic_amplitude_km2;

        // Conservative lower bound for the tight discriminant. It avoids subtracting
        // nearly equal squared-distance and mode-amplitude terms in single precision.
        const float fundamental_radius_a_km = sqrtf(fmaxf(
            object_a.fundamental_harmonic_energy_km2 + second_mode_a_km2, 0.0f));
        const float fundamental_radius_b_km = sqrtf(fmaxf(
            object_b.fundamental_harmonic_energy_km2 + second_mode_b_km2, 0.0f));
        const float fundamental_radius_difference_km =
            fundamental_radius_a_km - fundamental_radius_b_km;
        const float tight_discriminant_lower_bound_km2 =
            fundamental_radius_difference_km * fundamental_radius_difference_km
            - 2.0f * (second_mode_a_km2 + second_mode_b_km2)
            - tight_threshold_squared_km2;

        #pragma unroll
        for (int anchor_index = 0; anchor_index < 3; ++anchor_index) {
            const float* offset_a = object_a.anchor_offset_vector_km[anchor_index];
            const float* cosine_a = object_a.anchor_cosine_vector_km[anchor_index];
            const float* sine_a = object_a.anchor_sine_vector_km[anchor_index];
            const float* offset_b = object_b.anchor_offset_vector_km[anchor_index];
            const float* cosine_b = object_b.anchor_cosine_vector_km[anchor_index];
            const float* sine_b = object_b.anchor_sine_vector_km[anchor_index];
            float offset_difference_km[3];
            #pragma unroll
            for (int component = 0; component < 3; ++component) {
                offset_difference_km[component] = offset_a[component] - offset_b[component];
            }

            // Evaluates base separation, threshold, and mode amplitudes across anchors.
            // Completing the square via reverse triangle inequality:
            //   q = |W0 + dr_ac|^2 >= (|dr_ac| - |W0|)^2
            //   q <= Dinfl^2  ==>  |dr_ac|^2 <= (|W0| + Dinfl)^2
            // This replaces worst-case destructive interference between the modes with a single
            // tightened constant threshold.
            base_distance_squared_anchors_km2[anchor_index] =
                object_a.orbit_average_position_norm_squared_km2
                + object_b.orbit_average_position_norm_squared_km2
                - 2.0f * dot_product_3d(offset_a, offset_b);
            threshold_squared_anchors[anchor_index] = inflated_radius_squared_km2;
            object_a_cross_mode_amplitude_anchors_km2[anchor_index] =
                hypotenuse_2d(2.0f * dot_product_3d(offset_difference_km, cosine_a), 2.0f * dot_product_3d(offset_difference_km, sine_a));
            object_b_cross_mode_amplitude_anchors_km2[anchor_index] =
                hypotenuse_2d(-2.0f * dot_product_3d(offset_difference_km, cosine_b), -2.0f * dot_product_3d(offset_difference_km, sine_b));

            float cosine_a_dot_cosine_b = dot_product_3d(cosine_a, cosine_b);
            float sine_a_dot_sine_b = dot_product_3d(sine_a, sine_b);
            float sine_a_dot_cosine_b = dot_product_3d(sine_a, cosine_b);
            float cosine_a_dot_sine_b = dot_product_3d(cosine_a, sine_b);

            psi_mode_amplitude_anchors_km2[anchor_index] =
                hypotenuse_2d(cosine_a_dot_cosine_b + sine_a_dot_sine_b, sine_a_dot_cosine_b - cosine_a_dot_sine_b);
            sigma_mode_amplitude_anchors_km2[anchor_index] =
                hypotenuse_2d(cosine_a_dot_cosine_b - sine_a_dot_sine_b, sine_a_dot_cosine_b + cosine_a_dot_sine_b);

            // Direct extraction of mode phases from frame dot products avoids full frame
            // reconstruction and trigonometric evaluation per thread.
            psi_phase_anchors_radians[anchor_index] =
                approximate_atan2_radians(sine_a_dot_cosine_b - cosine_a_dot_sine_b, cosine_a_dot_cosine_b + sine_a_dot_sine_b);
            if (anchor_index == 0) {
                sigma_phase_start_radians = approximate_atan2_radians(cosine_a_dot_sine_b + sine_a_dot_cosine_b, cosine_a_dot_cosine_b - sine_a_dot_sine_b);
            }
            if (anchor_index == 2) {
                sigma_phase_end_radians = approximate_atan2_radians(cosine_a_dot_sine_b + sine_a_dot_cosine_b, cosine_a_dot_cosine_b - sine_a_dot_sine_b);
            }
        }

        // Unwraps the phase anchors before any parabola is fitted through them. Each anchor is
        // an atan2 result and so lands in (-pi, pi]; a track that crosses the branch cut would
        // jump by 2*pi between neighbors and the fit would follow the jump rather than the
        // phase. Taking each step modulo 2*pi to its smallest representative and accumulating
        // rebuilds a continuous sequence. This assumes the true step between adjacent anchors is
        // under half a turn, which the arc pad and the mode gates below already require.
        #pragma unroll
        for (int anchor_index = 1; anchor_index < 3; ++anchor_index) {
            float psi_phase_step_radians = psi_phase_anchors_radians[anchor_index] - psi_phase_anchors_radians[anchor_index - 1];
            psi_phase_step_radians -= (float)TWO_PI * rintf(psi_phase_step_radians * (float)INV_TWO_PI);
            psi_phase_anchors_radians[anchor_index] = psi_phase_anchors_radians[anchor_index - 1] + psi_phase_step_radians;
        }
        float sigma_phase_step_radians = sigma_phase_end_radians - sigma_phase_start_radians;
        sigma_phase_step_radians -= (float)TWO_PI * rintf(sigma_phase_step_radians * (float)INV_TWO_PI);
        sigma_phase_end_radians = sigma_phase_start_radians + sigma_phase_step_radians;

        // Parabola coefficients c + x*(b + x*a), x in [-1, 1] (x=-1 -> t=0, x=+1 -> t=H).
        float base_distance_squared_center_km2 = base_distance_squared_anchors_km2[1];
        float base_distance_squared_linear_km2 = 0.5f * (base_distance_squared_anchors_km2[2] - base_distance_squared_anchors_km2[0]);
        float base_distance_squared_quadratic_km2 = 0.5f * (base_distance_squared_anchors_km2[2] + base_distance_squared_anchors_km2[0]) - base_distance_squared_anchors_km2[1];

        float threshold_squared_center_km2 = threshold_squared_anchors[1];
        float threshold_squared_linear_km2 = 0.5f * (threshold_squared_anchors[2] - threshold_squared_anchors[0]);
        float threshold_squared_quadratic_km2 = 0.5f * (threshold_squared_anchors[2] + threshold_squared_anchors[0]) - threshold_squared_anchors[1];

        float object_a_cross_mode_amplitude_center_km2 = object_a_cross_mode_amplitude_anchors_km2[1];
        float object_a_cross_mode_amplitude_linear_km2 = 0.5f * (object_a_cross_mode_amplitude_anchors_km2[2] - object_a_cross_mode_amplitude_anchors_km2[0]);
        float object_a_cross_mode_amplitude_quadratic_km2 = 0.5f * (object_a_cross_mode_amplitude_anchors_km2[2] + object_a_cross_mode_amplitude_anchors_km2[0]) - object_a_cross_mode_amplitude_anchors_km2[1];

        float object_b_cross_mode_amplitude_center_km2 = object_b_cross_mode_amplitude_anchors_km2[1];
        float object_b_cross_mode_amplitude_linear_km2 = 0.5f * (object_b_cross_mode_amplitude_anchors_km2[2] - object_b_cross_mode_amplitude_anchors_km2[0]);
        float object_b_cross_mode_amplitude_quadratic_km2 = 0.5f * (object_b_cross_mode_amplitude_anchors_km2[2] + object_b_cross_mode_amplitude_anchors_km2[0]) - object_b_cross_mode_amplitude_anchors_km2[1];

        float psi_mode_amplitude_center_km2 = psi_mode_amplitude_anchors_km2[1];
        float psi_mode_amplitude_linear_km2 = 0.5f * (psi_mode_amplitude_anchors_km2[2] - psi_mode_amplitude_anchors_km2[0]);
        float psi_mode_amplitude_quadratic_km2 = 0.5f * (psi_mode_amplitude_anchors_km2[2] + psi_mode_amplitude_anchors_km2[0]) - psi_mode_amplitude_anchors_km2[1];

        float sigma_mode_amplitude_center_km2 = sigma_mode_amplitude_anchors_km2[1];
        float sigma_mode_amplitude_linear_km2 = 0.5f * (sigma_mode_amplitude_anchors_km2[2] - sigma_mode_amplitude_anchors_km2[0]);
        float sigma_mode_amplitude_quadratic_km2 = 0.5f * (sigma_mode_amplitude_anchors_km2[2] + sigma_mode_amplitude_anchors_km2[0]) - sigma_mode_amplitude_anchors_km2[1];

        float psi_phase_center_radians = psi_phase_anchors_radians[1];
        float psi_phase_linear_radians = 0.5f * (psi_phase_anchors_radians[2] - psi_phase_anchors_radians[0]);
        float psi_phase_quadratic_radians = 0.5f * (psi_phase_anchors_radians[2] + psi_phase_anchors_radians[0]) - psi_phase_anchors_radians[1];

        // Evaluates both loose and tight completing-the-square bounds. Each is separately a
        // necessary condition for the pair to approach, so the emitting set is contained in
        // both; requiring cos(psi) >= max(rhs1_loose, rhs1_tight) intersects them, which is
        // never wider than either and is still conservative. Neither bound dominates the other
        // across the population, which is why both are evaluated rather than one being chosen.
        // Folds the secular drag phase terms into the parabolic psi(x) track. The track runs in
        // the normalized time x = (t - H/2)/(H/2), so with h = H/2 and t = h*(1 + x) each drag
        // term in t is re-expanded in x and its coefficients added to (center, linear, quadratic).
        // The integer weights below are that change of variable, not tuning. Writing the
        // per-term scale as q = c2*h^2, k = c3*h^3, m = c4*h^4, n = c5*h^5:
        //
        //   quadratic  c2*t^2          -> q*(1 + 2x + x^2)
        //   cubic      c3*(t^3 - H^2 t)-> k*(x^3 + 3x^2 - x - 3)
        //   quartic    c4*(t^4 - H^3 t)-> m*(x^4 + 4x^3 + 6x^2 - 4x - 7)
        //   quintic    c5*(t^5 - H^4 t)-> n*(x^5 + 5x^4 + 10x^3 + 10x^2 - 11x - 15)
        //
        // Every sign is then negated, because the drag advances each mean anomaly while psi is
        // formed as a difference. That is why the (constant, linear, quadratic) parts land as
        // (+3k, +k, -3k), (+7m, +4m, -6m) and (+15n, +11n, -10n) below.
        //
        // A parabola has no slot above x^2, so the x^3 and higher parts of the cubic, quartic and
        // quintic are dropped here and charged to the arc placement error further down, which
        // bounds exactly those dropped terms. The endpoint-preserving form of each drag term is
        // what keeps them small: it vanishes at both ends of the horizon.
        const float half_horizon_for_phase_minutes = half_horizon_minutes;
        const float quadratic_psi_curvature_radians =
            (object_a.half_mean_anomaly_acceleration_rad_per_min2 - object_b.half_mean_anomaly_acceleration_rad_per_min2)
            * half_horizon_for_phase_minutes * half_horizon_for_phase_minutes;
        psi_phase_center_radians -= quadratic_psi_curvature_radians;
        psi_phase_linear_radians -= 2.0f * quadratic_psi_curvature_radians;
        psi_phase_quadratic_radians -= quadratic_psi_curvature_radians;

        const float psi_cubic_normalized_coefficient =
            (object_a.cubic_phase_coefficient_rad_per_min3 - object_b.cubic_phase_coefficient_rad_per_min3)
            * half_horizon_for_phase_minutes * half_horizon_for_phase_minutes * half_horizon_for_phase_minutes;
        psi_phase_quadratic_radians -= 3.0f * psi_cubic_normalized_coefficient;
        psi_phase_linear_radians += psi_cubic_normalized_coefficient;
        psi_phase_center_radians += 3.0f * psi_cubic_normalized_coefficient;

        const float half_horizon_squared_minutes2 = half_horizon_for_phase_minutes * half_horizon_for_phase_minutes;
        const float psi_quartic_normalized_coefficient =
            (object_a.quartic_phase_coefficient_rad_per_min4 - object_b.quartic_phase_coefficient_rad_per_min4)
            * half_horizon_squared_minutes2 * half_horizon_squared_minutes2;
        const float psi_quintic_normalized_coefficient =
            (object_a.quintic_phase_coefficient_rad_per_min5 - object_b.quintic_phase_coefficient_rad_per_min5)
            * half_horizon_squared_minutes2 * half_horizon_squared_minutes2 * half_horizon_for_phase_minutes;
        psi_phase_quadratic_radians -= 6.0f * psi_quartic_normalized_coefficient;
        psi_phase_linear_radians += 4.0f * psi_quartic_normalized_coefficient;
        psi_phase_center_radians += 7.0f * psi_quartic_normalized_coefficient;
        psi_phase_quadratic_radians -= 10.0f * psi_quintic_normalized_coefficient;
        psi_phase_linear_radians += 11.0f * psi_quintic_normalized_coefficient;
        psi_phase_center_radians += 15.0f * psi_quintic_normalized_coefficient;

        float minimum_sigma_to_psi_ratio = 1e30f;
        float minimum_psi_to_sigma_ratio = 1e30f;

        #pragma unroll
        for (int anchor_index = 0; anchor_index < 3; ++anchor_index) {
            minimum_sigma_to_psi_ratio = fminf(
                minimum_sigma_to_psi_ratio,
                sigma_mode_amplitude_anchors_km2[anchor_index] / fmaxf(psi_mode_amplitude_anchors_km2[anchor_index], 1e-9f));
            minimum_psi_to_sigma_ratio = fminf(
                minimum_psi_to_sigma_ratio,
                psi_mode_amplitude_anchors_km2[anchor_index] / fmaxf(sigma_mode_amplitude_anchors_km2[anchor_index], 1e-9f));
        }

        // Detect degenerate mode ratios (e.g. co-orbital pairs or near-vanishing slow beat modes)
        // and route them to PersistentArc spanning [0, H] to prevent candidate omission.
        bool modes_are_degenerate = pair_is_valid
            && (minimum_sigma_to_psi_ratio < MIN_SIGMA_TO_PSI_MODE_RATIO
                || minimum_psi_to_sigma_ratio < (float)MIN_PSI_TO_SIGMA_MODE_RATIO);

        // Evaluate mean anomaly rate and initial phase differences using double-single limbs
        // to prevent catastrophic cancellation between nearly-identical orbits.
        float raw_psi_rate_rad_per_min =
            (object_a.mean_anomaly_rate_high_rad_per_min - object_b.mean_anomaly_rate_high_rad_per_min)
            + (object_a.mean_anomaly_rate_low_rad_per_min - object_b.mean_anomaly_rate_low_rad_per_min);
        float initial_psi_mean_anomaly_radians =
            (object_a.initial_mean_anomaly_high_radians - object_b.initial_mean_anomaly_high_radians)
            + (object_a.initial_mean_anomaly_low_radians - object_b.initial_mean_anomaly_low_radians);
        float raw_sigma_rate_rad_per_min =
            (object_a.mean_anomaly_rate_high_rad_per_min + object_b.mean_anomaly_rate_high_rad_per_min)
            + (object_a.mean_anomaly_rate_low_rad_per_min + object_b.mean_anomaly_rate_low_rad_per_min);
        float initial_sigma_mean_anomaly_radians =
            (object_a.initial_mean_anomaly_high_radians + object_b.initial_mean_anomaly_high_radians)
            + (object_a.initial_mean_anomaly_low_radians + object_b.initial_mean_anomaly_low_radians);
        const float horizon_float = horizon_float_minutes;
        float sigma_start_radians = initial_sigma_mean_anomaly_radians - sigma_phase_start_radians;
        float sigma_end_radians = initial_sigma_mean_anomaly_radians + raw_sigma_rate_rad_per_min * horizon_float
            + (object_a.half_mean_anomaly_acceleration_rad_per_min2 + object_b.half_mean_anomaly_acceleration_rad_per_min2) * horizon_float * horizon_float
            - sigma_phase_end_radians;
        float effective_sigma_rate_rad_per_min = (sigma_end_radians - sigma_start_radians) / horizon_float;
        float inverse_effective_sigma_rate_min_per_rad = 1.0f / effective_sigma_rate_rad_per_min;

        // Determine fast-cycle index range over [0, H].
        int first_fast_cycle_index = 0;
        int fast_cycle_count = 0;
        bool fast_cycle_overflow = false;
        if (pair_is_valid && !modes_are_degenerate) {
            first_fast_cycle_index = (int)floorf(fminf(sigma_start_radians, sigma_end_radians) * (float)INV_TWO_PI) - 1;
            int last_fast_cycle_index = (int)ceilf(fmaxf(sigma_start_radians, sigma_end_radians) * (float)INV_TWO_PI) + 1;
            fast_cycle_count = last_fast_cycle_index - first_fast_cycle_index + 1;
            fast_cycle_overflow = (fast_cycle_count > maximum_fast_cycle_count);
        }

        // The squared distance separates into a constant plus sinusoidal modes in the two mean
        // anomalies: a psi mode at M_a - M_b, a sigma mode at M_a + M_b, one cross mode per
        // object from the W0-coupled term 2*W0.dr, and each object's own second harmonic.
        // Amplitudes and the psi phase are known exactly at the three anchors and carried
        // between them as parabolas in x, where x runs from -1 to 1 over the horizon.
        //
        // Bounding every mode except psi by its worst sign gives a necessary condition for an
        // approach, and solving it for the psi mode leaves
        //     cos(psi) >= (base - sigma - cross_a - cross_b - 2M_a - 2M_b - threshold^2)
        //                 / psi_amplitude
        // which is the loose form below. It admits every real approach and some cycles besides.
        //
        // The two cross modes are not independent of the base term; they are the cross term of
        // a square. Completing it instead,
        //     q = |W0 + dr|^2 >= (|dr| - |W0|)^2,  so  q <= D^2  implies  |dr| <= |W0| + D,
        // which drops both cross modes from the numerator and folds their effect into a larger
        // constant threshold. The replacements are frame invariant and so carry no anchor
        // interpolation error of their own, but the tight form keeps less slack in reserve, so
        // it has to charge the amplitude tracks' interpolation error explicitly. That is the
        // phase_interpolation_relative_error widening on its numerator and denominator.
        //
        // Neither form is uniformly better, and both are necessary conditions, so the tighter
        // of the two is taken and the result remains conservative.
        //
        // Collapsing the ratio to one scalar is only valid if that scalar is a lower bound over
        // the whole interval, and sampling it at the three anchors is not, since the parabolas
        // move between them. Numerator and denominator are both quadratic in x, so the
        // stationary condition of their ratio reduces to a quadratic, the cubic terms cancelling
        // in N'D - ND':
        //     (n2*d1 - n1*d2)*x^2 + 2*(n2*d0 - n0*d2)*x + (n1*d0 - n0*d1) = 0
        // The minimum is therefore at an endpoint or at one of at most two interior stationary
        // points. Roots are clamped into [-1, 1] rather than range-tested, so a root outside the
        // interval lands on an endpoint that is already a candidate and every lane runs the same
        // straight-line code; the linear root covers the case where the leading coefficient
        // vanishes.
        //
        // Written as a macro so the loose and tight forms below inline with different numerator
        // expressions without those being materialized into registers first.
        //
        // The denominator is the psi amplitude, non-negative at the anchors but able to dip
        // through zero between them when the two orbits are near co-orbital. There the ratio is
        // unbounded below and says nothing about the separation, so the pair emits every cycle
        // and the confirm stage decides. Clamping the denominator instead would produce a large
        // positive ratio, i.e. a prune, which is backwards. A minimum denominator at or below
        // 1e-6 detects this and returns -1.
        #define COMPUTE_EXACT_MINIMUM_ALIGNMENT_COSINE(OUTPUT_MINIMUM_, NUMERATOR_QUADRATIC_, NUMERATOR_LINEAR_, NUMERATOR_CONSTANT_, DENOMINATOR_GUARD_) \
        { \
            const float denominator_scale_ = 1.0f - (DENOMINATOR_GUARD_); \
            const float denominator_quadratic_ = psi_mode_amplitude_quadratic_km2 * denominator_scale_; \
            const float denominator_linear_ = psi_mode_amplitude_linear_km2 * denominator_scale_; \
            const float denominator_constant_ = psi_mode_amplitude_center_km2 * denominator_scale_; \
            \
            float denominator_vertex_ = -0.5f * denominator_linear_ / ((fabsf(denominator_quadratic_) > 1e-30f) ? denominator_quadratic_ : 1e-30f); \
            denominator_vertex_ = fminf(fmaxf(denominator_vertex_, -1.0f), 1.0f); \
            const float minimum_denominator_ = fminf( \
                fminf( \
                    denominator_constant_ - denominator_linear_ + denominator_quadratic_, \
                    denominator_constant_ + denominator_linear_ + denominator_quadratic_), \
                denominator_constant_ + denominator_vertex_ * (denominator_linear_ + denominator_vertex_ * denominator_quadratic_)); \
            \
            const float stationary_quadratic_ = (NUMERATOR_QUADRATIC_) * denominator_linear_ - (NUMERATOR_LINEAR_) * denominator_quadratic_; \
            const float stationary_linear_ = 2.0f * ((NUMERATOR_QUADRATIC_) * denominator_constant_ - (NUMERATOR_CONSTANT_) * denominator_quadratic_); \
            const float stationary_constant_ = (NUMERATOR_LINEAR_) * denominator_constant_ - (NUMERATOR_CONSTANT_) * denominator_linear_; \
            \
            const float stationary_discriminant_sqrt_ = sqrtf(fmaxf(stationary_linear_ * stationary_linear_ - 4.0f * stationary_quadratic_ * stationary_constant_, 0.0f)); \
            const float inverse_twice_stationary_quadratic_ = 0.5f / ((fabsf(stationary_quadratic_) > 1e-30f) ? stationary_quadratic_ : 1e-30f); \
            \
            const float stationary_root_plus_ = fminf(fmaxf((-stationary_linear_ + stationary_discriminant_sqrt_) * inverse_twice_stationary_quadratic_, -1.0f), 1.0f); \
            const float stationary_root_minus_ = fminf(fmaxf((-stationary_linear_ - stationary_discriminant_sqrt_) * inverse_twice_stationary_quadratic_, -1.0f), 1.0f); \
            const float stationary_linear_root_ = fminf(fmaxf(-stationary_constant_ / ((fabsf(stationary_linear_) > 1e-30f) ? stationary_linear_ : 1e-30f), -1.0f), 1.0f); \
            \
            const float candidate_normalized_times_[5] = { -1.0f, 1.0f, stationary_root_plus_, stationary_root_minus_, stationary_linear_root_ }; \
            float minimum_ratio_ = 1e30f; \
            \
            _Pragma("unroll") \
            for (int candidate_index_ = 0; candidate_index_ < 5; ++candidate_index_) { \
                const float normalized_time_ = candidate_normalized_times_[candidate_index_]; \
                minimum_ratio_ = fminf( \
                    minimum_ratio_, \
                    (NUMERATOR_CONSTANT_ + normalized_time_ * ((NUMERATOR_LINEAR_) + normalized_time_ * (NUMERATOR_QUADRATIC_))) \
                    / fmaxf(denominator_constant_ + normalized_time_ * (denominator_linear_ + normalized_time_ * denominator_quadratic_), 1e-9f)); \
            } \
            \
            (OUTPUT_MINIMUM_) = (minimum_denominator_ <= 1e-6f) ? -1.0f : minimum_ratio_; \
        }

        // Evaluates exact minimum alignment cosine for both loose and tight forms.
        float loose_minimum_alignment_cosine;
        COMPUTE_EXACT_MINIMUM_ALIGNMENT_COSINE(
            loose_minimum_alignment_cosine,
            base_distance_squared_quadratic_km2 - sigma_mode_amplitude_quadratic_km2 - object_a_cross_mode_amplitude_quadratic_km2 - object_b_cross_mode_amplitude_quadratic_km2 - threshold_squared_quadratic_km2,
            base_distance_squared_linear_km2 - sigma_mode_amplitude_linear_km2 - object_a_cross_mode_amplitude_linear_km2 - object_b_cross_mode_amplitude_linear_km2 - threshold_squared_linear_km2,
            base_distance_squared_center_km2 - sigma_mode_amplitude_center_km2 - object_a_cross_mode_amplitude_center_km2 - object_b_cross_mode_amplitude_center_km2 - threshold_squared_center_km2 - second_mode_a_km2 - second_mode_b_km2,
            0.0f)

        float tight_minimum_alignment_cosine;
        COMPUTE_EXACT_MINIMUM_ALIGNMENT_COSINE(
            tight_minimum_alignment_cosine,
            -sigma_mode_amplitude_quadratic_km2 - phase_interpolation_relative_error * (sigma_mode_amplitude_quadratic_km2 + psi_mode_amplitude_quadratic_km2),
            -sigma_mode_amplitude_linear_km2 - phase_interpolation_relative_error * (sigma_mode_amplitude_linear_km2 + psi_mode_amplitude_linear_km2),
            tight_discriminant_lower_bound_km2 + psi_mode_amplitude_center_km2
                - phase_interpolation_relative_error
                    * (sigma_mode_amplitude_center_km2 + psi_mode_amplitude_center_km2),
            fminf(phase_interpolation_relative_error, 0.99f))
        float minimum_alignment_cosine = fmaxf(loose_minimum_alignment_cosine, tight_minimum_alignment_cosine);
        #undef COMPUTE_EXACT_MINIMUM_ALIGNMENT_COSINE

        bool evaluate_arc_brackets = (pair_is_valid && !modes_are_degenerate
            && !fast_cycle_overflow && fast_cycle_count > 0 && minimum_alignment_cosine <= 1.0f);

        bool arc_segment_overflow = false;
        if (evaluate_arc_brackets) {
            const float inverse_sigma_rate_min_per_rad = (float)inverse_effective_sigma_rate_min_per_rad;
            const float two_pi_fp32 = (float)TWO_PI;
            const float inverse_two_pi_fp32 = (float)INV_TWO_PI;
            const float fast_cycle_period_minutes = two_pi_fp32 * inverse_sigma_rate_min_per_rad;
            const float first_fast_cycle_time_minutes =
                (two_pi_fp32 * (float)first_fast_cycle_index - sigma_start_radians)
                * inverse_sigma_rate_min_per_rad;
            const float half_horizon_float_minutes = half_horizon_minutes;
            const float inverse_half_horizon_per_minute_local = inverse_half_horizon_per_minute;
            const float horizon_float_minutes_local = horizon_float_minutes;
            float first_normalized_time = (first_fast_cycle_time_minutes - half_horizon_float_minutes) * inverse_half_horizon_per_minute_local;
            float first_psi_radians = initial_psi_mean_anomaly_radians + raw_psi_rate_rad_per_min * first_fast_cycle_time_minutes - (psi_phase_center_radians + first_normalized_time * (psi_phase_linear_radians + first_normalized_time * psi_phase_quadratic_radians));
            float last_fast_cycle_time_minutes = first_fast_cycle_time_minutes + (float)(fast_cycle_count - 1) * fast_cycle_period_minutes;
            float last_normalized_time = (last_fast_cycle_time_minutes - half_horizon_float_minutes) * inverse_half_horizon_per_minute_local;
            float last_psi_radians = initial_psi_mean_anomaly_radians + raw_psi_rate_rad_per_min * last_fast_cycle_time_minutes - (psi_phase_center_radians + last_normalized_time * (psi_phase_linear_radians + last_normalized_time * psi_phase_quadratic_radians));
            float psi_step_per_cycle = (fast_cycle_count > 1) ? (last_psi_radians - first_psi_radians) / (float)(fast_cycle_count - 1) : 0.0f;
            first_psi_radians -= two_pi_fp32 * rintf(first_psi_radians * inverse_two_pi_fp32);
            psi_step_per_cycle -= two_pi_fp32 * rintf(psi_step_per_cycle * inverse_two_pi_fp32);
            const float inverse_fast_cycle_period_per_minute = 1.0f / fast_cycle_period_minutes;

            // Extends live cycle bounds by +/-1 cycle to cover partial boundary cycles at t = 0 and t = H.
            int first_live_cycle_offset = (int)ceilf(-first_fast_cycle_time_minutes * inverse_fast_cycle_period_per_minute) - 1;
            if (first_live_cycle_offset < 0) first_live_cycle_offset = 0;
            int last_live_cycle_offset = (int)floorf((horizon_float_minutes_local - first_fast_cycle_time_minutes) * inverse_fast_cycle_period_per_minute) + 1;
            if (last_live_cycle_offset > fast_cycle_count - 1) last_live_cycle_offset = fast_cycle_count - 1;
            int live_cycle_count = (last_live_cycle_offset >= first_live_cycle_offset)
                ? (last_live_cycle_offset - first_live_cycle_offset + 1) : 0;

            if (live_cycle_count > 0) {
                float first_live_psi_radians = first_psi_radians + (float)first_live_cycle_offset * psi_step_per_cycle;
                first_live_psi_radians -= two_pi_fp32 * rintf(first_live_psi_radians * inverse_two_pi_fp32);

                // Computes candidate arc half-width in fast cycles.
                // Clamps alignment cosine at 1 - 1e-7 to avoid the acos derivative singularity.
                float alignment_half_angle_radians = acosf(fmaxf(-1.0f, fminf(minimum_alignment_cosine, 1.0f - 1e-7f)));
                float absolute_psi_step_per_cycle = fabsf(psi_step_per_cycle);
                bool alignment_spans_all_cycles = (absolute_psi_step_per_cycle < 1e-6f)
                    || (alignment_half_angle_radians >= 3.14159f);
                float arc_half_width_cycles = alignment_half_angle_radians
                    / fmaxf(absolute_psi_step_per_cycle, 1e-30f) + K2_ARC_HALF_WIDTH_PADDING_CYCLES;

                // Accounts for nonlinear phase curvature across the cycle span.
                float psi_quadratic_cycle_coefficient = psi_phase_quadratic_radians
                    * (fast_cycle_period_minutes / half_horizon_float_minutes)
                    * (fast_cycle_period_minutes / half_horizon_float_minutes);
                float arc_placement_error_radians = fabsf(psi_quadratic_cycle_coefficient)
                    * (float)(fast_cycle_count - 1) * (float)(fast_cycle_count - 1) * 0.25f;

                // Charges the drag terms the parabola could not hold. The expansion above kept
                // each drag term only through x^2, so what is missing is exactly the higher part
                // of each polynomial:
                //
                //   cubic     x^3
                //   quartic   x^4 + 4x^3
                //   quintic   x^5 + 5x^4 + 10x^3
                //
                // Each is bounded by evaluating it at the largest |x| the live cycle range
                // reaches, which is one of its two endpoints since every term is monotone in |x|.
                // The sum widens the arc, so an over-estimate costs cycles and never drops one.
                {
                    const float live_start_normalized_time = (first_fast_cycle_time_minutes
                        + (float)first_live_cycle_offset * fast_cycle_period_minutes
                        - half_horizon_float_minutes) * inverse_half_horizon_per_minute_local;
                    const float live_end_normalized_time = (first_fast_cycle_time_minutes
                        + (float)last_live_cycle_offset * fast_cycle_period_minutes
                        - half_horizon_float_minutes) * inverse_half_horizon_per_minute_local;
                    const float maximum_absolute_normalized_time = fmaxf(
                        fabsf(live_start_normalized_time), fabsf(live_end_normalized_time));
                    const float normalized_time_cubed = maximum_absolute_normalized_time
                        * maximum_absolute_normalized_time * maximum_absolute_normalized_time;
                    const float normalized_time_fourth = normalized_time_cubed * maximum_absolute_normalized_time;
                    const float normalized_time_fifth = normalized_time_fourth * maximum_absolute_normalized_time;

                    arc_placement_error_radians += fabsf(psi_cubic_normalized_coefficient) * normalized_time_cubed
                        + fabsf(psi_quartic_normalized_coefficient) * (normalized_time_fourth + 4.0f * normalized_time_cubed)
                        + fabsf(psi_quintic_normalized_coefficient) * (normalized_time_fifth + 5.0f * normalized_time_fourth + 10.0f * normalized_time_cubed);
                }
                arc_half_width_cycles += arc_placement_error_radians
                    / fmaxf(absolute_psi_step_per_cycle, 1e-30f);

                // Adds phase interpolation error allowance asin(sqrt(2) * rel_err).
                {
                    const float complex_error_ratio = 1.41421356f * interpolation_relative_error;
                    const float phase_error_bound_radians = (complex_error_ratio < 0.999f)
                        ? asinf(complex_error_ratio) : 3.14159265f;
                    arc_half_width_cycles += phase_error_bound_radians
                        / fmaxf(absolute_psi_step_per_cycle, 1e-30f);
                }
                float last_live_psi_radians = first_live_psi_radians
                    + (float)(live_cycle_count - 1) * psi_step_per_cycle;
                int first_alignment_index = 0;
                int last_alignment_index = 0;
                if (!alignment_spans_all_cycles) {
                    first_alignment_index = (int)floorf((fminf(first_live_psi_radians, last_live_psi_radians)
                        - alignment_half_angle_radians) * inverse_two_pi_fp32);
                    last_alignment_index = (int)ceilf((fmaxf(first_live_psi_radians, last_live_psi_radians)
                        + alignment_half_angle_radians) * inverse_two_pi_fp32);
                }
                int arc_segment_count = alignment_spans_all_cycles
                    ? 1 : (last_alignment_index - first_alignment_index + 1);
                // Past the cap the pair is handed to the persistent path below, which covers the
                // whole horizon in a single record: cheaper than a long arc list, and never drops
                // a cycle. Only slow-beat geometry reaches it.
                arc_segment_overflow = (arc_segment_count > K2_MAX_ARC_SEGMENTS_PER_PAIR);

                // Live-cycle offsets are relative to the first fast cycle in the horizon.
                // Alignment indices enumerate multiples of 2*pi in psi.
                if (!arc_segment_overflow) {
                    // Emitted arcs are kept disjoint and increasing. When the beat is slow,
                    // neighboring alignments sit closer together than one arc width, so their
                    // arcs would overlap and hand the confirm stage the same cycles twice.
                    // Starting each arc past the previous one's end drops no cycle: the union of
                    // the clamped arcs is the union of the unclamped ones.
                    int previous_last_live_cycle = -1;
                    for (int segment_index = 0; segment_index < arc_segment_count; ++segment_index) {
                        int first_segment_cycle;
                        int last_segment_cycle;
                        if (alignment_spans_all_cycles) {
                            first_segment_cycle = 0;
                            last_segment_cycle = live_cycle_count - 1;
                        } else {
                            int alignment_index = (psi_step_per_cycle > 0.0f)
                                ? (first_alignment_index + segment_index)
                                : (last_alignment_index - segment_index);
                            float center_cycle_offset = ((float)alignment_index * two_pi_fp32
                                - first_live_psi_radians) / psi_step_per_cycle;
                            first_segment_cycle = (int)ceilf(center_cycle_offset - arc_half_width_cycles);
                            last_segment_cycle = (int)floorf(center_cycle_offset + arc_half_width_cycles);
                        }
                        if (first_segment_cycle < 0) first_segment_cycle = 0;
                        if (last_segment_cycle > live_cycle_count - 1) last_segment_cycle = live_cycle_count - 1;
                        if (first_segment_cycle <= previous_last_live_cycle) first_segment_cycle = previous_last_live_cycle + 1;
                        if (last_segment_cycle < first_segment_cycle) continue;
                        previous_last_live_cycle = last_segment_cycle;

                        CandidateArc arc;
                        arc.object_a_index = object_pair.object_a_index;
                        arc.object_b_index = object_pair.object_b_index;
                        arc.start_time_minutes = first_fast_cycle_time_minutes
                            + (float)(first_live_cycle_offset + first_segment_cycle) * fast_cycle_period_minutes;
                        arc.end_time_minutes = first_fast_cycle_time_minutes
                            + (float)(first_live_cycle_offset + last_segment_cycle) * fast_cycle_period_minutes;

                        // Reserve one contiguous range per emitting warp, replacing one contended
                        // global atomic per arc with one reservation while preserving lane order.
                        emit_warp_compacted(__activemask(), candidate_arcs, candidate_arc_count,
                                            candidate_arc_capacity, true, arc);
                    }
                }
            }
        }

        // Degenerate and over-cap pairs cover the full horizon. Slow-beat pairs use bounded
        // alignment windows in the same persistent-arc queue.
        const float two_pi_fp32 = (float)TWO_PI;
        const float inverse_two_pi_fp32 = (float)INV_TWO_PI;
        const float half_horizon_for_persist_minutes = half_horizon_minutes;
        const float inverse_half_horizon_for_persist = inverse_half_horizon_per_minute;
        float start_beat_phase_radians = initial_psi_mean_anomaly_radians - psi_phase_anchors_radians[0];
        float end_beat_phase_radians = initial_psi_mean_anomaly_radians + raw_psi_rate_rad_per_min * horizon_float
            + (object_a.half_mean_anomaly_acceleration_rad_per_min2 - object_b.half_mean_anomaly_acceleration_rad_per_min2)
            * horizon_float * horizon_float - psi_phase_anchors_radians[2];
        float effective_beat_rate_rad_per_min = (end_beat_phase_radians - start_beat_phase_radians) / horizon_float;

        {
            bool emit_persistent_arc = modes_are_degenerate
                || (pair_is_valid && (fast_cycle_overflow || arc_segment_overflow));
            PersistentArc persistent_arc;
            persistent_arc.object_a_index = object_pair.object_a_index;
            persistent_arc.object_b_index = object_pair.object_b_index;
            persistent_arc.start_time_minutes = 0.0f;
            persistent_arc.end_time_minutes = horizon_float;
            emit_warp_compacted(__activemask(), persistent_arcs, persistent_arc_count,
                                persistent_arc_capacity, emit_persistent_arc, persistent_arc);
        }

        if (pair_is_valid && !modes_are_degenerate && !fast_cycle_overflow
            && !arc_segment_overflow && fabsf(effective_beat_rate_rad_per_min) > 1e-12f) {
            float inverse_effective_beat_rate_min_per_rad = 1.0f / effective_beat_rate_rad_per_min;
            float inverse_raw_beat_rate_min_per_rad = 1.0f / raw_psi_rate_rad_per_min;
            int first_beat_alignment_index = (int)floorf(fminf(start_beat_phase_radians, end_beat_phase_radians)
                * inverse_two_pi_fp32) - 1;
            int last_beat_alignment_index = (int)ceilf(fmaxf(start_beat_phase_radians, end_beat_phase_radians)
                * inverse_two_pi_fp32) + 1;

            for (int beat_alignment_index = first_beat_alignment_index;
                 beat_alignment_index <= last_beat_alignment_index; ++beat_alignment_index) {
                float target_phase_radians = two_pi_fp32 * (float)beat_alignment_index;
                float center_time_minutes = (target_phase_radians - start_beat_phase_radians)
                    * inverse_effective_beat_rate_min_per_rad;

                // Two Newton steps onto the target beat phase. The first estimate above inverts
                // the average beat rate, which ignores the drag polynomial's curvature; these
                // iterations put the time back on the phase the parabolic track actually predicts.
                #pragma unroll
                for (int refinement_iteration = 0; refinement_iteration < 2; ++refinement_iteration) {
                    float normalized_time = (center_time_minutes - half_horizon_for_persist_minutes)
                        * inverse_half_horizon_for_persist;
                    float interpolated_psi_phase = psi_phase_center_radians + normalized_time * (psi_phase_linear_radians + normalized_time * psi_phase_quadratic_radians);
                    float current_beat_phase_radians = initial_psi_mean_anomaly_radians
                        + raw_psi_rate_rad_per_min * center_time_minutes - interpolated_psi_phase;
                    center_time_minutes += (target_phase_radians - current_beat_phase_radians)
                        * inverse_raw_beat_rate_min_per_rad;
                }

                float normalized_center_time = (center_time_minutes - half_horizon_for_persist_minutes)
                    * inverse_half_horizon_for_persist;
                float base_distance_squared_km2 = base_distance_squared_center_km2 + normalized_center_time * (base_distance_squared_linear_km2 + normalized_center_time * base_distance_squared_quadratic_km2);
                float psi_mode_amplitude_km2 = psi_mode_amplitude_center_km2 + normalized_center_time * (psi_mode_amplitude_linear_km2 + normalized_center_time * psi_mode_amplitude_quadratic_km2);
                float sigma_mode_amplitude_km2 = sigma_mode_amplitude_center_km2 + normalized_center_time * (sigma_mode_amplitude_linear_km2 + normalized_center_time * sigma_mode_amplitude_quadratic_km2);
                float object_a_cross_mode_amplitude_km2 = object_a_cross_mode_amplitude_center_km2 + normalized_center_time * (object_a_cross_mode_amplitude_linear_km2 + normalized_center_time * object_a_cross_mode_amplitude_quadratic_km2);
                float object_b_cross_mode_amplitude_km2 = object_b_cross_mode_amplitude_center_km2 + normalized_center_time * (object_b_cross_mode_amplitude_linear_km2 + normalized_center_time * object_b_cross_mode_amplitude_quadratic_km2);

                float required_alignment_cosine = (base_distance_squared_km2 + sigma_mode_amplitude_km2 + object_a_cross_mode_amplitude_km2 + object_b_cross_mode_amplitude_km2 + second_mode_a_km2 + second_mode_b_km2
                          - inflated_radius_squared_km2) / fmaxf(psi_mode_amplitude_km2, 1e-9f);
                bool emit_persistent_arc = false;
                PersistentArc persistent_arc;
                if (required_alignment_cosine <= 1.0f) {
                    float alignment_half_angle_radians = (required_alignment_cosine < -1.0f)
                        ? (float)PI : acosf(fmaxf(-1.0f, fminf(1.0f, required_alignment_cosine)));
                    float alignment_half_width_minutes = alignment_half_angle_radians
                        * fabsf(inverse_effective_beat_rate_min_per_rad);
                    float arc_start_time_minutes = fmaxf(0.0f, center_time_minutes - alignment_half_width_minutes);
                    float arc_end_time_minutes = fminf(horizon_float, center_time_minutes + alignment_half_width_minutes);
                    if (arc_end_time_minutes > arc_start_time_minutes) {
                        persistent_arc.object_a_index = object_pair.object_a_index;
                        persistent_arc.object_b_index = object_pair.object_b_index;
                        persistent_arc.start_time_minutes = arc_start_time_minutes;
                        persistent_arc.end_time_minutes = arc_end_time_minutes;
                        emit_persistent_arc = true;
                    }
                }
                emit_warp_compacted(__activemask(), persistent_arcs, persistent_arc_count,
                                    persistent_arc_capacity, emit_persistent_arc, persistent_arc);
            }
        }
    }
}

// ============================================================================
// Host Interface: Run_k2_arc_emission
// ============================================================================
// Launches candidate and persistent arc emission on GPU from K1 surviving pairs.
void run_k2_arc_emission(
    const ObjectPair* device_pairs,
    const int* device_pair_count,
    int surviving_pair_count,
    const K2ScreeningObject* device_objects,
    float screening_radius_km,
    double horizon_minutes,
    CandidateArc* device_candidate_arcs,
    int* device_candidate_arc_count,
    int candidate_arc_capacity,
    PersistentArc* device_persistent_arcs,
    int* device_persistent_arc_count,
    int persistent_arc_capacity) {
    cudaMemset(device_candidate_arc_count, 0, sizeof(int));
    cudaMemset(device_persistent_arc_count, 0, sizeof(int));
    int kernel_block_count = (surviving_pair_count + K2_EMIT_THREADS_PER_BLOCK - 1) / K2_EMIT_THREADS_PER_BLOCK;
    if (kernel_block_count > 65535) kernel_block_count = 65535;
    emit_k2_arcs<<<kernel_block_count, K2_EMIT_THREADS_PER_BLOCK>>>(
        device_pairs,
        device_pair_count,
        device_objects,
        screening_radius_km,
        horizon_minutes,
        device_candidate_arcs,
        device_candidate_arc_count,
        candidate_arc_capacity,
        device_persistent_arcs,
        device_persistent_arc_count,
        persistent_arc_capacity);
}

}  // namespace screening
