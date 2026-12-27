// ============================================================================
// K0 Harmonic Descriptor Construction and Memory Management
// ============================================================================

// Constructs harmonic descriptors from SGP4 initializations, performs
// classification for routing, and manages device memory allocations and transfers
// for the near-earth Structure-of-Arrays (SoA).
#include "../types/descriptor.h"
#include "../math/bessel.h"
#include "../math/descriptor_math.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

namespace screening {

// ============================================================================
// CUDA Error Checking Macro
// ============================================================================
#define CUDA_OK(call) do {                                                     \
    cudaError_t cuda_error = (call);                                           \
    if (cuda_error != cudaSuccess) {                                           \
        std::fprintf(stderr, "[K0] CUDA error %s at %s:%d\n",                  \
                     cudaGetErrorString(cuda_error), __FILE__, __LINE__);      \
        return;                                                                \
    }                                                                          \
} while (0)

// ============================================================================
// Kernel: Build K0 Harmonic Descriptors
// ============================================================================
// Evaluates analytic harmonic descriptors and classification buckets for each object
// across the catalogue in parallel.
__global__ void build_k0_harmonic_descriptors(int object_count,
                                               const RawInit* initializations,
                                               K0Config config,
                                               HarmonicDescriptor* output_descriptors,
                                               uint8_t* output_classes,
                                               int* output_source_indices) {
    int object_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (object_index < object_count) {
        // Descriptors are object-local, so one object per thread exposes catalogue-wide
        // parallelism without synchronization or inter-thread dependencies.
        HarmonicDescriptor descriptor;
        DescriptorClass descriptor_class = build_and_classify_k0_descriptor(
            initializations[object_index], config, descriptor);
        output_descriptors[object_index] = descriptor;
        output_classes[object_index] = (uint8_t)descriptor_class;
        output_source_indices[object_index] = object_index;
    }
}

// ============================================================================
// Kernel: Scatter K0 Descriptors by Bucket
// ============================================================================
// Scatters unsorted descriptors into bucket-contiguous harmonic-major SoA layouts in device
// memory. The sorted order is consumed only through sorted_source_indices: the class each slot
// belongs to is implied by its position, since the counting sort laid the buckets out
// contiguously, so the classes themselves are not needed here.
__global__ void scatter_k0_descriptors_by_bucket(
    int object_count, const HarmonicDescriptor* unsorted_descriptors,
    const int* sorted_source_indices,
    const RawInit* initializations, DeviceDescriptorArrays output_arrays) {
    int object_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (object_index < object_count) {
        int source_index = sorted_source_indices[object_index];
        HarmonicDescriptor descriptor = unsorted_descriptors[source_index];

        output_arrays.arg_latitude_rate[object_index] = descriptor.arg_latitude_rate;
        output_arrays.nodal_precession_rate[object_index] = descriptor.nodal_precession_rate;
        output_arrays.mean_anomaly_rate_rad_per_min[object_index] = descriptor.mean_anomaly_rate_rad_per_min;
        output_arrays.mean_anomaly_acceleration_rad_per_min2[object_index] = descriptor.mean_anomaly_acceleration_rad_per_min2;
        output_arrays.mean_anomaly_cubic_coefficient_rad_per_min3[object_index] = descriptor.mean_anomaly_cubic_coefficient_rad_per_min3;
        output_arrays.mean_anomaly_quartic_coefficient_rad_per_min4[object_index] = descriptor.mean_anomaly_quartic_coefficient_rad_per_min4;
        output_arrays.mean_anomaly_quintic_coefficient_rad_per_min5[object_index] = descriptor.mean_anomaly_quintic_coefficient_rad_per_min5;
        output_arrays.inclination_rate_rad_per_min[object_index] = descriptor.inclination_rate_rad_per_min;
        output_arrays.raan_quadratic_coefficient_rad_per_min2[object_index] = descriptor.raan_quadratic_coefficient_rad_per_min2;
        output_arrays.initial_mean_anomaly[object_index] = descriptor.initial_mean_anomaly;
        output_arrays.initial_arg_perigee[object_index] = descriptor.initial_arg_perigee;
        output_arrays.initial_raan[object_index] = descriptor.initial_raan;
        output_arrays.effective_semi_major_axis_km[object_index] = descriptor.effective_semi_major_axis_km;
        output_arrays.prograde_inclination_factor[object_index] = descriptor.prograde_inclination_factor;
        output_arrays.retrograde_inclination_factor[object_index] = descriptor.retrograde_inclination_factor;
        output_arrays.sin_inclination[object_index] = descriptor.sin_inclination;
        output_arrays.effective_eccentricity[object_index] = descriptor.effective_eccentricity;
        output_arrays.out_of_plane_amplitude_km[object_index] = descriptor.out_of_plane_amplitude_km;
        output_arrays.k1_k2_residual_radius_km[object_index] = descriptor.k1_k2_residual_radius_km;
        output_arrays.k3_residual_radius_km[object_index] = descriptor.k3_residual_radius_km;
        output_arrays.retained_harmonic_count[object_index] = descriptor.retained_harmonic_count;
        output_arrays.norad_catalogue_ids[object_index] = initializations[source_index].norad_catalogue_id;

        // Contiguous harmonic-major plane allocation for coalesced device memory access.
        for (int harmonic_index = 0; harmonic_index < N_HARM; ++harmonic_index) {
            output_arrays.Xre[harmonic_index * output_arrays.n + object_index] = descriptor.Xre[harmonic_index];
            output_arrays.Xim[harmonic_index * output_arrays.n + object_index] = descriptor.Xim[harmonic_index];
            output_arrays.Yre[harmonic_index * output_arrays.n + object_index] = descriptor.Yre[harmonic_index];
            output_arrays.Yim[harmonic_index * output_arrays.n + object_index] = descriptor.Yim[harmonic_index];
        }
    }
}

// ============================================================================
// Device SoA Construction
// ============================================================================
// Allocates unified device memory, executes GPU harmonic construction and bucket
// sorting, and sets up host and device descriptor tables.
void build_device_soa(int object_count, const RawInit* host_initializations,
                      const K0Config& config, DeviceDescriptorArrays& device_arrays,
                      HostDescriptorArrays& host_arrays,
                      std::vector<int> harmonic_bucket_indices[K_MAX + 1],
                      std::vector<int>& routed_norad_catalogue_ids,
                      bool retain_host_descriptors) {
    if (object_count <= 0) return;

    // Device scratch arena. A persistent static allocation holding the transient
    // construction arrays (initializations, unsorted descriptors, and sorting keys).
    // Reusing it across pipeline invocations keeps cudaMalloc off the timed path.
    // The arena grows monotonically if the catalogue size
    // increases, ensuring capacity without repeated reallocation.
    static void* device_scratch_arena = nullptr;
    static size_t device_scratch_capacity_bytes = 0;
    auto align_to_256_bytes = [](size_t byte_count) {
        return (byte_count + 255u) & ~(size_t)255u;
    };
    size_t initialization_bytes = align_to_256_bytes((size_t)object_count * sizeof(RawInit));
    size_t descriptor_bytes = align_to_256_bytes((size_t)object_count * sizeof(HarmonicDescriptor));
    size_t class_bytes = align_to_256_bytes((size_t)object_count * sizeof(uint8_t));
    size_t source_index_bytes = align_to_256_bytes((size_t)object_count * sizeof(int));
    size_t sorted_source_index_bytes = align_to_256_bytes((size_t)object_count * sizeof(int));
    size_t required_device_scratch_bytes = initialization_bytes + descriptor_bytes + class_bytes
                                         + source_index_bytes + sorted_source_index_bytes;

    if (required_device_scratch_bytes > device_scratch_capacity_bytes) {
        if (device_scratch_arena) cudaFree(device_scratch_arena);
        CUDA_OK(cudaMalloc(&device_scratch_arena, required_device_scratch_bytes));
        device_scratch_capacity_bytes = required_device_scratch_bytes;
    }
    
    // Each construction array is carved from the one arena in the order its size was summed
    // above, every start 256-byte aligned. Sizes must stay in step with that sum; a mismatch
    // hands out overlapping arrays rather than failing.
    char* device_scratch_cursor = (char*)device_scratch_arena;
    RawInit* device_initializations = (RawInit*)device_scratch_cursor;
    device_scratch_cursor += initialization_bytes;
    HarmonicDescriptor* device_descriptors = (HarmonicDescriptor*)device_scratch_cursor;
    device_scratch_cursor += descriptor_bytes;
    uint8_t* device_classes = (uint8_t*)device_scratch_cursor;
    device_scratch_cursor += class_bytes;
    int* device_source_indices = (int*)device_scratch_cursor;
    device_scratch_cursor += source_index_bytes;
    int* device_sorted_source_indices = (int*)device_scratch_cursor;
    device_scratch_cursor += sorted_source_index_bytes;

    CUDA_OK(cudaMemcpyAsync(device_initializations, host_initializations,
                            object_count * sizeof(RawInit), cudaMemcpyHostToDevice, 0));

    int descriptor_block_count = (object_count + 255) / 256;
    build_k0_harmonic_descriptors<<<descriptor_block_count, 256>>>(
        object_count, device_initializations, config, device_descriptors,
        device_classes, device_source_indices);

    // The bucket sort runs on the host, so the class and index arrays need a host home too.
    // Pinned memory, since these cross the bus twice per call: classes down, sorted order back.
    // Same monotonic growth as the device arena, and likewise never freed.
    static void* host_scratch_arena = nullptr;
    static size_t host_scratch_capacity_bytes = 0;
    size_t host_class_bytes = align_to_256_bytes((size_t)object_count * sizeof(uint8_t));
    size_t host_source_index_bytes = align_to_256_bytes((size_t)object_count * sizeof(int));
    size_t required_host_scratch_bytes = host_class_bytes + host_source_index_bytes;
    if (required_host_scratch_bytes > host_scratch_capacity_bytes) {
        if (host_scratch_arena) cudaFreeHost(host_scratch_arena);
        CUDA_OK(cudaHostAlloc(&host_scratch_arena, required_host_scratch_bytes,
                              cudaHostAllocDefault));
        host_scratch_capacity_bytes = required_host_scratch_bytes;
    }
    char* host_scratch_cursor = (char*)host_scratch_arena;
    uint8_t* host_classes = (uint8_t*)host_scratch_cursor;
    host_scratch_cursor += host_class_bytes;
    int* host_source_indices = (int*)host_scratch_cursor;
    host_scratch_cursor += host_source_index_bytes;

    CUDA_OK(cudaMemcpy(host_classes, device_classes, object_count * sizeof(uint8_t),
                       cudaMemcpyDeviceToHost));
    int class_counts[256] = {0};
    {
        // The descriptor class takes one of four byte values, so a counting sort forms
        // bucket-contiguous indices in linear time without a comparison sort. The buckets are
        // laid out K=1, K=2, K=3, then ROUTE, which is what puts the routed objects in one run
        // at the end and lets device_arrays.n split the near-earth set from them.
        for (int object_index = 0; object_index < object_count; ++object_index)
            class_counts[host_classes[object_index]]++;

        int next_class_offsets[256] = {0};
        int running_offset = 0;
        for (int harmonic_count = 1; harmonic_count <= K_MAX; ++harmonic_count) {
            next_class_offsets[harmonic_count] = running_offset;
            running_offset += class_counts[harmonic_count];
        }
        next_class_offsets[255] = running_offset;

        // The sort is stable within a bucket, so each current near-earth slot is fixed by the
        // catalogue order and its class. Truth records use NORAD IDs and are mapped to these slots
        // by the verifier for the active routing configuration.
        for (int object_index = 0; object_index < object_count; ++object_index) {
            int sorted_index = next_class_offsets[host_classes[object_index]]++;
            host_source_indices[sorted_index] = object_index;
        }
    }
    CUDA_OK(cudaMemcpyAsync(device_sorted_source_indices, host_source_indices,
                            object_count * sizeof(int), cudaMemcpyHostToDevice, 0));

    device_arrays.n = 0;
    for (int harmonic_count = 1; harmonic_count <= K_MAX; ++harmonic_count)
        device_arrays.n += class_counts[harmonic_count];

    if (device_arrays.n > 0) {

        // Device SoA memory arena. The near-earth SoA planes are carved from one contiguous
        // device allocation (device_arrays.arena) rather than allocated individually, which
        // keeps the cudaMalloc count at one. Every sub-array pointer is 256-byte aligned to
        // satisfy CUDA vector memory transactions and match cudaMalloc semantics.
        const size_t double_plane_bytes = (size_t)device_arrays.n * sizeof(double);
        const size_t float_plane_bytes = (size_t)device_arrays.n * sizeof(float);
        const size_t harmonic_plane_bytes = (size_t)device_arrays.n * N_HARM * sizeof(float);
        const size_t class_plane_bytes = (size_t)device_arrays.n * sizeof(uint8_t);
        const size_t catalogue_id_plane_bytes = (size_t)device_arrays.n * sizeof(int);
        
        // Sums the exact byte footprint of the arena. Each multiplier is the number of SoA
        // planes of that type: 12 FP64 (secular rates and initial angles), 8 FP32 (radii,
        // amplitudes, and inclination factors), 4 harmonic-major FP32 planes (Xre, Xim, Yre,
        // Yim), 1 uint8 (descriptor class), and 1 int (catalogue IDs).
        const size_t device_arena_bytes = align_to_256_bytes(double_plane_bytes)*12
            + align_to_256_bytes(float_plane_bytes)*8 + align_to_256_bytes(class_plane_bytes)
            + align_to_256_bytes(harmonic_plane_bytes)*4
            + align_to_256_bytes(catalogue_id_plane_bytes);
        CUDA_OK(cudaMalloc(&device_arrays.arena, device_arena_bytes));
        char* device_arena_cursor = (char*)device_arrays.arena;
        // Each helper hands out the next 256-byte-aligned plane and advances the cursor.
        auto allocate_double_plane = [&](double*& output_plane) {
            output_plane = (double*)device_arena_cursor;
            device_arena_cursor += align_to_256_bytes(double_plane_bytes);
        };
        auto allocate_float_plane = [&](float*& output_plane) {
            output_plane = (float*)device_arena_cursor;
            device_arena_cursor += align_to_256_bytes(float_plane_bytes);
        };
        auto allocate_harmonic_plane = [&](float*& output_plane) {
            output_plane = (float*)device_arena_cursor;
            device_arena_cursor += align_to_256_bytes(harmonic_plane_bytes);
        };
        allocate_double_plane(device_arrays.arg_latitude_rate);
        allocate_double_plane(device_arrays.nodal_precession_rate);
        allocate_double_plane(device_arrays.mean_anomaly_rate_rad_per_min);
        allocate_double_plane(device_arrays.mean_anomaly_acceleration_rad_per_min2);
        allocate_double_plane(device_arrays.mean_anomaly_cubic_coefficient_rad_per_min3);
        allocate_double_plane(device_arrays.mean_anomaly_quartic_coefficient_rad_per_min4);
        allocate_double_plane(device_arrays.mean_anomaly_quintic_coefficient_rad_per_min5);
        allocate_double_plane(device_arrays.inclination_rate_rad_per_min);
        allocate_double_plane(device_arrays.raan_quadratic_coefficient_rad_per_min2);
        
        allocate_double_plane(device_arrays.initial_mean_anomaly);
        allocate_double_plane(device_arrays.initial_arg_perigee);
        allocate_double_plane(device_arrays.initial_raan);

        allocate_float_plane(device_arrays.effective_semi_major_axis_km);
        allocate_float_plane(device_arrays.prograde_inclination_factor);
        allocate_float_plane(device_arrays.retrograde_inclination_factor);
        allocate_float_plane(device_arrays.sin_inclination);
        allocate_float_plane(device_arrays.effective_eccentricity);
        allocate_float_plane(device_arrays.out_of_plane_amplitude_km);
        allocate_float_plane(device_arrays.k3_residual_radius_km);
        allocate_float_plane(device_arrays.k1_k2_residual_radius_km);

        device_arrays.retained_harmonic_count = (uint8_t*)device_arena_cursor;
        device_arena_cursor += align_to_256_bytes(class_plane_bytes);
        allocate_harmonic_plane(device_arrays.Xre);
        allocate_harmonic_plane(device_arrays.Xim);
        allocate_harmonic_plane(device_arrays.Yre);
        allocate_harmonic_plane(device_arrays.Yim);
        device_arrays.norad_catalogue_ids = (int*)device_arena_cursor;
        device_arena_cursor += align_to_256_bytes(catalogue_id_plane_bytes);

        int scatter_block_count = (device_arrays.n + 255) / 256;
        scatter_k0_descriptors_by_bucket<<<scatter_block_count, 256>>>(
            device_arrays.n, device_descriptors, device_sorted_source_indices,
            device_initializations, device_arrays);
    }

    // The counting sort put every ROUTE object after the three harmonic buckets, so the tail of
    // the sorted order past device_arrays.n is exactly the routed set: objects whose residual
    // bound exceeded the routing threshold, that needed more than K_MAX harmonics, or that SGP4
    // could not initialize. They are named by catalogue ID because they have no descriptor and
    // therefore no near-earth index.
    for (int sorted_index = device_arrays.n; sorted_index < object_count; ++sorted_index) {
        routed_norad_catalogue_ids.push_back(
            host_initializations[host_source_indices[sorted_index]].norad_catalogue_id);
    }
    // Allocates bucket index mappings contiguously from the device arena.
    int bucket_offset = 0;
    for (int harmonic_count = 1; harmonic_count <= K_MAX; ++harmonic_count) {
        device_arrays.bucket_count[harmonic_count] = class_counts[harmonic_count];
        harmonic_bucket_indices[harmonic_count].resize(class_counts[harmonic_count]);
        for (int bucket_index = 0; bucket_index < class_counts[harmonic_count]; ++bucket_index)
            harmonic_bucket_indices[harmonic_count][bucket_index] = bucket_offset + bucket_index;
        bucket_offset += class_counts[harmonic_count];
    }
    device_arrays.route_count = routed_norad_catalogue_ids.size();

    // The NORAD IDs always come back, since callers identify objects by them; the rest of the
    // descriptor fields only when the caller asked to retain them.
    host_arrays.n = device_arrays.n;
    if (device_arrays.n > 0) {
        host_arrays.norad_catalogue_ids.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.norad_catalogue_ids.data(),
                           device_arrays.norad_catalogue_ids,
                           device_arrays.n * sizeof(int), cudaMemcpyDeviceToHost));
    }
    if (device_arrays.n > 0 && retain_host_descriptors)
        copy_host_desc(device_arrays, host_arrays);
    // The scratch arrays are views into device_scratch_arena, which outlives this call.
}

// ============================================================================
// Descriptor Copy to Host
// ============================================================================
// Mirrors the descriptor SoA from device to host. Kept separate from build_device_soa
// because the screening path never reads these arrays, only the recall margin census
// does, so the transfer stays outside the timed region.
//
// One resize and one copy per plane. The order below follows the host struct's declarations,
// not the order the planes were carved from the arena, and it covers only the planes the host
// struct declares: the quartic and quintic drag coefficients have no host counterpart and are
// not copied, and the catalogue IDs are copied by build_device_soa instead, since they come
// back whether or not descriptors are retained.
//
// The scalar planes hold n elements each; the four Fourier coefficient planes hold n * N_HARM
// and keep their harmonic-major order, so a host reader indexes them as [k * n + i].
void copy_host_desc(const DeviceDescriptorArrays& device_arrays,
                    HostDescriptorArrays& host_arrays) {
    if (device_arrays.n <= 0) return;
    {
        host_arrays.arg_latitude_rate.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.arg_latitude_rate.data(), device_arrays.arg_latitude_rate,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.nodal_precession_rate.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.nodal_precession_rate.data(), device_arrays.nodal_precession_rate,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.mean_anomaly_rate_rad_per_min.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.mean_anomaly_rate_rad_per_min.data(), device_arrays.mean_anomaly_rate_rad_per_min,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.mean_anomaly_acceleration_rad_per_min2.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.mean_anomaly_acceleration_rad_per_min2.data(), device_arrays.mean_anomaly_acceleration_rad_per_min2,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.mean_anomaly_cubic_coefficient_rad_per_min3.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.mean_anomaly_cubic_coefficient_rad_per_min3.data(), device_arrays.mean_anomaly_cubic_coefficient_rad_per_min3,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.inclination_rate_rad_per_min.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.inclination_rate_rad_per_min.data(), device_arrays.inclination_rate_rad_per_min,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.raan_quadratic_coefficient_rad_per_min2.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.raan_quadratic_coefficient_rad_per_min2.data(), device_arrays.raan_quadratic_coefficient_rad_per_min2,
                           device_arrays.n * sizeof(double), cudaMemcpyDeviceToHost));
        host_arrays.initial_mean_anomaly.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.initial_mean_anomaly.data(), device_arrays.initial_mean_anomaly,
                           device_arrays.n * sizeof(RadiansD), cudaMemcpyDeviceToHost));
        host_arrays.initial_arg_perigee.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.initial_arg_perigee.data(), device_arrays.initial_arg_perigee,
                           device_arrays.n * sizeof(RadiansD), cudaMemcpyDeviceToHost));
        host_arrays.initial_raan.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.initial_raan.data(), device_arrays.initial_raan,
                           device_arrays.n * sizeof(RadiansD), cudaMemcpyDeviceToHost));
        host_arrays.effective_semi_major_axis_km.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.effective_semi_major_axis_km.data(), device_arrays.effective_semi_major_axis_km,
                           device_arrays.n * sizeof(KilometersF), cudaMemcpyDeviceToHost));
        host_arrays.prograde_inclination_factor.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.prograde_inclination_factor.data(), device_arrays.prograde_inclination_factor,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.retrograde_inclination_factor.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.retrograde_inclination_factor.data(), device_arrays.retrograde_inclination_factor,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.sin_inclination.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.sin_inclination.data(), device_arrays.sin_inclination,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.effective_eccentricity.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.effective_eccentricity.data(), device_arrays.effective_eccentricity,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.out_of_plane_amplitude_km.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.out_of_plane_amplitude_km.data(), device_arrays.out_of_plane_amplitude_km,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.k1_k2_residual_radius_km.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.k1_k2_residual_radius_km.data(), device_arrays.k1_k2_residual_radius_km,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.k3_residual_radius_km.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.k3_residual_radius_km.data(), device_arrays.k3_residual_radius_km,
                           device_arrays.n * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.retained_harmonic_count.resize(device_arrays.n);
        CUDA_OK(cudaMemcpy(host_arrays.retained_harmonic_count.data(), device_arrays.retained_harmonic_count,
                           device_arrays.n * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        host_arrays.Xre.resize(device_arrays.n * N_HARM);
        CUDA_OK(cudaMemcpy(host_arrays.Xre.data(), device_arrays.Xre,
                           device_arrays.n * N_HARM * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.Xim.resize(device_arrays.n * N_HARM);
        CUDA_OK(cudaMemcpy(host_arrays.Xim.data(), device_arrays.Xim,
                           device_arrays.n * N_HARM * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.Yre.resize(device_arrays.n * N_HARM);
        CUDA_OK(cudaMemcpy(host_arrays.Yre.data(), device_arrays.Yre,
                           device_arrays.n * N_HARM * sizeof(float), cudaMemcpyDeviceToHost));
        host_arrays.Yim.resize(device_arrays.n * N_HARM);
        CUDA_OK(cudaMemcpy(host_arrays.Yim.data(), device_arrays.Yim,
                           device_arrays.n * N_HARM * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

// ============================================================================
// Device Memory Release
// ============================================================================
// Releases the unified device memory arena and resets descriptor references.
void free_device(DeviceDescriptorArrays& device_arrays) {
    auto free_if_allocated = [](void* allocation) { if (allocation) cudaFree(allocation); };
    // Every SoA array is a view into device_arrays.arena, so one free covers all of them.
    free_if_allocated(device_arrays.arena);
    device_arrays = DeviceDescriptorArrays{};
}

}  // namespace screening
