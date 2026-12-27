// ============================================================================
// GPU Ground-Truth Conjunction Oracle
// ============================================================================

// Finds conjunctions in sampled SGP4 ephemerides. Ordinary segments use a
// conservative bounding-sphere grid; long segments use direct pair testing.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>
#include <vector>
#include "../../screening/types/oracle_api.h"

#if defined(_WIN32)
#define ORACLE_EXPORT __declspec(dllexport)
#else
#define ORACLE_EXPORT __attribute__((visibility("default")))
#endif

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
}

namespace {

// Segments above this half-chord limit bypass the spatial grid.
constexpr float GRID_SEGMENT_HALF_CHORD_LIMIT_KM = 100.0f;
constexpr float GRID_CELL_PADDING_KM = 1.0f;
constexpr size_t MINIMUM_PAIR_CAPACITY = 1u << 20;
constexpr int MAXIMUM_LONG_QUERY_BLOCKS = 65535;

struct OracleWorkspace {
    float* positions = nullptr;
    size_t position_capacity_bytes = 0;
    int* bucket_heads = nullptr;
    size_t bucket_capacity = 0;
    int* next_indices = nullptr;
    int4* cell_coordinates = nullptr;
    unsigned char* segment_classes = nullptr;
    int* long_segment_indices = nullptr;
    size_t object_capacity = 0;
    unsigned* maximum_half_chord_bits = nullptr;
    int* long_segment_count = nullptr;
    unsigned long long* pair_count = nullptr;
    int* pair_indices = nullptr;
    size_t pair_capacity = 0;
};

OracleWorkspace workspace;

template <typename T>
cudaError_t resize_device_buffer(T*& pointer, size_t& capacity, size_t required) {
    if (capacity >= required) return cudaSuccess;
    if (pointer) {
        cudaError_t status = cudaFree(pointer);
        if (status != cudaSuccess) return status;
    }
    pointer = nullptr;
    cudaError_t status = cudaMalloc(&pointer, required * sizeof(T));
    if (status == cudaSuccess) capacity = required;
    return status;
}

cudaError_t prepare_workspace(int object_count, int time_step_count,
                              unsigned hash_bucket_count, size_t pair_capacity) {
    const size_t position_bytes = static_cast<size_t>(object_count) * time_step_count
                                * 3 * sizeof(float);
    if (workspace.position_capacity_bytes < position_bytes) {
        if (workspace.positions) cudaFree(workspace.positions);
        workspace.positions = nullptr;
        cudaError_t status = cudaMalloc(&workspace.positions, position_bytes);
        if (status != cudaSuccess) return status;
        workspace.position_capacity_bytes = position_bytes;
    }
    cudaError_t status = resize_device_buffer(
        workspace.bucket_heads, workspace.bucket_capacity,
        static_cast<size_t>(hash_bucket_count));
    if (status != cudaSuccess) return status;
    if (workspace.object_capacity < static_cast<size_t>(object_count)) {
        if (workspace.next_indices) cudaFree(workspace.next_indices);
        if (workspace.cell_coordinates) cudaFree(workspace.cell_coordinates);
        if (workspace.segment_classes) cudaFree(workspace.segment_classes);
        if (workspace.long_segment_indices) cudaFree(workspace.long_segment_indices);
        workspace.next_indices = nullptr;
        workspace.cell_coordinates = nullptr;
        workspace.segment_classes = nullptr;
        workspace.long_segment_indices = nullptr;
        status = cudaMalloc(&workspace.next_indices, static_cast<size_t>(object_count) * sizeof(int));
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&workspace.cell_coordinates,
                            static_cast<size_t>(object_count) * sizeof(int4));
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&workspace.segment_classes,
                            static_cast<size_t>(object_count) * sizeof(unsigned char));
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&workspace.long_segment_indices,
                            static_cast<size_t>(object_count) * sizeof(int));
        if (status != cudaSuccess) return status;
        workspace.object_capacity = static_cast<size_t>(object_count);
    }
    if (!workspace.maximum_half_chord_bits) {
        status = cudaMalloc(&workspace.maximum_half_chord_bits, sizeof(unsigned));
        if (status != cudaSuccess) return status;
    }
    if (!workspace.long_segment_count) {
        status = cudaMalloc(&workspace.long_segment_count, sizeof(int));
        if (status != cudaSuccess) return status;
    }
    if (!workspace.pair_count) {
        status = cudaMalloc(&workspace.pair_count, sizeof(unsigned long long));
        if (status != cudaSuccess) return status;
    }
    return resize_device_buffer(workspace.pair_indices, workspace.pair_capacity,
                                pair_capacity * 2);
}

}  // namespace

// ============================================================================
// Swept-segment Geometry Primitives
// ============================================================================

// Minimum squared separation of two linear segments over a common unit-time interval.
__device__ __forceinline__ float segment_minimum_distance_squared(
                                            const float* object_a_start_position,
                                            const float* object_a_end_position,
                                            const float* object_b_start_position,
                                            const float* object_b_end_position) {
    float initial_relative_x = object_b_start_position[0] - object_a_start_position[0];
    float initial_relative_y = object_b_start_position[1] - object_a_start_position[1];
    float initial_relative_z = object_b_start_position[2] - object_a_start_position[2];

    float object_a_displacement_x = object_a_end_position[0] - object_a_start_position[0];
    float object_a_displacement_y = object_a_end_position[1] - object_a_start_position[1];
    float object_a_displacement_z = object_a_end_position[2] - object_a_start_position[2];

    float object_b_displacement_x = object_b_end_position[0] - object_b_start_position[0];
    float object_b_displacement_y = object_b_end_position[1] - object_b_start_position[1];
    float object_b_displacement_z = object_b_end_position[2] - object_b_start_position[2];

    float relative_displacement_x = object_b_displacement_x - object_a_displacement_x;
    float relative_displacement_y = object_b_displacement_y - object_a_displacement_y;
    float relative_displacement_z = object_b_displacement_z - object_a_displacement_z;

    // Minimize ||initial_relative + t * relative_displacement||^2 on [0, 1].
    float relative_displacement_squared = relative_displacement_x * relative_displacement_x
                                        + relative_displacement_y * relative_displacement_y
                                        + relative_displacement_z * relative_displacement_z;
    float initial_projection = initial_relative_x * relative_displacement_x
                             + initial_relative_y * relative_displacement_y
                             + initial_relative_z * relative_displacement_z;
    
    float segment_fraction = 0.0f;
    if (relative_displacement_squared > 0.0f) {
        segment_fraction = -initial_projection / relative_displacement_squared;
        segment_fraction = segment_fraction < 0.0f ? 0.0f : (segment_fraction > 1.0f ? 1.0f : segment_fraction);
    }
    float closest_relative_x = initial_relative_x + relative_displacement_x * segment_fraction;
    float closest_relative_y = initial_relative_y + relative_displacement_y * segment_fraction;
    float closest_relative_z = initial_relative_z + relative_displacement_z * segment_fraction;
    return closest_relative_x * closest_relative_x
         + closest_relative_y * closest_relative_y
         + closest_relative_z * closest_relative_z;
}

// ============================================================================
// Spatial-Hash Conjunction Kernels
// ============================================================================

// Hashes signed cell coordinates into a power-of-two bucket table.
__device__ __forceinline__ unsigned cell_hash(int cell_x, int cell_y, int cell_z, unsigned hash_mask) {
    unsigned hash_value = (unsigned)(cell_x * 73856093) ^ (unsigned)(cell_y * 19349663) ^ (unsigned)(cell_z * 83492791);
    return hash_value & hash_mask;
}

// Classifies one time step so an isolated long segment cannot enlarge the grid for every object.
__global__ void classify_segments(const float* positions, int object_count, int time_step_index,
                                  unsigned char* segment_classes,
                                  int* long_segment_indices, int* long_segment_count,
                                  unsigned* maximum_half_chord_bits) {
    int object_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (object_index >= object_count) return;
    const float* start_position = positions + ((size_t)time_step_index * object_count + object_index) * 3;
    const float* end_position = positions + ((size_t)(time_step_index + 1) * object_count + object_index) * 3;
    if (!isfinite(start_position[0]) || !isfinite(start_position[1]) || !isfinite(start_position[2])
        || !isfinite(end_position[0]) || !isfinite(end_position[1]) || !isfinite(end_position[2])) {
        segment_classes[object_index] = 0;
        return;
    }
    float displacement_x = end_position[0] - start_position[0];
    float displacement_y = end_position[1] - start_position[1];
    float displacement_z = end_position[2] - start_position[2];
    float half_chord_km = 0.5f * sqrtf(displacement_x * displacement_x
                                     + displacement_y * displacement_y
                                     + displacement_z * displacement_z);
    if (half_chord_km <= GRID_SEGMENT_HALF_CHORD_LIMIT_KM) {
        segment_classes[object_index] = 1;
        atomicMax(maximum_half_chord_bits, __float_as_uint(half_chord_km));
    } else {
        segment_classes[object_index] = 2;
        int index = atomicAdd(long_segment_count, 1);
        long_segment_indices[index] = object_index;
    }
}

// Inserts active trajectory segments for a single time step into the spatial
// hash grid hash table using atomic exchange operations on bucket heads.
__global__ void insert_segments_into_grid(const float* positions, int object_count,
                                          int time_step_index, float inverse_cell_size,
                                          unsigned hash_mask, int* device_bucket_heads,
                                          int* device_next_indices,
                                          int4* device_cell_coordinates,
                                          const unsigned char* segment_classes) {
    int object_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (object_index >= object_count) return;
    if (segment_classes[object_index] != 1) {
        device_cell_coordinates[object_index] = make_int4(0, 0, 0, 0);
        return;
    }
    const float* start_position = positions + ((size_t)time_step_index * object_count + object_index) * 3;
    const float* end_position = positions + ((size_t)(time_step_index + 1) * object_count + object_index) * 3;
    float center_x = 0.5f * (start_position[0] + end_position[0]);
    float center_y = 0.5f * (start_position[1] + end_position[1]);
    float center_z = 0.5f * (start_position[2] + end_position[2]);
    int cell_x = (int)floorf(center_x * inverse_cell_size);
    int cell_y = (int)floorf(center_y * inverse_cell_size);
    int cell_z = (int)floorf(center_z * inverse_cell_size);
    device_cell_coordinates[object_index] = make_int4(cell_x, cell_y, cell_z, 1);
    unsigned bucket_index = cell_hash(cell_x, cell_y, cell_z, hash_mask);
    device_next_indices[object_index] = atomicExch(&device_bucket_heads[bucket_index], object_index);
}

// Queries the 3x3x3 neighborhood of spatial grid cells around each segment,
// evaluating minimum distance against potential candidate objects.
__global__ void query_neighboring_grid_cells(const float* positions, int object_count,
                                             int time_step_index, unsigned hash_mask,
                                             float screening_radius_squared_km2,
                                             const int* device_bucket_heads,
                                             const int* device_next_indices,
                                             const int4* device_cell_coordinates,
                                             const unsigned char* segment_classes,
                                             int* device_pair_indices,
                                             unsigned long long* device_pair_count,
                                             size_t maximum_output_pairs) {
    int object_a_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (object_a_index >= object_count) return;
    if (segment_classes[object_a_index] != 1) return;
    int4 object_a_cell = device_cell_coordinates[object_a_index];
    if (object_a_cell.w == 0) return;
    const float* object_a_start_position = positions + ((size_t)time_step_index * object_count + object_a_index) * 3;
    const float* object_a_end_position = positions + ((size_t)(time_step_index + 1) * object_count + object_a_index) * 3;
    for (int cell_delta_z = -1; cell_delta_z <= 1; ++cell_delta_z) {
        for (int cell_delta_y = -1; cell_delta_y <= 1; ++cell_delta_y) {
            for (int cell_delta_x = -1; cell_delta_x <= 1; ++cell_delta_x) {
                int neighbor_cell_x = object_a_cell.x + cell_delta_x;
                int neighbor_cell_y = object_a_cell.y + cell_delta_y;
                int neighbor_cell_z = object_a_cell.z + cell_delta_z;
                unsigned bucket_index = cell_hash(neighbor_cell_x, neighbor_cell_y, neighbor_cell_z, hash_mask);
                for (int object_b_index = device_bucket_heads[bucket_index];
                     object_b_index != -1;
                     object_b_index = device_next_indices[object_b_index]) {
                    if (object_b_index <= object_a_index) continue;
                    // A bucket is a hash of the cell, not the cell itself, so unrelated cells can
                    // share it. Comparing the stored coordinates discards those collisions.
                    int4 object_b_cell = device_cell_coordinates[object_b_index];
                    if (object_b_cell.x != neighbor_cell_x || object_b_cell.y != neighbor_cell_y || object_b_cell.z != neighbor_cell_z) continue;
                    const float* object_b_start_position = positions + ((size_t)time_step_index * object_count + object_b_index) * 3;
                    const float* object_b_end_position = positions + ((size_t)(time_step_index + 1) * object_count + object_b_index) * 3;
                    if (segment_minimum_distance_squared(object_a_start_position, object_a_end_position,
                                                         object_b_start_position, object_b_end_position)
                        <= screening_radius_squared_km2) {
                        // Emits on the rising edge only: a pair already within the radius on the
                        // previous segment is mid-encounter and is not emitted again. One record
                        // therefore marks one encounter, and a pair that approaches, separates and
                        // A later re-entry is emitted as another approach.
                        bool previous_segment_hit = false;
                        if (time_step_index > 0) {
                            const float* object_a_previous_position = positions + ((size_t)(time_step_index - 1) * object_count + object_a_index) * 3;
                            const float* object_b_previous_position = positions + ((size_t)(time_step_index - 1) * object_count + object_b_index) * 3;
                            if (isfinite(object_a_previous_position[0]) && isfinite(object_b_previous_position[0])) {
                                previous_segment_hit = segment_minimum_distance_squared(
                                    object_a_previous_position, object_a_start_position,
                                    object_b_previous_position, object_b_start_position) <= screening_radius_squared_km2;
                            }
                        }
                        if (!previous_segment_hit) {
                            unsigned long long output_pair_index = atomicAdd(device_pair_count, 1ULL);
                            if (output_pair_index < maximum_output_pairs) {
                                device_pair_indices[output_pair_index * 2 + 0] = object_a_index;
                                device_pair_indices[output_pair_index * 2 + 1] = object_b_index;
                            }
                        }
                    }
                }
            }
        }
    }
}

// Checks every pair involving a long segment. Long-normal pairs are visited by the long
// segment, while long-long pairs are visited once according to catalogue index.
__global__ void query_long_segments(const float* positions, int object_count,
                                    int time_step_index, float screening_radius_squared_km2,
                                    const unsigned char* segment_classes,
                                    const int* long_segment_indices, int long_segment_count,
                                    int* device_pair_indices,
                                    unsigned long long* device_pair_count,
                                    size_t maximum_output_pairs) {
    const unsigned long long work_count =
        static_cast<unsigned long long>(long_segment_count) * object_count;
    for (unsigned long long work_index =
             static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         work_index < work_count;
         work_index += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        int long_index = static_cast<int>(work_index / object_count);
        int object_b_index = static_cast<int>(work_index % object_count);
        int object_a_index = long_segment_indices[long_index];
        const unsigned char object_b_class = segment_classes[object_b_index];
        if (object_b_class == 0 || object_b_index == object_a_index) continue;
        if (object_b_class == 2 && object_b_index < object_a_index) continue;
        const float* object_a_start = positions
            + ((size_t)time_step_index * object_count + object_a_index) * 3;
        const float* object_a_end = positions
            + ((size_t)(time_step_index + 1) * object_count + object_a_index) * 3;
        const float* object_b_start = positions
            + ((size_t)time_step_index * object_count + object_b_index) * 3;
        const float* object_b_end = positions
            + ((size_t)(time_step_index + 1) * object_count + object_b_index) * 3;
        if (segment_minimum_distance_squared(object_a_start, object_a_end,
                                             object_b_start, object_b_end)
            > screening_radius_squared_km2) {
            continue;
        }
        bool previous_segment_hit = false;
        if (time_step_index > 0) {
            const float* object_a_previous = positions
                + ((size_t)(time_step_index - 1) * object_count + object_a_index) * 3;
            const float* object_b_previous = positions
                + ((size_t)(time_step_index - 1) * object_count + object_b_index) * 3;
            if (isfinite(object_a_previous[0]) && isfinite(object_b_previous[0])) {
                previous_segment_hit = segment_minimum_distance_squared(
                    object_a_previous, object_a_start, object_b_previous, object_b_start)
                    <= screening_radius_squared_km2;
            }
        }
        if (!previous_segment_hit) {
            unsigned long long output_pair_index = atomicAdd(device_pair_count, 1ULL);
            if (output_pair_index < maximum_output_pairs) {
                device_pair_indices[output_pair_index * 2] = object_a_index;
                device_pair_indices[output_pair_index * 2 + 1] = object_b_index;
            }
        }
    }
}

// Processes one bounded ephemeris tile and drains each time step before advancing. The grid and
// position buffers therefore scale with the tile, while the caller controls truth-file storage.
extern "C" ORACLE_EXPORT
int run_gpu_oracle_grid_stream(const float* host_positions, int object_count, int time_step_count,
                               float screening_radius_km, screening::OraclePairSink pair_sink,
                               void* sink_context, screening::OracleGridStreamStats* stats) {
    if (object_count <= 1 || time_step_count <= 1 || !pair_sink) return 0;

    const size_t position_bytes = (size_t)object_count * time_step_count * 3 * sizeof(float);
    unsigned hash_bucket_count = 1024;
    while (hash_bucket_count < (unsigned)(2 * object_count) && hash_bucket_count < (1u << 22)) {
        hash_bucket_count <<= 1;
    }
    const unsigned hash_mask = hash_bucket_count - 1;
    const size_t initial_pair_capacity = std::max(
        MINIMUM_PAIR_CAPACITY, static_cast<size_t>(object_count) * 4);
    cudaError_t prepare_status = prepare_workspace(
        object_count, time_step_count, hash_bucket_count, initial_pair_capacity);
    if (prepare_status != cudaSuccess) {
        fprintf(stderr, "CUDA workspace allocation failed: %s\n",
                cudaGetErrorString(prepare_status));
        return 1;
    }
    CHECK_CUDA(cudaMemcpy(workspace.positions, host_positions, position_bytes,
                          cudaMemcpyHostToDevice));
    const int threads_per_block = 256;
    const int kernel_block_count = (object_count + threads_per_block - 1) / threads_per_block;
    std::vector<int> host_pair_indices;
    if (stats) *stats = {};

    for (int time_step_index = 0; time_step_index < time_step_count - 1; ++time_step_index) {
        CHECK_CUDA(cudaMemset(workspace.maximum_half_chord_bits, 0, sizeof(unsigned)));
        CHECK_CUDA(cudaMemset(workspace.long_segment_count, 0, sizeof(int)));
        classify_segments<<<kernel_block_count, threads_per_block>>>(
            workspace.positions, object_count, time_step_index, workspace.segment_classes,
            workspace.long_segment_indices, workspace.long_segment_count,
            workspace.maximum_half_chord_bits);

        unsigned maximum_half_chord_bits = 0;
        int long_segment_count = 0;
        CHECK_CUDA(cudaMemcpy(&maximum_half_chord_bits, workspace.maximum_half_chord_bits,
                              sizeof(unsigned), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&long_segment_count, workspace.long_segment_count,
                              sizeof(int), cudaMemcpyDeviceToHost));
        float maximum_half_chord_km = 0.0f;
        memcpy(&maximum_half_chord_km, &maximum_half_chord_bits, sizeof(float));
        if (!(maximum_half_chord_km >= 0.0f) || !isfinite(maximum_half_chord_km)) {
            maximum_half_chord_km = 0.0f;
        }
        const float inverse_cell_size = 1.0f /
            (screening_radius_km + 2.0f * maximum_half_chord_km + GRID_CELL_PADDING_KM);

        CHECK_CUDA(cudaMemset(workspace.bucket_heads, 0xFF,
                              (size_t)hash_bucket_count * sizeof(int)));
        insert_segments_into_grid<<<kernel_block_count, threads_per_block>>>(
            workspace.positions, object_count, time_step_index, inverse_cell_size, hash_mask,
            workspace.bucket_heads, workspace.next_indices, workspace.cell_coordinates,
            workspace.segment_classes);
        CHECK_CUDA(cudaMemset(workspace.pair_count, 0, sizeof(unsigned long long)));
        query_neighboring_grid_cells<<<kernel_block_count, threads_per_block>>>(
            workspace.positions, object_count, time_step_index, hash_mask,
            screening_radius_km * screening_radius_km, workspace.bucket_heads,
            workspace.next_indices, workspace.cell_coordinates, workspace.segment_classes,
            workspace.pair_indices, workspace.pair_count, workspace.pair_capacity / 2);
        if (long_segment_count > 0) {
            const long long long_work_count =
                static_cast<long long>(long_segment_count) * object_count;
            const int long_block_count = static_cast<int>(std::min(
                static_cast<long long>(MAXIMUM_LONG_QUERY_BLOCKS),
                (long_work_count + threads_per_block - 1) / threads_per_block));
            query_long_segments<<<long_block_count, threads_per_block>>>(
                    workspace.positions, object_count, time_step_index,
                    screening_radius_km * screening_radius_km, workspace.segment_classes,
                    workspace.long_segment_indices, long_segment_count,
                    workspace.pair_indices, workspace.pair_count, workspace.pair_capacity / 2);
        }

        unsigned long long pair_count = 0;
        CHECK_CUDA(cudaMemcpy(&pair_count, workspace.pair_count,
                              sizeof(pair_count), cudaMemcpyDeviceToHost));
        if (stats) {
            stats->long_segment_count += static_cast<uint64_t>(long_segment_count);
        }
        if (pair_count <= 0) continue;
        if (pair_count > workspace.pair_capacity / 2) {
            cudaError_t resize_status = resize_device_buffer(
                workspace.pair_indices, workspace.pair_capacity,
                static_cast<size_t>(pair_count) * 2);
            if (resize_status != cudaSuccess) {
                fprintf(stderr, "CUDA pair buffer allocation failed: %s\n",
                        cudaGetErrorString(resize_status));
                return 1;
            }
            CHECK_CUDA(cudaMemset(workspace.pair_count, 0, sizeof(unsigned long long)));
            query_neighboring_grid_cells<<<kernel_block_count, threads_per_block>>>(
                workspace.positions, object_count, time_step_index, hash_mask,
                screening_radius_km * screening_radius_km, workspace.bucket_heads,
                workspace.next_indices, workspace.cell_coordinates, workspace.segment_classes,
                workspace.pair_indices, workspace.pair_count, workspace.pair_capacity / 2);
            if (long_segment_count > 0) {
                const long long long_work_count =
                    static_cast<long long>(long_segment_count) * object_count;
                const int long_block_count = static_cast<int>(std::min(
                    static_cast<long long>(MAXIMUM_LONG_QUERY_BLOCKS),
                    (long_work_count + threads_per_block - 1) / threads_per_block));
                query_long_segments<<<long_block_count, threads_per_block>>>(
                        workspace.positions, object_count, time_step_index,
                        screening_radius_km * screening_radius_km, workspace.segment_classes,
                        workspace.long_segment_indices, long_segment_count,
                        workspace.pair_indices, workspace.pair_count, workspace.pair_capacity / 2);
            }
            CHECK_CUDA(cudaMemcpy(&pair_count, workspace.pair_count,
                                  sizeof(pair_count), cudaMemcpyDeviceToHost));
            if (stats) ++stats->output_retry_count;
        }

        constexpr size_t HOST_PAIR_CHUNK = 1u << 20;
        host_pair_indices.resize(
            std::min(static_cast<size_t>(pair_count), HOST_PAIR_CHUNK) * 2);
        for (size_t offset = 0; offset < static_cast<size_t>(pair_count);
             offset += HOST_PAIR_CHUNK) {
            const size_t chunk_count = std::min(
                HOST_PAIR_CHUNK, static_cast<size_t>(pair_count) - offset);
            CHECK_CUDA(cudaMemcpy(host_pair_indices.data(),
                                  workspace.pair_indices + offset * 2,
                                  chunk_count * 2 * sizeof(int), cudaMemcpyDeviceToHost));
            pair_sink(host_pair_indices.data(), static_cast<int>(chunk_count), sink_context);
        }
        if (stats) {
            stats->emitted_pair_count += pair_count;
        }
    }
    return 0;
}

