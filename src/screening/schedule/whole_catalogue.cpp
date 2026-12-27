// ============================================================================
// Whole-Catalogue Pipeline Driver and Context Management
// ============================================================================

// Executes the end-to-end pipeline (K0 -> K1 -> K2 prep -> K2 emit -> K3 confirmation)
// with reusable device contexts, high-resolution stage timing, and statistics collection.
#include "../types/pipeline_state.h"
#include "../types/screening_object.h"
#include "../stages/stages.h"
#include "../api/screening.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstddef>
#include <cstring>

using namespace screening;

extern "C" {

// Reusable device buffer context: allocates scratch, survivor, arc, and confirmation
// queues once and grows them on demand across successive pipeline runs, avoiding per-launch
// cudaMalloc driver overhead.
struct PipelineContext {
    float* k1_scratch = nullptr;
    int k1_scratch_capacity = 0;
    screening::ObjectPair* survivor_pairs = nullptr;
    int survivor_pair_capacity = 0;
    int* survivor_count = nullptr;
    K2ScreeningObject* screening_objects = nullptr;
    int screening_object_capacity = 0;
    CandidateArc* candidate_arcs = nullptr;
    int* candidate_arc_count = nullptr;
    int candidate_arc_capacity = 0;
    PersistentArc* persistent_arcs = nullptr;
    int* persistent_arc_count = nullptr;
    int persistent_arc_capacity = 0;
    // K3 scratch: per-arc counts, cycle offsets, CUB scan temp, ConfirmedApproach queue.
    int* approach_count_sort_keys = nullptr;
    int approach_count_sort_key_capacity = 0;
    long long* approach_total_storage = nullptr;
    int approach_total_storage_capacity = 0;
    void* k3_sort_scratch = nullptr;
    size_t k3_sort_scratch_bytes = 0;
    ConfirmedApproach* confirmed_approaches = nullptr;
    int* confirmed_approach_count = nullptr;
    int confirmed_approach_capacity = 0;
    // Four events reused as stage boundaries rather than one pair per stage. K1, K2 prep and
    // K2 emit are bracketed by [0,1], [1,2] and [2,3] in that order; K3 then reuses [0,1], which
    // is safe only because every interval is read back before the next one is recorded.
    cudaEvent_t stage_boundary_events[4];
    bool events_created = false;
};

// Grows a device buffer on demand if current capacity is insufficient.
static bool ensure_device_buffer_capacity(void** device_buffer, int* capacity,
                                          int required_elements, size_t element_size_bytes) {
    if (*device_buffer && *capacity >= required_elements) {
        return true;
    }
    if (*device_buffer) {
        cudaFree(*device_buffer);
    }
    if (cudaMalloc(device_buffer, (size_t)required_elements * element_size_bytes) != cudaSuccess) {
        *device_buffer = nullptr;
        *capacity = 0;
        return false;
    }
    *capacity = required_elements;
    return true;
}

// ============================================================================
// Pipeline Context Lifecycle (Create / Free)
// ============================================================================

SCREENING_EXPORT void* pipeline_ctx_create() {
    PipelineContext* pipeline = new PipelineContext();
    for (int event_index = 0; event_index < 4; ++event_index) {
        cudaEventCreate(&pipeline->stage_boundary_events[event_index]);
    }
    pipeline->events_created = true;
    return pipeline;
}

SCREENING_EXPORT void pipeline_ctx_free(void* context_handle) {
    PipelineContext* pipeline = static_cast<PipelineContext*>(context_handle);
    if (!pipeline) return;
    if (pipeline->k1_scratch) cudaFree(pipeline->k1_scratch);
    if (pipeline->survivor_pairs) cudaFree(pipeline->survivor_pairs);
    if (pipeline->survivor_count) cudaFree(pipeline->survivor_count);
    if (pipeline->screening_objects) cudaFree(pipeline->screening_objects);
    if (pipeline->candidate_arcs) cudaFree(pipeline->candidate_arcs);
    if (pipeline->candidate_arc_count) cudaFree(pipeline->candidate_arc_count);
    if (pipeline->persistent_arcs) cudaFree(pipeline->persistent_arcs);
    if (pipeline->persistent_arc_count) cudaFree(pipeline->persistent_arc_count);
    if (pipeline->approach_count_sort_keys) cudaFree(pipeline->approach_count_sort_keys);
    if (pipeline->approach_total_storage) cudaFree(pipeline->approach_total_storage);
    if (pipeline->k3_sort_scratch) cudaFree(pipeline->k3_sort_scratch);
    if (pipeline->confirmed_approaches) cudaFree(pipeline->confirmed_approaches);
    if (pipeline->confirmed_approach_count) cudaFree(pipeline->confirmed_approach_count);
    if (pipeline->events_created) {
        for (int event_index = 0; event_index < 4; ++event_index) {
            cudaEventDestroy(pipeline->stage_boundary_events[event_index]);
        }
    }
    delete pipeline;
}

// ============================================================================
// Pipeline Run (Reused Context)
// ============================================================================
// Config-driven pipeline on a reused context (K0 -> K1 -> K2 prep -> K2 emit -> K3 confirmation).
// Returns 0 on success, -1 on K0 failure, -2 on device out-of-memory.
SCREENING_EXPORT int pipeline_run_ctx(void* context_handle, const char* catalogue_data,
                                           const K0Config* config, int maximum_survivors,
                                           int candidate_arc_capacity, int persistent_arc_capacity,
                                           int confirmed_approach_capacity, PipelineStats* statistics) {
    PipelineContext* pipeline = static_cast<PipelineContext*>(context_handle);
    if (!pipeline || !statistics || !catalogue_data || !config) return -1;
    std::memset(statistics, 0, sizeof(PipelineStats));

    // Stage K0: CPU parse, SGP4 initialization, propagation, and device SoA construction
    auto k0_start_time = std::chrono::high_resolution_clock::now();
    void* k0_handle = k0_run_ex(catalogue_data, 0, config);
    auto k0_end_time = std::chrono::high_resolution_clock::now();
    if (!k0_handle) return -1;
    K0Result* result = (K0Result*)k0_handle;
    statistics->k0_milliseconds = std::chrono::duration<double, std::milli>(k0_end_time - k0_start_time).count();
    statistics->total_object_count = result->total_catalogue_object_count;
    statistics->near_earth_object_count = result->host_descriptors.n;
    statistics->routed_object_count = (int)result->routed_norad_catalogue_ids.size();
    statistics->invalid_object_count = result->failed_initialization_count;
    const double horizon_minutes = config->horizon_minutes;
    const double screening_radius_km = config->screening_radius_km;
    const int object_count = result->host_descriptors.n;

    // Bitwise conjunction evaluates every independent capacity check.
    bool base_buffers_ready = ensure_device_buffer_capacity((void**)&pipeline->k1_scratch, &pipeline->k1_scratch_capacity, (int)k1_scratch_floats(object_count), sizeof(float))
            & ensure_device_buffer_capacity((void**)&pipeline->survivor_pairs, &pipeline->survivor_pair_capacity, maximum_survivors, sizeof(screening::ObjectPair))
            & ensure_device_buffer_capacity((void**)&pipeline->screening_objects, &pipeline->screening_object_capacity, (object_count > 0 ? object_count : 1), sizeof(K2ScreeningObject))
            & ensure_device_buffer_capacity((void**)&pipeline->candidate_arcs, &pipeline->candidate_arc_capacity, candidate_arc_capacity, sizeof(CandidateArc))
            & ensure_device_buffer_capacity((void**)&pipeline->persistent_arcs, &pipeline->persistent_arc_capacity, persistent_arc_capacity, sizeof(PersistentArc));
    if (!pipeline->survivor_count) cudaMalloc((void**)&pipeline->survivor_count, sizeof(int));
    if (!pipeline->candidate_arc_count) cudaMalloc((void**)&pipeline->candidate_arc_count, sizeof(int));
    if (!pipeline->persistent_arc_count) cudaMalloc((void**)&pipeline->persistent_arc_count, sizeof(int));
    if (!base_buffers_ready || !pipeline->survivor_count || !pipeline->candidate_arc_count || !pipeline->persistent_arc_count) {
        k0_free(k0_handle);
        return -2;
    }

    float stage_milliseconds = 0.f;

    // Stage K1: Geometric torus screening and pair candidate pruning
    cudaEventRecord(pipeline->stage_boundary_events[0]);
    int survivor_count = k1_screen(result->device_descriptors, horizon_minutes, screening_radius_km,
                                   pipeline->k1_scratch, pipeline->survivor_pairs,
                                   pipeline->survivor_count, maximum_survivors);
    cudaEventRecord(pipeline->stage_boundary_events[1]);
    cudaEventSynchronize(pipeline->stage_boundary_events[1]);
    cudaEventElapsedTime(&stage_milliseconds, pipeline->stage_boundary_events[0], pipeline->stage_boundary_events[1]);
    statistics->k1_milliseconds = stage_milliseconds;
    statistics->survivor_count = survivor_count;
    int stored_survivor_count = (survivor_count < maximum_survivors) ? survivor_count : maximum_survivors;
    statistics->stored_survivor_count = stored_survivor_count;
    cudaMemcpy(pipeline->survivor_count, &stored_survivor_count, sizeof(int), cudaMemcpyHostToDevice);

    // Stage K2: Screening object preparation
    cudaEventRecord(pipeline->stage_boundary_events[1]);
    prepare_k2_objects_into(result->device_descriptors, horizon_minutes, pipeline->screening_objects);
    cudaEventRecord(pipeline->stage_boundary_events[2]);
    cudaEventSynchronize(pipeline->stage_boundary_events[2]);
    cudaEventElapsedTime(&stage_milliseconds, pipeline->stage_boundary_events[1], pipeline->stage_boundary_events[2]);
    statistics->k2_prep_milliseconds = stage_milliseconds;

    // Stage K2: Polynomial root isolation and candidate arc emission
    cudaEventRecord(pipeline->stage_boundary_events[2]);
    run_k2_arc_emission(pipeline->survivor_pairs, pipeline->survivor_count, stored_survivor_count,
                        pipeline->screening_objects, screening_radius_km, horizon_minutes,
                        pipeline->candidate_arcs, pipeline->candidate_arc_count, candidate_arc_capacity,
                        pipeline->persistent_arcs, pipeline->persistent_arc_count, persistent_arc_capacity);
    cudaEventRecord(pipeline->stage_boundary_events[3]);
    cudaEventSynchronize(pipeline->stage_boundary_events[3]);
    cudaEventElapsedTime(&stage_milliseconds, pipeline->stage_boundary_events[2], pipeline->stage_boundary_events[3]);
    statistics->k2_emit_milliseconds = stage_milliseconds;
    int candidate_arc_count = 0;
    int persistent_arc_count = 0;
    cudaMemcpy(&candidate_arc_count, pipeline->candidate_arc_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&persistent_arc_count, pipeline->persistent_arc_count, sizeof(int), cudaMemcpyDeviceToHost);
    statistics->candidate_arc_count = candidate_arc_count;
    statistics->persistent_arc_count = persistent_arc_count;

    // Stage K3: Arc expansion and iterative confirmation
    
    // Prepares the CUB radix-sort scratch and the approach accumulation buffers. Sort scratch
    // is sized from the current arc count rather than the capacity, so runs that emit few arcs
    // hold less memory. The prefix-sum array (approach_total_storage) needs length N+1 to hold
    // the total in its final slot.
    int stored_candidate_arc_count = (candidate_arc_count < candidate_arc_capacity) ? candidate_arc_count : candidate_arc_capacity;
    bool k3_buffers_ready = ensure_device_buffer_capacity((void**)&pipeline->approach_count_sort_keys, &pipeline->approach_count_sort_key_capacity, stored_candidate_arc_count + 1, sizeof(int))
              & ensure_device_buffer_capacity((void**)&pipeline->approach_total_storage, &pipeline->approach_total_storage_capacity, stored_candidate_arc_count + 1, sizeof(long long))
              & ensure_device_buffer_capacity((void**)&pipeline->confirmed_approaches, &pipeline->confirmed_approach_capacity, confirmed_approach_capacity > 0 ? confirmed_approach_capacity : 1, sizeof(ConfirmedApproach));
    if (!pipeline->confirmed_approach_count) cudaMalloc((void**)&pipeline->confirmed_approach_count, sizeof(int));
    size_t required_k3_sort_scratch_bytes = k3_sort_scratch_bytes(stored_candidate_arc_count);
    if (required_k3_sort_scratch_bytes > pipeline->k3_sort_scratch_bytes) {
        if (pipeline->k3_sort_scratch) cudaFree(pipeline->k3_sort_scratch);
        if (cudaMalloc(&pipeline->k3_sort_scratch, required_k3_sort_scratch_bytes) != cudaSuccess) {
            pipeline->k3_sort_scratch = nullptr;
            pipeline->k3_sort_scratch_bytes = 0;
        } else {
            pipeline->k3_sort_scratch_bytes = required_k3_sort_scratch_bytes;
        }
    }
    if (k3_buffers_ready && pipeline->confirmed_approach_count && pipeline->k3_sort_scratch && stored_candidate_arc_count > 0) {
        cudaEventRecord(pipeline->stage_boundary_events[0]);
        run_k3_confirmation(pipeline->candidate_arcs, stored_candidate_arc_count, pipeline->screening_objects,
                            result->device_descriptors.mean_anomaly_rate_rad_per_min, screening_radius_km, horizon_minutes,
                            pipeline->approach_count_sort_keys, pipeline->approach_total_storage, pipeline->k3_sort_scratch,
                            pipeline->k3_sort_scratch_bytes, pipeline->confirmed_approaches,
                            pipeline->confirmed_approach_count, confirmed_approach_capacity);
        cudaEventRecord(pipeline->stage_boundary_events[1]);
        cudaEventSynchronize(pipeline->stage_boundary_events[1]);
        cudaEventElapsedTime(&stage_milliseconds, pipeline->stage_boundary_events[0], pipeline->stage_boundary_events[1]);
        statistics->k3_milliseconds = stage_milliseconds;
        long long total_approach_count = 0;
        cudaMemcpy(&total_approach_count, pipeline->approach_total_storage + stored_candidate_arc_count,
                   sizeof(long long), cudaMemcpyDeviceToHost);
        int confirmed_approach_count = 0;
        cudaMemcpy(&confirmed_approach_count, pipeline->confirmed_approach_count, sizeof(int), cudaMemcpyDeviceToHost);
        statistics->total_approach_count = total_approach_count;
        statistics->confirmed_approach_count = confirmed_approach_count;
    }

    k0_free(k0_handle);
    return 0;
}

// ============================================================================
// Pipeline Run
// ============================================================================
// One-shot convenience wrapper (allocates and frees a private context).
SCREENING_EXPORT int pipeline_run(const char* catalogue_data, const K0Config* config,
                                       int maximum_survivors, int candidate_arc_capacity,
                                       int persistent_arc_capacity, int confirmed_approach_capacity,
                                       PipelineStats* statistics) {
    void* context_handle = pipeline_ctx_create();
    int result_code = pipeline_run_ctx(context_handle, catalogue_data, config, maximum_survivors,
                                       candidate_arc_capacity, persistent_arc_capacity,
                                       confirmed_approach_capacity, statistics);
    pipeline_ctx_free(context_handle);
    return result_code;
}

}  // extern "C"
