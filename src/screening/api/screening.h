// ============================================================================
// Public C ABI and Pipeline Statistics
// ============================================================================

#pragma once

#include "../types/config.h"

#if defined(_WIN32)
#define SCREENING_EXPORT __declspec(dllexport)
#else
#define SCREENING_EXPORT __attribute__((visibility("default")))
#endif

struct PipelineStats {
    int total_object_count;
    int near_earth_object_count;
    int routed_object_count;
    int invalid_object_count;
    // The counted survivor total can exceed stored_survivor_count when the output queue fills;
    // their difference exposes records omitted by capacity rather than by screening.
    int survivor_count;
    int stored_survivor_count;
    int candidate_arc_count;
    int persistent_arc_count;
    int confirmed_approach_count;
    // Total cycles expanded from candidate arcs, including cycles outside the final threshold.
    long long total_approach_count;
    double k0_milliseconds;
    double k1_milliseconds;
    double k2_prep_milliseconds;
    double k2_emit_milliseconds;
    // Zero when no candidate arc reaches K3.
    double k3_milliseconds;
};

struct BlockedPipelineStats {
    int total_object_count;
    int near_earth_object_count;
    int routed_object_count;
    int invalid_object_count;
    int objects_per_block;
    int block_count;
    int launched_block_pair_count;
    int skipped_block_pair_count;
    long long survivor_count;
    long long candidate_arc_count;
    long long persistent_arc_count;
    long long approach_count;
    long long confirmed_approach_count;
    double k0_milliseconds;
    double k1_milliseconds;
    double k2_milliseconds;
    double k3_milliseconds;
};

extern "C" {

// Runs catalogue ingestion and K0 descriptor construction. The returned opaque handle owns
// both the device descriptors and the host-side classification summary.
SCREENING_EXPORT void* k0_run_ex(
    const char* catalogue_data,
    int object_limit,
    const screening::K0Config* config);

// Releases every host and device allocation owned by a K0 handle.
SCREENING_EXPORT void k0_free(void* handle);

// Copies the complete descriptor SoA to the handle's host mirror on demand.
SCREENING_EXPORT void k0_materialize_host_desc(void* handle);

// Creates a reusable whole-catalogue schedule context whose device buffers grow on demand.
SCREENING_EXPORT void* pipeline_ctx_create();

// Releases the reusable buffers and CUDA events owned by a pipeline context.
SCREENING_EXPORT void pipeline_ctx_free(void* context_handle);

// Executes K0 through K3 using a reusable context. Returns 0 on success, -1 for invalid input
// or K0 failure, and -2 when a base-stage device buffer cannot be allocated.
SCREENING_EXPORT int pipeline_run_ctx(
    void* context_handle,
    const char* catalogue_data,
    const screening::K0Config* config,
    int maximum_survivors,
    int candidate_arc_capacity,
    int persistent_arc_capacity,
    int confirmed_approach_capacity,
    PipelineStats* statistics);

// One-shot K0-through-K3 entry point that creates and releases a private context.
SCREENING_EXPORT int pipeline_run(
    const char* catalogue_data,
    const screening::K0Config* config,
    int maximum_survivors,
    int candidate_arc_capacity,
    int persistent_arc_capacity,
    int confirmed_approach_capacity,
    PipelineStats* statistics);

// Executes the memory-bounded block-pair strategy. A negative block size derives the block
// geometry and queue capacities from available device memory; zero uses one catalogue-wide block.
// Returns 0 on success, -1 for invalid input or K0 failure, -2 when the schedule cannot allocate
// its base buffers, and -3 when a queue overflows or growing K3 scratch fails.
SCREENING_EXPORT int pipeline_run_blocked(
    const char* catalogue_data,
    const screening::K0Config* config,
    int requested_objects_per_block,
    BlockedPipelineStats* statistics);

}
