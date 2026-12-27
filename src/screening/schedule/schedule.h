// ============================================================================
// Memory-Bounded Schedule Interface
// ============================================================================

#pragma once

#include "../types/arc.h"
#include "../types/descriptor.h"
#include "../types/screening_object.h"

#include <cstddef>

namespace screening {

// Aggregate work counts and timing intervals for one blocked K1-K3 pass. Allocation and
// preparation intervals are populated when the context is created or rebound to a new K0 state.
struct BlockedScheduleStats {
    int objects_per_block = 0;
    int block_count = 0;
    int survivor_capacity = 0;
    int candidate_arc_capacity = 0;
    int persistent_arc_capacity = 0;
    int confirmed_approach_capacity = 0;
    size_t adaptive_free_device_bytes = 0;

    long long survivor_count = 0;
    long long candidate_arc_count = 0;
    long long persistent_arc_count = 0;
    long long approach_count = 0;
    long long confirmed_approach_count = 0;
    int launched_block_pair_count = 0;
    int skipped_block_pair_count = 0;
    bool capacity_overflow = false;

    double k1_allocation_wall_milliseconds = 0.0;
    double k1_preparation_wall_milliseconds = 0.0;
    double k1_metadata_wall_milliseconds = 0.0;
    double k1_screening_wall_milliseconds = 0.0;
    double k2_allocation_wall_milliseconds = 0.0;
    double k2_preparation_wall_milliseconds = 0.0;
    double k2_blocks_wall_milliseconds = 0.0;
    double k3_allocation_wall_milliseconds = 0.0;
    double k3_blocks_wall_milliseconds = 0.0;

    float k1_preparation_gpu_milliseconds = 0.0f;
    float k1_screening_gpu_milliseconds = 0.0f;
    float k2_preparation_gpu_milliseconds = 0.0f;
    float k2_gather_gpu_milliseconds = 0.0f;
    float k2_emission_gpu_milliseconds = 0.0f;
    float k3_gpu_milliseconds = 0.0f;
};

// Device queues remain valid until the next block-pair begins. The permutation maps the
// A-then-B local indices in every queue back to the global near-earth object index.
struct BlockedBatchView {
    int object_count;
    int block_a_index;
    int block_b_index;
    int block_a_offset;
    int block_a_count;
    int block_b_offset;
    int block_b_count;
    const int* device_radius_order_to_object;
    const int* host_radius_order_to_object;
    const ObjectPair* device_survivor_pairs;
    int survivor_count;
    const CandidateArc* device_candidate_arcs;
    int candidate_arc_count;
    const PersistentArc* device_persistent_arcs;
    int persistent_arc_count;
    const ConfirmedApproach* device_confirmed_approaches;
    int confirmed_approach_count;
};

using BlockedBatchObserver = void (*)(const BlockedBatchView& batch, void* user_data);

struct BlockedScheduleContext;

// Allocates reusable queues, prepares the K1 radial order and K2 object table, and selects the
// block geometry. requested_objects_per_block < 0 derives the geometry from free device memory;
// zero covers the complete catalogue with one block-pair.
BlockedScheduleContext* create_blocked_schedule(
    const DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    double screening_radius_km,
    int requested_objects_per_block,
    bool measure_setup,
    BlockedScheduleStats& statistics);

// Rebuilds descriptor-dependent tables while retaining every allocation and the grown K3
// scratch arena. The object count and block geometry remain unchanged.
bool rebind_blocked_schedule(
    BlockedScheduleContext* context,
    const DeviceDescriptorArrays& descriptors,
    bool measure_setup,
    BlockedScheduleStats& statistics);

// Executes the upper triangle of block-pairs. A null observer runs the production path without
// verification readback; a non-null observer receives each block's queues before they are reused.
bool run_blocked_schedule(
    BlockedScheduleContext* context,
    bool measure_stages,
    BlockedBatchObserver observer,
    void* observer_data,
    BlockedScheduleStats& statistics);

void destroy_blocked_schedule(BlockedScheduleContext* context);

}  // namespace screening
