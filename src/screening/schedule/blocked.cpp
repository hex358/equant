// ============================================================================
// Memory-Bounded Block-Pair Schedule
// ============================================================================

// Radially ordered objects are processed over the upper triangle of block-pairs. Each surviving
// block-pair gathers an A-then-B K2/K3 working set and reuses fixed-capacity queues, bounding peak
// memory by the selected block size instead of the full catalogue pair count.
#include "schedule.h"

#include "../api/screening.h"
#include "../stages/stages.h"
#include "../types/pipeline_state.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace screening {
namespace {

constexpr long long MAXIMUM_BLOCKED_SURVIVOR_CAPACITY = 96000000LL;
constexpr long long MINIMUM_BLOCKED_SURVIVOR_CAPACITY = 4000000LL;
constexpr long long MAXIMUM_BLOCKED_CANDIDATE_ARC_CAPACITY = 32000000LL;
constexpr long long MINIMUM_BLOCKED_CANDIDATE_ARC_CAPACITY = 4000000LL;
constexpr int BLOCKED_PERSISTENT_ARC_CAPACITY = 4000000;
constexpr int BLOCKED_CONFIRMED_APPROACH_CAPACITY = 16000000;
constexpr int WHOLE_CATALOGUE_PERSISTENT_ARC_CAPACITY = 8000000;
constexpr int WHOLE_CATALOGUE_CONFIRMED_APPROACH_CAPACITY = 24000000;
constexpr double ADAPTIVE_QUEUE_MEMORY_FRACTION = 0.70;
constexpr double ADAPTIVE_WORST_CASE_SURVIVAL_FRACTION = 0.20;
constexpr double ADAPTIVE_WORST_CASE_ARC_FRACTION = 0.25;
constexpr int MINIMUM_ADAPTIVE_OBJECTS_PER_BLOCK = 1024;

using WallClock = std::chrono::steady_clock;

double elapsed_wall_milliseconds(WallClock::time_point interval_start_time) {
    return std::chrono::duration<double, std::milli>(
        WallClock::now() - interval_start_time).count();
}

bool allocate_device_bytes(void** destination, size_t byte_count) {
    return cudaMalloc(destination, byte_count) == cudaSuccess;
}

}  // namespace

struct BlockedScheduleContext {
    // The context owns every queue and stage event reused across block-pairs. Descriptor arrays
    // remain owned by the K0 handle and are replaced by rebind_blocked_schedule after a fresh K0.
    DeviceDescriptorArrays descriptors{};
    double horizon_minutes = 0.0;
    double screening_radius_km = 0.0;
    int object_count = 0;
    int objects_per_block = 0;
    int block_count = 0;
    bool uses_multiple_blocks = false;
    size_t adaptive_free_device_bytes = 0;

    int survivor_capacity = 0;
    int candidate_arc_capacity = 0;
    int persistent_arc_capacity = 0;
    int confirmed_approach_capacity = 0;

    float* device_k1_scratch = nullptr;
    ObjectPair* device_survivor_pairs = nullptr;
    int* device_survivor_count = nullptr;
    K2ScreeningObject* device_screening_objects = nullptr;
    K2ScreeningObject* device_block_objects = nullptr;
    double* device_block_mean_anomaly_rates = nullptr;
    CandidateArc* device_candidate_arcs = nullptr;
    int* device_candidate_arc_count = nullptr;
    PersistentArc* device_persistent_arcs = nullptr;
    int* device_persistent_arc_count = nullptr;
    ConfirmedApproach* device_confirmed_approaches = nullptr;
    int* device_confirmed_approach_count = nullptr;

    int* device_approach_count_sort_keys = nullptr;
    long long* device_approach_total_storage = nullptr;
    void* device_k3_sort_scratch = nullptr;
    size_t k3_sort_scratch_byte_count = 0;
    int k3_arc_capacity = 0;

    std::vector<int> host_radius_order_to_object;
    std::vector<float> block_lower_radius_extents;
    std::vector<float> block_upper_radius_extents;

    cudaEvent_t stage_events[5]{};
};

namespace {

void copy_geometry_to_statistics(
    const BlockedScheduleContext& context,
    BlockedScheduleStats& statistics) {
    statistics.objects_per_block = context.objects_per_block;
    statistics.block_count = context.block_count;
    statistics.survivor_capacity = context.survivor_capacity;
    statistics.candidate_arc_capacity = context.candidate_arc_capacity;
    statistics.persistent_arc_capacity = context.persistent_arc_capacity;
    statistics.confirmed_approach_capacity = context.confirmed_approach_capacity;
    statistics.adaptive_free_device_bytes = context.adaptive_free_device_bytes;
}

void reset_statistics(
    const BlockedScheduleContext& context,
    BlockedScheduleStats& statistics) {
    statistics = BlockedScheduleStats{};
    copy_geometry_to_statistics(context, statistics);
}

bool refresh_k1_block_metadata(BlockedScheduleContext& context) {
    // K1 stores the radial permutation inside its scratch arena. The host mirror maps diagnostic
    // records back to catalogue objects and the block extents eliminate radially disjoint work.
    const int* device_radius_order_to_object = reinterpret_cast<const int*>(
        context.device_k1_scratch + 10 * static_cast<size_t>(context.object_count));
    if (cudaMemcpy(
            context.host_radius_order_to_object.data(),
            device_radius_order_to_object,
            static_cast<size_t>(context.object_count) * sizeof(int),
            cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    if (context.uses_multiple_blocks) {
        k1_block_extents(
            context.descriptors,
            context.device_k1_scratch,
            context.objects_per_block,
            context.block_lower_radius_extents.data(),
            context.block_upper_radius_extents.data());
    }
    return true;
}

bool prepare_descriptor_tables(
    BlockedScheduleContext& context,
    bool measure_setup,
    BlockedScheduleStats& statistics) {
    WallClock::time_point interval_start_time;
    if (measure_setup) {
        interval_start_time = WallClock::now();
        cudaEventRecord(context.stage_events[0]);
    }
    // K2 packing and K1 radial ordering depend on descriptor values, so both are rebuilt after
    // rebind while the queue and sorting allocations remain intact.
    prepare_k2_objects_into(
        context.descriptors,
        context.horizon_minutes,
        context.device_screening_objects);
    if (measure_setup) {
        cudaEventRecord(context.stage_events[1]);
        cudaEventSynchronize(context.stage_events[1]);
        cudaEventElapsedTime(
            &statistics.k2_preparation_gpu_milliseconds,
            context.stage_events[0],
            context.stage_events[1]);
        statistics.k2_preparation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    } else {
        cudaDeviceSynchronize();
    }

    if (measure_setup) {
        interval_start_time = WallClock::now();
        cudaEventRecord(context.stage_events[0]);
    }
    k1_prep_order(
        context.descriptors,
        context.screening_radius_km,
        context.device_k1_scratch);
    if (measure_setup) {
        cudaEventRecord(context.stage_events[1]);
        cudaEventSynchronize(context.stage_events[1]);
        cudaEventElapsedTime(
            &statistics.k1_preparation_gpu_milliseconds,
            context.stage_events[0],
            context.stage_events[1]);
        statistics.k1_preparation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    } else {
        cudaDeviceSynchronize();
    }

    interval_start_time = WallClock::now();
    if (!refresh_k1_block_metadata(context)) return false;
    if (measure_setup) {
        statistics.k1_metadata_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    }
    return true;
}

bool ensure_k3_scratch(BlockedScheduleContext& context, int candidate_arc_count) {
    if (candidate_arc_count <= context.k3_arc_capacity) return true;

    if (context.device_approach_count_sort_keys) {
        cudaFree(context.device_approach_count_sort_keys);
        context.device_approach_count_sort_keys = nullptr;
    }
    if (context.device_approach_total_storage) {
        cudaFree(context.device_approach_total_storage);
        context.device_approach_total_storage = nullptr;
    }
    if (context.device_k3_sort_scratch) {
        cudaFree(context.device_k3_sort_scratch);
        context.device_k3_sort_scratch = nullptr;
    }

    // Geometric growth amortizes allocation across increasingly dense block-pairs; the additive
    // slots retain headroom when the first emitted batch is small.
    context.k3_arc_capacity = static_cast<int>(candidate_arc_count * 1.25) + 1024;
    context.k3_sort_scratch_byte_count = k3_sort_scratch_bytes(context.k3_arc_capacity);
    return allocate_device_bytes(
               reinterpret_cast<void**>(&context.device_approach_count_sort_keys),
               static_cast<size_t>(context.k3_arc_capacity + 1) * sizeof(int))
        && allocate_device_bytes(
               reinterpret_cast<void**>(&context.device_approach_total_storage),
               static_cast<size_t>(context.k3_arc_capacity + 1) * sizeof(long long))
        && (context.k3_sort_scratch_byte_count == 0
            || allocate_device_bytes(
                &context.device_k3_sort_scratch,
                context.k3_sort_scratch_byte_count));
}

template <typename Record>
bool grow_queue(Record*& queue, int& capacity, int required_count) {
    if (required_count <= capacity) return true;
    const int grown_capacity = std::max(required_count + required_count / 8 + 1024,
                                        capacity + capacity / 2);
    cudaFree(queue);
    queue = nullptr;
    if (!allocate_device_bytes(reinterpret_cast<void**>(&queue),
                               static_cast<size_t>(grown_capacity) * sizeof(Record))) {
        return false;
    }
    capacity = grown_capacity;
    return true;
}

}  // namespace

BlockedScheduleContext* create_blocked_schedule(
    const DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    double screening_radius_km,
    int requested_objects_per_block,
    bool measure_setup,
    BlockedScheduleStats& statistics) {
    if (descriptors.n <= 0) return nullptr;

    BlockedScheduleContext* context = new BlockedScheduleContext();
    context->descriptors = descriptors;
    context->horizon_minutes = horizon_minutes;
    context->screening_radius_km = screening_radius_km;
    context->object_count = descriptors.n;
    context->objects_per_block =
        (requested_objects_per_block > 0 && requested_objects_per_block < descriptors.n)
        ? requested_objects_per_block
        : descriptors.n;
    context->uses_multiple_blocks = context->objects_per_block < context->object_count;

    long long pairs_per_block_pair = static_cast<long long>(context->objects_per_block)
        * context->objects_per_block;
    context->survivor_capacity = context->uses_multiple_blocks
        ? static_cast<int>(std::min(
            MAXIMUM_BLOCKED_SURVIVOR_CAPACITY,
            std::max(MINIMUM_BLOCKED_SURVIVOR_CAPACITY, pairs_per_block_pair)))
        : static_cast<int>(std::min(
            100000000LL,
            static_cast<long long>(context->object_count) * context->object_count));
    context->candidate_arc_capacity = context->uses_multiple_blocks
        ? static_cast<int>(std::min(
            MAXIMUM_BLOCKED_CANDIDATE_ARC_CAPACITY,
            std::max(MINIMUM_BLOCKED_CANDIDATE_ARC_CAPACITY, pairs_per_block_pair)))
        : static_cast<int>(std::min(
            80000000LL,
            static_cast<long long>(context->object_count) * context->object_count));
    context->persistent_arc_capacity = context->uses_multiple_blocks
        ? BLOCKED_PERSISTENT_ARC_CAPACITY
        : WHOLE_CATALOGUE_PERSISTENT_ARC_CAPACITY;
    context->confirmed_approach_capacity = context->uses_multiple_blocks
        ? BLOCKED_CONFIRMED_APPROACH_CAPACITY
        : WHOLE_CATALOGUE_CONFIRMED_APPROACH_CAPACITY;

    if (requested_objects_per_block < 0) {
        size_t total_device_bytes = 0;
        cudaMemGetInfo(&context->adaptive_free_device_bytes, &total_device_bytes);
        const double allocation_budget_bytes =
            static_cast<double>(context->adaptive_free_device_bytes)
            * ADAPTIVE_QUEUE_MEMORY_FRACTION;

        // The queue shares are divided by each record's complete downstream footprint: 8 bytes
        // for a pair, 16 for confirmed and persistent records, and 41 for a candidate arc plus
        // its K3 key, offset, and sorting scratch.
        context->survivor_capacity = static_cast<int>(std::max(
            2000000.0, allocation_budget_bytes * 0.22 / 8.0));
        context->candidate_arc_capacity = static_cast<int>(std::max(
            1000000.0, allocation_budget_bytes * 0.55 / 41.0));
        context->confirmed_approach_capacity = static_cast<int>(std::max(
            1000000.0, allocation_budget_bytes * 0.18 / 16.0));
        context->persistent_arc_capacity = static_cast<int>(std::max(
            500000.0, allocation_budget_bytes * 0.05 / 16.0));

        // A complete catalogue pass is retained when its estimated dense queues fit. Otherwise
        // the tighter of survivor and candidate-arc capacity determines the square block edge.
        const double estimated_survivor_count = ADAPTIVE_WORST_CASE_SURVIVAL_FRACTION
            * static_cast<double>(context->object_count)
            * static_cast<double>(context->object_count - 1) * 0.5;
        if (estimated_survivor_count <= context->survivor_capacity
            && (estimated_survivor_count * ADAPTIVE_WORST_CASE_ARC_FRACTION) <= context->candidate_arc_capacity) {
            context->objects_per_block = context->object_count;
        } else {
            const double limiting_pair_count = std::min(
                static_cast<double>(context->survivor_capacity),
                static_cast<double>(context->candidate_arc_capacity)
                    / (ADAPTIVE_WORST_CASE_SURVIVAL_FRACTION * ADAPTIVE_WORST_CASE_ARC_FRACTION));
            context->objects_per_block = static_cast<int>(std::sqrt(limiting_pair_count));
            context->objects_per_block = std::max(
                context->objects_per_block,
                MINIMUM_ADAPTIVE_OBJECTS_PER_BLOCK);
            context->objects_per_block = std::min(
                context->objects_per_block,
                context->object_count);
        }
        context->uses_multiple_blocks = context->objects_per_block < context->object_count;
    }

    context->block_count =
        (context->object_count + context->objects_per_block - 1) / context->objects_per_block;
    context->host_radius_order_to_object.resize(context->object_count);
    context->block_lower_radius_extents.resize(context->block_count);
    context->block_upper_radius_extents.resize(context->block_count);
    reset_statistics(*context, statistics);

    for (cudaEvent_t& event : context->stage_events) {
        if (cudaEventCreate(&event) != cudaSuccess) {
            destroy_blocked_schedule(context);
            return nullptr;
        }
    }

    // K1 owns the radial-order scratch and survivor queue. K2 and K3 receive their own queues so
    // each stage can expose its capacity independently when a dense block-pair exceeds it.
    WallClock::time_point interval_start_time = WallClock::now();
    bool allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_k1_scratch),
        k1_scratch_floats(context->object_count) * sizeof(float));
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_survivor_pairs),
        static_cast<size_t>(context->survivor_capacity) * sizeof(ObjectPair)) && allocated;
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_survivor_count), sizeof(int)) && allocated;
    if (measure_setup) {
        statistics.k1_allocation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    }

    interval_start_time = WallClock::now();
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_candidate_arcs),
        static_cast<size_t>(context->candidate_arc_capacity) * sizeof(CandidateArc)) && allocated;
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_persistent_arcs),
        static_cast<size_t>(context->persistent_arc_capacity) * sizeof(PersistentArc)) && allocated;
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_candidate_arc_count), sizeof(int)) && allocated;
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_persistent_arc_count), sizeof(int)) && allocated;
    if (measure_setup) {
        statistics.k2_allocation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    }

    interval_start_time = WallClock::now();
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_confirmed_approaches),
        static_cast<size_t>(context->confirmed_approach_capacity) * sizeof(ConfirmedApproach))
        && allocated;
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_confirmed_approach_count), sizeof(int))
        && allocated;
    if (measure_setup) {
        statistics.k3_allocation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    }

    if (!allocated) {
        destroy_blocked_schedule(context);
        return nullptr;
    }

    if (measure_setup) {
        interval_start_time = WallClock::now();
        cudaEventRecord(context->stage_events[0]);
        // Allocation and table packing share the K2 setup interval when setup measurement is
        // enabled, matching the interval exposed by the whole-catalogue schedule.
        context->device_screening_objects = allocate_and_prepare_k2_objects(
            context->descriptors, context->horizon_minutes);
        cudaEventRecord(context->stage_events[1]);
        cudaEventSynchronize(context->stage_events[1]);
        cudaEventElapsedTime(
            &statistics.k2_preparation_gpu_milliseconds,
            context->stage_events[0], context->stage_events[1]);
        statistics.k2_preparation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    } else {
        if (!allocate_device_bytes(
                reinterpret_cast<void**>(&context->device_screening_objects),
                static_cast<size_t>(context->object_count) * sizeof(K2ScreeningObject))) {
            destroy_blocked_schedule(context);
            return nullptr;
        }
        prepare_k2_objects_into(
            context->descriptors,
            context->horizon_minutes,
            context->device_screening_objects);
        cudaDeviceSynchronize();
    }
    if (!context->device_screening_objects) {
        destroy_blocked_schedule(context);
        return nullptr;
    }

    if (measure_setup) {
        interval_start_time = WallClock::now();
        cudaEventRecord(context->stage_events[0]);
    }
    k1_prep_order(
        context->descriptors,
        context->screening_radius_km,
        context->device_k1_scratch);
    if (measure_setup) {
        cudaEventRecord(context->stage_events[1]);
        cudaEventSynchronize(context->stage_events[1]);
        cudaEventElapsedTime(
            &statistics.k1_preparation_gpu_milliseconds,
            context->stage_events[0], context->stage_events[1]);
        statistics.k1_preparation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    } else {
        cudaDeviceSynchronize();
    }

    // A block-pair is gathered as A followed by B, matching the local object identifiers K1 emits.
    interval_start_time = WallClock::now();
    if (!refresh_k1_block_metadata(*context)) {
        destroy_blocked_schedule(context);
        return nullptr;
    }
    if (measure_setup) {
        statistics.k1_metadata_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    }

    interval_start_time = WallClock::now();
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_block_objects),
        static_cast<size_t>(2 * context->objects_per_block) * sizeof(K2ScreeningObject));
    allocated = allocate_device_bytes(
        reinterpret_cast<void**>(&context->device_block_mean_anomaly_rates),
        static_cast<size_t>(2 * context->objects_per_block) * sizeof(double)) && allocated;
    if (measure_setup) {
        statistics.k2_allocation_wall_milliseconds +=
            elapsed_wall_milliseconds(interval_start_time);
    }
    if (!allocated) {
        destroy_blocked_schedule(context);
        return nullptr;
    }

    return context;
}

bool rebind_blocked_schedule(
    BlockedScheduleContext* context,
    const DeviceDescriptorArrays& descriptors,
    bool measure_setup,
    BlockedScheduleStats& statistics) {
    if (!context || descriptors.n != context->object_count) return false;
    context->descriptors = descriptors;
    reset_statistics(*context, statistics);
    return prepare_descriptor_tables(*context, measure_setup, statistics);
}

bool run_blocked_schedule(
    BlockedScheduleContext* context,
    bool measure_stages,
    BlockedBatchObserver observer,
    void* observer_data,
    BlockedScheduleStats& statistics) {
    if (!context) return false;
    copy_geometry_to_statistics(*context, statistics);
    const int* device_radius_order_to_object = reinterpret_cast<const int*>(
        context->device_k1_scratch + 10 * static_cast<size_t>(context->object_count));

    for (int block_a_index = 0; block_a_index < context->block_count; ++block_a_index) {
        for (int block_b_index = block_a_index;
             block_b_index < context->block_count;
             ++block_b_index) {
            // Radial ordering makes later B blocks monotonically farther out. Once B's lower
            // extent lies above A's upper extent, this block-pair cannot contain an annulus hit.
            if (context->uses_multiple_blocks
                && context->block_lower_radius_extents[block_b_index]
                    > context->block_upper_radius_extents[block_a_index]) {
                ++statistics.skipped_block_pair_count;
                continue;
            }

            const int block_a_offset = block_a_index * context->objects_per_block;
            const int block_a_count = std::min(
                context->objects_per_block,
                context->object_count - block_a_offset);
            const int block_b_offset = block_b_index * context->objects_per_block;
            const int block_b_count = std::min(
                context->objects_per_block,
                context->object_count - block_b_offset);
            ++statistics.launched_block_pair_count;

            WallClock::time_point interval_start_time;
            if (measure_stages) {
                interval_start_time = WallClock::now();
                cudaEventRecord(context->stage_events[0]);
            }
            // K1 emits block-local pairs into the reusable survivor queue.
            int block_survivor_count = k1_screen_block(
                context->descriptors,
                context->horizon_minutes,
                context->screening_radius_km,
                context->device_k1_scratch,
                context->device_survivor_pairs,
                context->device_survivor_count,
                context->survivor_capacity,
                block_a_offset,
                block_a_count,
                block_b_offset,
                block_b_count);
            if (measure_stages) {
                cudaEventRecord(context->stage_events[1]);
                cudaEventSynchronize(context->stage_events[1]);
                float elapsed_milliseconds = 0.0f;
                cudaEventElapsedTime(
                    &elapsed_milliseconds,
                    context->stage_events[0], context->stage_events[1]);
                statistics.k1_screening_gpu_milliseconds += elapsed_milliseconds;
                statistics.k1_screening_wall_milliseconds +=
                    elapsed_wall_milliseconds(interval_start_time);
            }

            // Device counters include attempted writes past capacity. Retaining the full count
            // makes overflow observable even though only the prefix fitting the queue is stored.
            if (block_survivor_count > context->survivor_capacity) {
                std::printf(
                    "Survivor capacity overflow: %d/%d at block (%d,%d)\n",
                    block_survivor_count,
                    context->survivor_capacity,
                    block_a_index,
                    block_b_index);
                statistics.capacity_overflow = true;
            }
            statistics.survivor_count += block_survivor_count;
            if (block_survivor_count <= 0) continue;

            if (measure_stages) {
                interval_start_time = WallClock::now();
                cudaEventRecord(context->stage_events[2]);
            }
            // Gather the two radial blocks into one contiguous working set before K2's random
            // pair reads; the local A-then-B numbering remains valid through K3 and the observer.
            k2_gather_block(
                context->device_screening_objects,
                device_radius_order_to_object,
                block_a_offset,
                block_a_count,
                block_b_offset,
                block_b_count,
                context->object_count,
                context->device_block_objects,
                context->device_block_mean_anomaly_rates);
            if (measure_stages) cudaEventRecord(context->stage_events[3]);

            run_k2_arc_emission(
                context->device_survivor_pairs,
                context->device_survivor_count,
                block_survivor_count,
                context->device_block_objects,
                static_cast<float>(context->screening_radius_km),
                context->horizon_minutes,
                context->device_candidate_arcs,
                context->device_candidate_arc_count,
                context->candidate_arc_capacity,
                context->device_persistent_arcs,
                context->device_persistent_arc_count,
                context->persistent_arc_capacity);

            if (measure_stages) {
                cudaEventRecord(context->stage_events[4]);
                cudaEventSynchronize(context->stage_events[4]);
                float elapsed_milliseconds = 0.0f;
                cudaEventElapsedTime(
                    &elapsed_milliseconds,
                    context->stage_events[2], context->stage_events[3]);
                statistics.k2_gather_gpu_milliseconds += elapsed_milliseconds;
                cudaEventElapsedTime(
                    &elapsed_milliseconds,
                    context->stage_events[3], context->stage_events[4]);
                statistics.k2_emission_gpu_milliseconds += elapsed_milliseconds;
            } else {
                cudaDeviceSynchronize();
            }

            int block_candidate_arc_count = 0;
            int block_persistent_arc_count = 0;
            cudaMemcpy(
                &block_candidate_arc_count,
                context->device_candidate_arc_count,
                sizeof(int),
                cudaMemcpyDeviceToHost);
            cudaMemcpy(
                &block_persistent_arc_count,
                context->device_persistent_arc_count,
                sizeof(int),
                cudaMemcpyDeviceToHost);
            if (measure_stages) {
                statistics.k2_blocks_wall_milliseconds +=
                    elapsed_wall_milliseconds(interval_start_time);
            }

            if (block_candidate_arc_count > context->candidate_arc_capacity
                || block_persistent_arc_count > context->persistent_arc_capacity) {
                if (!grow_queue(
                        context->device_candidate_arcs,
                        context->candidate_arc_capacity,
                        block_candidate_arc_count)
                    || !grow_queue(
                        context->device_persistent_arcs,
                        context->persistent_arc_capacity,
                        block_persistent_arc_count)) {
                    statistics.capacity_overflow = true;
                    return false;
                }
                run_k2_arc_emission(
                    context->device_survivor_pairs,
                    context->device_survivor_count,
                    block_survivor_count,
                    context->device_block_objects,
                    static_cast<float>(context->screening_radius_km),
                    context->horizon_minutes,
                    context->device_candidate_arcs,
                    context->device_candidate_arc_count,
                    context->candidate_arc_capacity,
                    context->device_persistent_arcs,
                    context->device_persistent_arc_count,
                    context->persistent_arc_capacity);
                cudaDeviceSynchronize();
                cudaMemcpy(&block_candidate_arc_count, context->device_candidate_arc_count,
                           sizeof(int), cudaMemcpyDeviceToHost);
                cudaMemcpy(&block_persistent_arc_count, context->device_persistent_arc_count,
                           sizeof(int), cudaMemcpyDeviceToHost);
                if (block_candidate_arc_count > context->candidate_arc_capacity
                    || block_persistent_arc_count > context->persistent_arc_capacity) {
                    statistics.capacity_overflow = true;
                    return false;
                }
            }
            block_candidate_arc_count = std::min(
                block_candidate_arc_count, context->candidate_arc_capacity);
            block_persistent_arc_count = std::min(
                block_persistent_arc_count, context->persistent_arc_capacity);
            statistics.candidate_arc_count += block_candidate_arc_count;
            statistics.persistent_arc_count += block_persistent_arc_count;

            int stored_block_confirmed_approach_count = 0;
            if (block_candidate_arc_count > 0) {
                // Scratch grows to the densest emitted batch and is then reused. Sorting arcs by
                // approach count keeps the variable-length K3 cycle loops coherent within warps.
                interval_start_time = WallClock::now();
                if (!ensure_k3_scratch(*context, block_candidate_arc_count)) {
                    statistics.capacity_overflow = true;
                    return false;
                }
                if (measure_stages) cudaEventRecord(context->stage_events[2]);
                run_k3_confirmation(
                    context->device_candidate_arcs,
                    block_candidate_arc_count,
                    context->device_block_objects,
                    context->device_block_mean_anomaly_rates,
                    static_cast<float>(context->screening_radius_km),
                    context->horizon_minutes,
                    context->device_approach_count_sort_keys,
                    context->device_approach_total_storage,
                    context->device_k3_sort_scratch,
                    context->k3_sort_scratch_byte_count,
                    context->device_confirmed_approaches,
                    context->device_confirmed_approach_count,
                    context->confirmed_approach_capacity);
                if (measure_stages) {
                    cudaEventRecord(context->stage_events[3]);
                    cudaEventSynchronize(context->stage_events[3]);
                    float elapsed_milliseconds = 0.0f;
                    cudaEventElapsedTime(
                        &elapsed_milliseconds,
                        context->stage_events[2], context->stage_events[3]);
                    statistics.k3_gpu_milliseconds += elapsed_milliseconds;
                } else {
                    cudaDeviceSynchronize();
                }

                int block_confirmed_approach_count = 0;
                cudaMemcpy(
                    &block_confirmed_approach_count,
                    context->device_confirmed_approach_count,
                    sizeof(int),
                    cudaMemcpyDeviceToHost);
                long long block_approach_count = 0;
                cudaMemcpy(
                    &block_approach_count,
                    context->device_approach_total_storage + block_candidate_arc_count,
                    sizeof(long long),
                    cudaMemcpyDeviceToHost);
                if (measure_stages) {
                    statistics.k3_blocks_wall_milliseconds +=
                        elapsed_wall_milliseconds(interval_start_time);
                }
                statistics.approach_count += block_approach_count;

                if (block_confirmed_approach_count > context->confirmed_approach_capacity) {
                    if (!grow_queue(
                            context->device_confirmed_approaches,
                            context->confirmed_approach_capacity,
                            block_confirmed_approach_count)) {
                        statistics.capacity_overflow = true;
                        return false;
                    }
                    run_k3_confirmation(
                        context->device_candidate_arcs,
                        block_candidate_arc_count,
                        context->device_block_objects,
                        context->device_block_mean_anomaly_rates,
                        static_cast<float>(context->screening_radius_km),
                        context->horizon_minutes,
                        context->device_approach_count_sort_keys,
                        context->device_approach_total_storage,
                        context->device_k3_sort_scratch,
                        context->k3_sort_scratch_byte_count,
                        context->device_confirmed_approaches,
                        context->device_confirmed_approach_count,
                        context->confirmed_approach_capacity);
                    cudaDeviceSynchronize();
                    cudaMemcpy(&block_confirmed_approach_count,
                               context->device_confirmed_approach_count,
                               sizeof(int), cudaMemcpyDeviceToHost);
                    if (block_confirmed_approach_count > context->confirmed_approach_capacity) {
                        statistics.capacity_overflow = true;
                        return false;
                    }
                }
                stored_block_confirmed_approach_count = std::min(
                    block_confirmed_approach_count,
                    context->confirmed_approach_capacity);
                statistics.confirmed_approach_count +=
                    stored_block_confirmed_approach_count;
            }

            // Queues are reported only after K3 has consumed them and before the next block-pair
            // overwrites them. This permits diagnostics without copying data in the normal path.
            if (observer) {
                const BlockedBatchView batch{
                    context->object_count,
                    block_a_index,
                    block_b_index,
                    block_a_offset,
                    block_a_count,
                    block_b_offset,
                    block_b_count,
                    device_radius_order_to_object,
                    context->host_radius_order_to_object.data(),
                    context->device_survivor_pairs,
                    block_survivor_count,
                    context->device_candidate_arcs,
                    block_candidate_arc_count,
                    context->device_persistent_arcs,
                    block_persistent_arc_count,
                    context->device_confirmed_approaches,
                    stored_block_confirmed_approach_count};
                observer(batch, observer_data);
            }
        }
    }

    cudaDeviceSynchronize();
    return !statistics.capacity_overflow;
}

void destroy_blocked_schedule(BlockedScheduleContext* context) {
    if (!context) return;
    cudaFree(context->device_k1_scratch);
    cudaFree(context->device_survivor_pairs);
    cudaFree(context->device_survivor_count);
    cudaFree(context->device_screening_objects);
    cudaFree(context->device_block_objects);
    cudaFree(context->device_block_mean_anomaly_rates);
    cudaFree(context->device_candidate_arcs);
    cudaFree(context->device_candidate_arc_count);
    cudaFree(context->device_persistent_arcs);
    cudaFree(context->device_persistent_arc_count);
    cudaFree(context->device_confirmed_approaches);
    cudaFree(context->device_confirmed_approach_count);
    cudaFree(context->device_approach_count_sort_keys);
    cudaFree(context->device_approach_total_storage);
    cudaFree(context->device_k3_sort_scratch);
    for (cudaEvent_t event : context->stage_events) {
        if (event) cudaEventDestroy(event);
    }
    delete context;
}

}  // namespace screening

extern "C" SCREENING_EXPORT int pipeline_run_blocked(
    const char* catalogue_data,
    const screening::K0Config* config,
    int requested_objects_per_block,
    BlockedPipelineStats* statistics) {
    // The one-shot ABI owns K0 and the blocked schedule for the duration of this call; only scalar
    // counts and stage timings cross the boundary in BlockedPipelineStats.
    if (!catalogue_data || !config || !statistics) return -1;
    std::memset(statistics, 0, sizeof(BlockedPipelineStats));

    const auto k0_start_time = std::chrono::steady_clock::now();
    void* k0_handle = k0_run_ex(catalogue_data, 0, config);
    cudaDeviceSynchronize();
    statistics->k0_milliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - k0_start_time).count();
    if (!k0_handle) return -1;

    K0Result* k0_result = static_cast<K0Result*>(k0_handle);
    statistics->total_object_count = k0_result->total_catalogue_object_count;
    statistics->near_earth_object_count = k0_result->host_descriptors.n;
    statistics->routed_object_count = static_cast<int>(
        k0_result->routed_norad_catalogue_ids.size());
    statistics->invalid_object_count = k0_result->failed_initialization_count;

    screening::BlockedScheduleStats schedule_statistics{};
    screening::BlockedScheduleContext* schedule = screening::create_blocked_schedule(
        k0_result->device_descriptors,
        config->horizon_minutes,
        config->screening_radius_km,
        requested_objects_per_block,
        true,
        schedule_statistics);
    if (!schedule) {
        k0_free(k0_handle);
        return -2;
    }

    const bool completed = screening::run_blocked_schedule(
        schedule, true, nullptr, nullptr, schedule_statistics);
    statistics->objects_per_block = schedule_statistics.objects_per_block;
    statistics->block_count = schedule_statistics.block_count;
    statistics->launched_block_pair_count = schedule_statistics.launched_block_pair_count;
    statistics->skipped_block_pair_count = schedule_statistics.skipped_block_pair_count;
    statistics->survivor_count = schedule_statistics.survivor_count;
    statistics->candidate_arc_count = schedule_statistics.candidate_arc_count;
    statistics->persistent_arc_count = schedule_statistics.persistent_arc_count;
    statistics->approach_count = schedule_statistics.approach_count;
    statistics->confirmed_approach_count = schedule_statistics.confirmed_approach_count;
    statistics->k1_milliseconds = schedule_statistics.k1_allocation_wall_milliseconds
        + schedule_statistics.k1_preparation_wall_milliseconds
        + schedule_statistics.k1_metadata_wall_milliseconds
        + schedule_statistics.k1_screening_wall_milliseconds;
    statistics->k2_milliseconds = schedule_statistics.k2_allocation_wall_milliseconds
        + schedule_statistics.k2_preparation_wall_milliseconds
        + schedule_statistics.k2_blocks_wall_milliseconds;
    statistics->k3_milliseconds = schedule_statistics.k3_allocation_wall_milliseconds
        + schedule_statistics.k3_blocks_wall_milliseconds;

    screening::destroy_blocked_schedule(schedule);
    k0_free(k0_handle);
    return completed ? 0 : -3;
}
