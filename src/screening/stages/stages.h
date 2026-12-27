// ============================================================================
// CUDA Stage Launch Interfaces
// ============================================================================

#pragma once

#include <cstddef>

#include "../types/arc.h"
#include "../types/descriptor.h"
#include "../types/screening_object.h"

namespace screening {

// Returns k=2 coefficients aligned with the latest block-local gather, or the full table when
// blocking is inactive. Owned by src/screening/stages/k2_emit.cu; a later gather replaces the view.
const K3HarmonicCorrections* active_k3_harmonic_corrections();

// Returns K3-only object state aligned with the latest block-local gather. Owned by
// src/screening/stages/k2_emit.cu; a later gather replaces the view.
const K3ConfirmationObject* active_k3_confirmation_object_table();

// Allocates and populates the device K2 working-set table from descriptor SoA arrays.
K2ScreeningObject* allocate_and_prepare_k2_objects(
    const DeviceDescriptorArrays& descriptors,
    double horizon_minutes);

// Populates caller-owned device memory with the K2 working-set table.
void prepare_k2_objects_into(
    const DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    K2ScreeningObject* device_objects);

// Screens K1 survivors and emits candidate and persistent arcs with warp-ballot compaction.
// Implemented in src/screening/stages/k2_emit.cu.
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
    int persistent_arc_capacity);

// Returns the CUB scratch-memory requirement for K3's device ordering and scan operations.
size_t k3_sort_scratch_bytes(int arc_count);

// Expands candidate arcs into per-cycle TCA minimizations. Caller-owned scratch buffers are
// reused across invocations. Implemented in src/screening/stages/k3_confirm.cu.
void run_k3_confirmation(
    const CandidateArc* device_candidate_arcs,
    int arc_count,
    const K2ScreeningObject* device_objects,
    const double* device_mean_anomaly_rates,
    float screening_radius_km,
    double horizon_minutes,
    int* device_cycle_counts,
    long long* device_cycle_offsets,
    void* device_scan_scratch,
    size_t scan_scratch_bytes,
    ConfirmedApproach* device_confirmed_approaches,
    int* device_confirmed_approach_count,
    int confirmed_approach_capacity);

}  // namespace screening

extern "C" {

// K1 launch interfaces are implemented in src/screening/stages/k1_prune.cu.
// Returns the caller-owned scratch requirement as a count of float-sized slots.
size_t k1_scratch_floats(int object_count);

// Prepares bounds, sorts objects radially, and screens the complete upper-triangular pair space.
int k1_screen(
    const screening::DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    double screening_radius_km,
    float* device_scratch,
    screening::ObjectPair* device_survivors,
    int* device_survivor_count,
    int maximum_survivors);

// Builds the bounds and radial order shared by every call in a blocked sweep.
void k1_prep_order(
    const screening::DeviceDescriptorArrays& descriptors,
    double screening_radius_km,
    float* device_scratch);

// Copies each sorted block's radial interval to the host so disjoint block-pairs can be skipped.
void k1_block_extents(
    const screening::DeviceDescriptorArrays& descriptors,
    float* device_scratch,
    int block_size,
    float* host_lower_extents,
    float* host_upper_extents);

// Screens one upper-triangular block-pair against the order prepared by k1_prep_order.
int k1_screen_block(
    const screening::DeviceDescriptorArrays& descriptors,
    double horizon_minutes,
    double screening_radius_km,
    float* device_scratch,
    screening::ObjectPair* device_survivors,
    int* device_survivor_count,
    int maximum_survivors,
    int block_a_offset,
    int block_a_count,
    int block_b_offset,
    int block_b_count);

// Gathers the two blocks into a compact A-then-B table. The returned local slots match the
// ObjectPair indices emitted by k1_screen_block. Implemented in src/screening/stages/k2_emit.cu.
void k2_gather_block(
    const screening::K2ScreeningObject* full_object_table,
    const int* permutation,
    int block_a_offset,
    int block_a_count,
    int block_b_offset,
    int block_b_count,
    int object_count,
    screening::K2ScreeningObject* block_object_table,
    double* block_mean_anomaly_rates);

}
