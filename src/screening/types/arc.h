// ============================================================================
// Inter-Stage Pair, Arc, and Confirmation Records
// ============================================================================

#pragma once

namespace screening {

// Candidate pair reference emitted from K1 to K2. Indices are block-local under blocked
// scheduling and global object indices under whole-catalogue scheduling; see the K1 entry
// points in src/screening/stages/k1_prune.cu.
struct ObjectPair {
    int object_a_index;
    int object_b_index;
};

// Candidate interval emitted by K2 for per-cycle confirmation in K3.
struct CandidateArc {
    int object_a_index;
    int object_b_index;
    float start_time_minutes;
    float end_time_minutes;
};

// Full-horizon interval used when the two-wave geometry cannot form bounded candidate windows.
struct PersistentArc {
    int object_a_index;
    int object_b_index;
    float start_time_minutes;
    float end_time_minutes;
};

// Confirmed close approach with its refined time and minimum squared distance.
struct ConfirmedApproach {
    int object_a_index;
    int object_b_index;
    float tca_minutes;
    float minimum_distance_squared_km2;
};

}  // namespace screening
