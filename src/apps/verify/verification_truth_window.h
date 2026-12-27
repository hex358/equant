// ============================================================================
// Verification Truth Windows
// ============================================================================

#pragma once

#include "verification_truth_io.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace verify {

inline uint64_t make_truth_block_key(int block_a_index, int block_b_index) {
    if (block_a_index > block_b_index) {
        const int swap_index = block_a_index;
        block_a_index = block_b_index;
        block_b_index = swap_index;
    }
    return (static_cast<uint64_t>(static_cast<uint32_t>(block_a_index)) << 32)
        | static_cast<uint32_t>(block_b_index);
}

inline std::unordered_map<uint64_t, std::vector<int>> make_truth_block_windows(
    const std::vector<int>& radius_order_to_object,
    int objects_per_block,
    const std::vector<int64_t>& truth_pair_keys) {
    std::vector<int> object_to_block(radius_order_to_object.size(), -1);
    for (int radius_order_index = 0;
         radius_order_index < static_cast<int>(radius_order_to_object.size());
         ++radius_order_index) {
        object_to_block[radius_order_to_object[radius_order_index]] =
            radius_order_index / objects_per_block;
    }

    std::unordered_map<uint64_t, std::vector<int>> windows;
    for (int truth_index = 0;
         truth_index < static_cast<int>(truth_pair_keys.size());
         ++truth_index) {
        const int object_a_index = static_cast<int>(truth_pair_keys[truth_index] >> 32);
        const int object_b_index =
            static_cast<int>(static_cast<uint32_t>(truth_pair_keys[truth_index]));
        windows[make_truth_block_key(
            object_to_block[object_a_index], object_to_block[object_b_index])]
            .push_back(truth_index);
    }
    return windows;
}

}  // namespace verify
