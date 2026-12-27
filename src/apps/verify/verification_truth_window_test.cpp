#include "verification_truth_window.h"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    const std::vector<int> radius_order_to_object = {2, 0, 5, 1, 4, 3};
    const std::vector<int64_t> truth_pair_keys = {
        verify::make_sorted_pair_key(0, 2),
        verify::make_sorted_pair_key(0, 4),
        verify::make_sorted_pair_key(1, 3),
        verify::make_sorted_pair_key(2, 5),
    };

    const auto windows = verify::make_truth_block_windows(
        radius_order_to_object, 2, truth_pair_keys);

    assert(windows.at(verify::make_truth_block_key(0, 0)) == std::vector<int>({0}));
    assert(windows.at(verify::make_truth_block_key(0, 2)) == std::vector<int>({1}));
    assert(windows.at(verify::make_truth_block_key(1, 2)) == std::vector<int>({2}));
    assert(windows.at(verify::make_truth_block_key(0, 1)) == std::vector<int>({3}));
    return 0;
}
