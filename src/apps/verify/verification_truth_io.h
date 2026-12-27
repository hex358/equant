// ============================================================================
// Verification Truth I/O
// ============================================================================

#pragma once

#include "../../screening/ingest/catalogue.h"
#include "../../screening/schedule/schedule.h"
#include "../../screening/types/truth_format.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace verify {

// Convert a block-local queue slot back to the global near-earth object slot.
inline int map_batch_local_to_global_index(const screening::BlockedBatchView& batch,
                                           int local_object_index) {
    const int permutation_slot = (local_object_index < batch.block_a_count)
        ? (batch.block_a_offset + local_object_index)
        : (batch.block_b_offset + (local_object_index - batch.block_a_count));
    return permutation_slot < batch.object_count
        ? batch.host_radius_order_to_object[permutation_slot]
        : batch.host_radius_order_to_object[batch.object_count - 1];
}

// Read a catalogue buffer with the padding required by the SIMD catalogue parser.
inline char* read_file_bytes(const char* path) {
    FILE* file = std::fopen(path, "rb");
    if (!file) return nullptr;
    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return nullptr;
    }
    const long file_size = std::ftell(file);
    if (file_size < 0 || std::fseek(file, 0, SEEK_SET) != 0) {
        std::fclose(file);
        return nullptr;
    }
    char* contents = static_cast<char*>(std::malloc(static_cast<size_t>(file_size) + 64));
    if (!contents) {
        std::fclose(file);
        return nullptr;
    }
    const size_t bytes_read = std::fread(contents, 1, static_cast<size_t>(file_size), file);
    std::fclose(file);
    std::memset(contents + bytes_read, 0, 64);
    return contents;
}

inline int64_t make_sorted_pair_key(int object_a_index, int object_b_index) {
    if (object_a_index > object_b_index) {
        const int swap_index = object_a_index;
        object_a_index = object_b_index;
        object_b_index = swap_index;
    }
    return (static_cast<int64_t>(object_a_index) << 32) | static_cast<uint32_t>(object_b_index);
}

inline uint64_t packed_catalogue_signature(const BinaryCatalogueView& catalogue) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(catalogue.records);
    const size_t byte_count = static_cast<size_t>(catalogue.object_count)
        * sizeof(PackedTleRecord);
    uint64_t signature = 1469598103934665603ull;
    for (size_t byte_index = 0; byte_index < byte_count; ++byte_index) {
        signature ^= bytes[byte_index];
        signature *= 1099511628211ull;
    }
    return signature;
}

inline bool read_truth_file(const char* path,
                            screening::TruthFileHeader& output_header,
                            std::vector<screening::TruthPairRecord>& output_pairs) {
    FILE* file = std::fopen(path, "rb");
    if (!file) return false;
    if (std::fread(&output_header, sizeof(output_header), 1, file) != 1
        || !screening::truth_header_is_valid(output_header)) {
        std::fclose(file);
        return false;
    }
    if (output_header.pair_count > static_cast<uint64_t>(SIZE_MAX)
                                  / sizeof(screening::TruthPairRecord)) {
        std::fclose(file);
        return false;
    }
    output_pairs.resize(static_cast<size_t>(output_header.pair_count));
    const size_t read_count = output_pairs.size();
    const bool complete = read_count == 0
        || std::fread(output_pairs.data(), sizeof(screening::TruthPairRecord), read_count, file)
               == read_count;
    std::fclose(file);
    return complete;
}

}  // namespace verify
