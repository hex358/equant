// ============================================================================
// Binary Truth Format
// ============================================================================

#pragma once

#include <cstdint>

namespace screening {

constexpr char TRUTH_MAGIC[8] = {'E', 'Q', 'T', 'R', 'U', 'T', 'H', '1'};
constexpr uint32_t TRUTH_FORMAT_VERSION = 1;
constexpr uint32_t TRUTH_PAIR_NORAD_IDS = 1;

#pragma pack(push, 1)
struct TruthFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t record_type;
    uint64_t catalogue_signature;
    uint64_t catalogue_object_count;
    uint64_t pair_count;
    double horizon_minutes;
    double sampling_step_seconds;
    float screening_radius_km;
    float reserved;
    double common_epoch_julian_date;
};

struct TruthPairRecord {
    uint32_t norad_a;
    uint32_t norad_b;
};
#pragma pack(pop)

static_assert(sizeof(TruthFileHeader) == 72, "TruthFileHeader layout changed");
static_assert(sizeof(TruthPairRecord) == 8, "TruthPairRecord layout changed");

inline bool truth_header_is_valid(const TruthFileHeader& header) {
    for (int index = 0; index < 8; ++index) {
        if (header.magic[index] != TRUTH_MAGIC[index]) return false;
    }
    return header.version == TRUTH_FORMAT_VERSION
        && header.record_type == TRUTH_PAIR_NORAD_IDS;
}

inline uint64_t make_norad_pair_key(uint32_t norad_a, uint32_t norad_b) {
    if (norad_a > norad_b) {
        const uint32_t swap = norad_a;
        norad_a = norad_b;
        norad_b = swap;
    }
    return (static_cast<uint64_t>(norad_a) << 32) | norad_b;
}

}  // namespace screening
