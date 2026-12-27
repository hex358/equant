// ============================================================================
// Packed Catalogue Format
// ============================================================================

#pragma once

#include <cstddef>
#include <cstdint>

namespace screening {

// The packer and zero-copy reader share these values so a catalogue has one
// binary contract regardless of which executable produced or consumed it.
inline constexpr char CATALOGUE_MAGIC[8] = {'H', 'A', 'C', 'B', '0', '0', '0', '1'};
inline constexpr uint32_t CATALOGUE_VERSION_V1 = 1;
inline constexpr uint32_t CATALOGUE_VERSION_V2 = 2;
inline constexpr std::size_t CATALOGUE_V1_HEADER_BYTES = 16;
inline constexpr std::size_t CATALOGUE_V2_HEADER_BYTES = 32;

}  // namespace screening
