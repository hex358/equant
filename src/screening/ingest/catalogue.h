// ============================================================================
// Catalogue I/O Interface
// ============================================================================

#pragma once

#include <cstdint>
#include <vector>

#include "../types/catalogue_format.h"

// ============================================================================
// Orbital Element Input Structures
// ============================================================================

// Unpacked Two-Line Element (TLE) representation storing orbital parameters
// and epoch time tags for satellite propagation.
struct TleInput {
    double epoch_julian_date, epoch_julian_fraction;
    int norad_catalogue_id;
    double mean_motion_revolutions_per_day, eccentricity;
    double inclination_degrees, raan_degrees;
    double argument_of_perigee_degrees, mean_anomaly_degrees;
    double bstar_drag_term;
    double mean_motion_first_derivative_revolutions_per_day2;
    double mean_motion_second_derivative_revolutions_per_day3;
    bool is_valid;
};

// ============================================================================
// Packed Binary Catalogue Structures
// ============================================================================

// Header formats. Version 2 adds the common epoch and pads to 32 bytes so the records that
// follow start 8-byte aligned; version 1 lacks both and the caller must scan for the epoch.
//   Version 2 (32 bytes): "HACB0001" (8) + n (int32) + version (uint32 = 2)
//                         + t0_max_jd (double) + padding (8)
//   Version 1 (16 bytes): "HACB0001" (8) + n (int32) + version (uint32 = 1)
//
// Record layout (104 bytes per record, packed with no padding):
//   double epoch_jd, epoch_fr; int32 norad, padding;
//   double no_rev_day, ecco, inclo_deg, nodeo_deg, argpo_deg, mo_deg;
//   double bstar, ndot, nddot; int32 ok, padding.
#pragma pack(push, 1)
struct PackedTleRecord {
    double epoch_julian_date, epoch_julian_fraction;
    int32_t norad_catalogue_id;
    int32_t reserved_alignment_0;
    double mean_motion_revolutions_per_day, eccentricity;
    double inclination_degrees, raan_degrees;
    double argument_of_perigee_degrees, mean_anomaly_degrees;
    double bstar_drag_term;
    double mean_motion_first_derivative_revolutions_per_day2;
    double mean_motion_second_derivative_revolutions_per_day3;
    int32_t is_valid;
    uint32_t reserved_alignment_1;
};
#pragma pack(pop)
static_assert(sizeof(PackedTleRecord) == 104, "PackedTleRecord must be exactly 104 bytes");

// Zero-copy binary detection returns a direct pointer into the input buffer.
// Version 2 supplies t0_max_jd in the header; version 1 leaves it zero for the caller to scan.
struct BinaryCatalogueView {
    const PackedTleRecord* records = nullptr;
    int object_count = 0;
    double common_epoch_julian_date_from_header = 0.0;
};

// ============================================================================
// Catalogue Parsing and Ingestion Interfaces
// ============================================================================

// Parses serialized JSON catalogue text into a vector of TleInput records
// using multi-threaded SIMD JSON decoding.
void parse_json_catalogue(const char* serialized_catalogue, int object_limit,
                          std::vector<TleInput>& output_inputs);

// Inspects the serialized catalogue buffer for binary magic headers and initializes
// a zero-copy BinaryCatalogueView pointing directly to records.
bool detect_binary_catalogue(const char* serialized_catalogue, int object_limit,
                             BinaryCatalogueView& output_view);

// Converts a packed binary TLE record into an unpacked TleInput structure.
TleInput binary_record_to_tle_input(const PackedTleRecord& record);
