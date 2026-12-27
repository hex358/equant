// ============================================================================
// Binary Catalogue Ingestion
// ============================================================================

#include "catalogue.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

// Binary Catalogue Detection and Conversion
// ============================================================================

// Validates the magic header and version of a serialized binary catalogue,
// populating a zero-copy BinaryCatalogueView.
bool detect_binary_catalogue(const char* serialized_catalogue, int object_limit,
                             BinaryCatalogueView& output_view) {
    // A buffer without the magic string is treated as JSON by the caller. The compare reads
    // eight bytes unconditionally, so every caller must hand in the zero-padded whole-file
    // buffer the read helpers produce, not a short or unpadded one.
    if (std::memcmp(serialized_catalogue, screening::CATALOGUE_MAGIC,
                   sizeof(screening::CATALOGUE_MAGIC)) != 0) return false;

    int32_t object_count;
    std::memcpy(&object_count, serialized_catalogue + 8, 4);

    uint32_t format_version;
    std::memcpy(&format_version, serialized_catalogue + 12, 4);
    if (object_count <= 0) return false;
    if (object_limit > 0 && object_count > object_limit) object_count = object_limit;

    // Version 2 encodes the common epoch directly in the header (byte offset 16),
    // and pads the header to 32 bytes to ensure contiguous 8-byte alignment for the records.
    if (format_version == screening::CATALOGUE_VERSION_V2) {
        double latest_epoch_julian_date;
        std::memcpy(&latest_epoch_julian_date, serialized_catalogue + 16, 8);
        output_view.records = reinterpret_cast<const PackedTleRecord*>(
            serialized_catalogue + screening::CATALOGUE_V2_HEADER_BYTES);
        output_view.object_count = object_count;
        output_view.common_epoch_julian_date_from_header = latest_epoch_julian_date;
        return true;
    } 
    // Version 1 lacks the pre-calculated epoch (forcing caller-side scanning)
    // and begins the records array immediately at byte offset 16.
    else if (format_version == screening::CATALOGUE_VERSION_V1) {
        output_view.records = reinterpret_cast<const PackedTleRecord*>(
            serialized_catalogue + screening::CATALOGUE_V1_HEADER_BYTES);
        output_view.object_count = object_count;
        output_view.common_epoch_julian_date_from_header = 0.0;   // v1: caller must scan
        return true;
    }
    // Keep diagnostics on stderr so stdout contains only structured timing and count records.
    std::fprintf(stderr, "[K0] Binary catalogue version %u unsupported (expected 1 or 2)\n",
                 format_version);
    return false;
}

// Converts the packed zero-copy record only when Vallado initialization begins,
// keeping the binary catalogue free of a second materialized element array.
TleInput binary_record_to_tle_input(const PackedTleRecord& record) {
    TleInput input_record;
    input_record.epoch_julian_date = record.epoch_julian_date;
    input_record.epoch_julian_fraction = record.epoch_julian_fraction;
    input_record.norad_catalogue_id = record.norad_catalogue_id;
    input_record.mean_motion_revolutions_per_day = record.mean_motion_revolutions_per_day;
    input_record.eccentricity = record.eccentricity;
    input_record.inclination_degrees = record.inclination_degrees;
    input_record.raan_degrees = record.raan_degrees;
    input_record.argument_of_perigee_degrees = record.argument_of_perigee_degrees;
    input_record.mean_anomaly_degrees = record.mean_anomaly_degrees;
    input_record.bstar_drag_term = record.bstar_drag_term;
    input_record.mean_motion_first_derivative_revolutions_per_day2 =
        record.mean_motion_first_derivative_revolutions_per_day2;
    input_record.mean_motion_second_derivative_revolutions_per_day3 =
        record.mean_motion_second_derivative_revolutions_per_day3;
    input_record.is_valid = (record.is_valid != 0);
    return input_record;
}


