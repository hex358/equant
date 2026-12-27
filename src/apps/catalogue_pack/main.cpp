// ============================================================================
// OMM Catalogue Packer
// ============================================================================

// Decodes OMM JSON with the pipeline's SIMD JSON parser and writes the packed
// catalogue consumed by K0, the truth generator, and the baseline converter.
#include "../../screening/ingest/catalogue.h"
#include "../../screening/types/catalogue_format.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

// Reads JSON with the padding required by the shared SIMD JSON parser.
char* read_file(const char* path) {
    FILE* input = std::fopen(path, "rb");
    if (!input) return nullptr;
    if (std::fseek(input, 0, SEEK_END) != 0) {
        std::fclose(input);
        return nullptr;
    }
    const long file_size = std::ftell(input);
    if (file_size < 0 || std::fseek(input, 0, SEEK_SET) != 0) {
        std::fclose(input);
        return nullptr;
    }
    char* bytes = static_cast<char*>(std::malloc(static_cast<size_t>(file_size) + 64));
    if (!bytes) {
        std::fclose(input);
        return nullptr;
    }
    const size_t bytes_read = std::fread(bytes, 1, static_cast<size_t>(file_size), input);
    std::fclose(input);
    std::memset(bytes + bytes_read, 0, 64);
    return bytes;
}

}  // namespace

int main(int argument_count, char** arguments) {
    if (argument_count != 2) {
        std::fprintf(stderr, "usage: omm_to_bin.exe <catalogue.json>\n");
        return 1;
    }
    char* json_bytes = read_file(arguments[1]);
    if (!json_bytes) {
        std::fprintf(stderr, "cannot read %s\n", arguments[1]);
        return 1;
    }
    std::vector<TleInput> inputs;
    parse_json_catalogue(json_bytes, 0, inputs);
    std::free(json_bytes);
    if (inputs.empty()) {
        std::fprintf(stderr, "catalogue contains no records\n");
        return 1;
    }

    double common_epoch_julian_date = 0.0;
    for (const TleInput& input : inputs) {
        if (input.is_valid) {
            common_epoch_julian_date = std::max(
                common_epoch_julian_date, input.epoch_julian_date + input.epoch_julian_fraction);
        }
    }
    const size_t extension_offset = std::strlen(arguments[1]);
    std::string output_path(arguments[1], extension_offset);
    const size_t extension = output_path.rfind(".json");
    if (extension != std::string::npos) output_path.resize(extension);
    output_path += ".bin";
    FILE* output = std::fopen(output_path.c_str(), "wb");
    if (!output) {
        std::fprintf(stderr, "cannot write %s\n", output_path.c_str());
        return 1;
    }

    char header[screening::CATALOGUE_V2_HEADER_BYTES]{};
    std::memcpy(header, screening::CATALOGUE_MAGIC, sizeof(screening::CATALOGUE_MAGIC));
    const uint32_t record_count = static_cast<uint32_t>(inputs.size());
    std::memcpy(header + 8, &record_count, sizeof(record_count));
    std::memcpy(header + 12, &screening::CATALOGUE_VERSION_V2, sizeof(screening::CATALOGUE_VERSION_V2));
    std::memcpy(header + 16, &common_epoch_julian_date, sizeof(common_epoch_julian_date));
    if (std::fwrite(header, sizeof(header), 1, output) != 1) {
        std::fclose(output);
        return 1;
    }
    for (const TleInput& input : inputs) {
        PackedTleRecord record{};
        record.epoch_julian_date = input.epoch_julian_date;
        record.epoch_julian_fraction = input.epoch_julian_fraction;
        record.norad_catalogue_id = input.norad_catalogue_id;
        record.mean_motion_revolutions_per_day = input.mean_motion_revolutions_per_day;
        record.eccentricity = input.eccentricity;
        record.inclination_degrees = input.inclination_degrees;
        record.raan_degrees = input.raan_degrees;
        record.argument_of_perigee_degrees = input.argument_of_perigee_degrees;
        record.mean_anomaly_degrees = input.mean_anomaly_degrees;
        record.bstar_drag_term = input.bstar_drag_term;
        record.mean_motion_first_derivative_revolutions_per_day2 =
            input.mean_motion_first_derivative_revolutions_per_day2;
        record.mean_motion_second_derivative_revolutions_per_day3 =
            input.mean_motion_second_derivative_revolutions_per_day3;
        record.is_valid = input.is_valid ? 1 : 0;
        if (std::fwrite(&record, sizeof(record), 1, output) != 1) {
            std::fclose(output);
            return 1;
        }
    }
    std::fclose(output);
    std::printf("wrote %s (%zu records)\n", output_path.c_str(), inputs.size());
    return 0;
}
