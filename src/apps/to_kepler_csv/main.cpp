// ============================================================================
// OMM to Keplerian CSV Converter
// ============================================================================

// Writes the catalogue in the Keplerian CSV layout the open-source baseline
// reads, so both systems screen the same objects at the same epoch. Elements
// come from the same SGP4 initialization and common-epoch propagation that K0
// uses. Reusing that path holds catalogue parsing, SGP4 initialization, and the
// common-epoch state fixed when the screening implementations are compared.
//
// Output columns are the baseline's own header:
//   ,sma,ecc,inc,raan,arg_p,f,M,n,norad_ID
// with sma in km, all angles in radians, and n in radians per second. The
// leading unnamed column is the row index the baseline expects.
//
// Usage: omm_to_kepler_csv <catalogue.bin|.json> <out.csv> [horizon_minutes]
#include "../../screening/ingest/catalogue.h"
#include "../../screening/ingest/sgp4_adapter.h"
#include "../../screening/types/descriptor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Reads a whole file into a zero-padded heap buffer, matching the padding the
// binary detector and the JSON parser both expect.
char* read_file_bytes(const char* path, size_t* output_size) {
    FILE* file = std::fopen(path, "rb");
    if (!file) return nullptr;
    std::fseek(file, 0, SEEK_END);
    const long file_size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    char* contents = (char*)std::malloc((size_t)file_size + 64);
    if (!contents) { std::fclose(file); return nullptr; }
    const size_t bytes_read = std::fread(contents, 1, (size_t)file_size, file);
    std::memset(contents + bytes_read, 0, 64);
    std::fclose(file);
    if (output_size) *output_size = bytes_read;
    return contents;
}

// Wraps an angle into [0, 2*pi). Every angle in the baseline's own sample catalogue
// lies in that interval, and RawInit carries unwrapped angles that are negative for
// most objects, so wrapping here keeps the input inside the range the baseline was
// written against.
double wrap_to_two_pi(double angle_radians) {
    const double two_pi = 2.0 * screening::PI;
    angle_radians = std::fmod(angle_radians, two_pi);
    if (angle_radians < 0.0) angle_radians += two_pi;
    return angle_radians;
}

// Solves Kepler's equation for the true anomaly at mean anomaly M. The baseline
// stores both M and the true anomaly f, so f is derived here rather than left
// for the baseline to recompute under a different convention.
double true_anomaly_from_mean(double mean_anomaly_radians, double eccentricity) {
    double eccentric_anomaly = mean_anomaly_radians;
    for (int iteration = 0; iteration < 12; ++iteration) {
        const double denominator = 1.0 - eccentricity * std::cos(eccentric_anomaly);
        if (std::fabs(denominator) < 1e-12) break;
        eccentric_anomaly -= (eccentric_anomaly - eccentricity * std::sin(eccentric_anomaly)
                              - mean_anomaly_radians) / denominator;
    }
    return 2.0 * std::atan2(std::sqrt(1.0 + eccentricity) * std::sin(0.5 * eccentric_anomaly),
                            std::sqrt(1.0 - eccentricity) * std::cos(0.5 * eccentric_anomaly));
}

}  // namespace

int main(int argument_count, char** arguments) {
    if (argument_count < 3) {
        std::fprintf(stderr, "usage: omm_to_kepler_csv <catalogue> <out.csv> [horizon_minutes]\n");
        return 1;
    }
    const char* catalogue_path = arguments[1];
    const char* output_path = arguments[2];
    const double horizon_minutes = (argument_count > 3) ? std::atof(arguments[3]) : 1440.0;

    char* catalogue_data = read_file_bytes(catalogue_path, nullptr);
    if (!catalogue_data) {
        std::fprintf(stderr, "cannot read %s\n", catalogue_path);
        return 1;
    }

    // Same format detection and the same common epoch rule as k0_run_ex: the
    // latest valid TLE epoch in the catalogue becomes t0 for every object.
    BinaryCatalogueView binary_catalogue;
    std::vector<TleInput> json_inputs;
    const bool uses_binary_catalogue = detect_binary_catalogue(catalogue_data, 0, binary_catalogue);
    int object_count = 0;
    if (uses_binary_catalogue) {
        object_count = binary_catalogue.object_count;
    } else {
        parse_json_catalogue(catalogue_data, 0, json_inputs);
        object_count = (int)json_inputs.size();
    }
    if (object_count <= 0) {
        std::fprintf(stderr, "no objects in %s\n", catalogue_path);
        return 1;
    }

    // The latest valid TLE epoch becomes t0 for every object, matching what k0_run_ex derives.
    // Both systems therefore start from the same instant, which is a precondition for comparing
    // what they find rather than comparing two different scenarios.
    double common_epoch_julian_date = 0.0;
    for (int object_index = 0; object_index < object_count; ++object_index) {
        const TleInput input = uses_binary_catalogue
            ? binary_record_to_tle_input(binary_catalogue.records[object_index])
            : json_inputs[object_index];
        if (!input.is_valid) continue;
        const double epoch = input.epoch_julian_date + input.epoch_julian_fraction;
        if (epoch > common_epoch_julian_date) common_epoch_julian_date = epoch;
    }

    FILE* output_file = std::fopen(output_path, "wb");
    if (!output_file) {
        std::fprintf(stderr, "cannot write %s\n", output_path);
        return 1;
    }
    std::fprintf(output_file, ",sma,ecc,inc,raan,arg_p,f,M,n,norad_ID\n");

    // written_count doubles as the row index in the leading column, so it advances only on a row
    // actually written. That keeps the indices contiguous, which is what the baseline's output
    // refers back to and what experiments/compare_recall.py joins on to recover NORAD IDs.
    int written_count = 0;
    int dropped_count = 0;
    for (int object_index = 0; object_index < object_count; ++object_index) {
        const TleInput input = uses_binary_catalogue
            ? binary_record_to_tle_input(binary_catalogue.records[object_index])
            : json_inputs[object_index];

        elsetrec satrec;
        screening::RawInit initialization;
        if (initialize_satrec_from_tle(input, satrec, initialization) != 0) {
            ++dropped_count;
            std::fprintf(stderr, "drop %d: SGP4 initialization status %d\n",
                         input.norad_catalogue_id, initialization.initialization_status);
            continue;
        }
        propagate_to_common_epoch(satrec, common_epoch_julian_date, horizon_minutes, initialization);

        const double inclination_radians = std::atan2(initialization.sin_inclination,
                                                      initialization.cos_inclination);
        const double mean_anomaly_radians = initialization.mean_anomaly_at_common_epoch_radians;
        const double eccentricity = initialization.eccentricity;
        // The baseline consumes mean motion in radians per second; RawInit carries
        // the un-Kozai rate per minute.
        const double mean_motion_rad_per_second = initialization.mean_anomaly_rate_rad_per_min / 60.0;

        std::fprintf(output_file, "%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d\n",
                     written_count,
                     (double)initialization.semi_major_axis_km,
                     eccentricity,
                     inclination_radians,
                     wrap_to_two_pi(initialization.raan_at_common_epoch_radians),
                     wrap_to_two_pi(initialization.argument_of_perigee_at_common_epoch_radians),
                     wrap_to_two_pi(true_anomaly_from_mean(mean_anomaly_radians, eccentricity)),
                     wrap_to_two_pi(mean_anomaly_radians),
                     mean_motion_rad_per_second,
                     initialization.norad_catalogue_id);
        ++written_count;
    }
    std::fclose(output_file);
    std::free(catalogue_data);

    // A comparison is valid only when both implementations receive the same object set.
    std::printf("converted %d/%d objects, dropped=%d epoch_jd=%.9f horizon_min=%.3f output=%s\n",
                written_count, object_count, dropped_count, common_epoch_julian_date,
                horizon_minutes, output_path);
    return 0;
}
