// ============================================================================
// Pair Distance Curve
// ============================================================================

// Propagates two named objects from a real catalogue with the shipped SGP4 adapter and writes
// their raw separation at a fixed step -- no smoothing, no interpolation, one SGP4 call per
// object per sample. Used to source a real close-approach curve for a paper figure from the
// same propagator every other number in the paper comes from.
//
//   pair_curve <catalogue.bin> <norad_a> <norad_b> <start_min> <end_min> <step_s> <out.csv>

#include "../../screening/ingest/catalogue.h"
#include "../../screening/ingest/sgp4_adapter.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace screening;

namespace {

char* read_file_bytes(const char* path, long* output_size) {
    FILE* file = std::fopen(path, "rb");
    if (!file) return nullptr;
    std::fseek(file, 0, SEEK_END);
    const long file_size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    char* contents = (char*)std::malloc((size_t)file_size + 64);
    if (!contents) { std::fclose(file); return nullptr; }
    const size_t bytes_read = std::fread(contents, 1, (size_t)file_size, file);
    std::fclose(file);
    contents[bytes_read] = '\0';
    if (output_size) *output_size = file_size;
    return contents;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 8) {
        std::printf("usage: pair_curve <catalogue.bin> <norad_a> <norad_b> "
                    "<start_min> <end_min> <step_s> <out.csv>\n");
        return 1;
    }
    const char* catalogue_path = argv[1];
    const int norad_a = std::atoi(argv[2]);
    const int norad_b = std::atoi(argv[3]);
    const double start_min = std::atof(argv[4]);
    const double end_min = std::atof(argv[5]);
    const double step_s = std::atof(argv[6]);
    const char* out_path = argv[7];

    char* catalogue_data = read_file_bytes(catalogue_path, nullptr);
    if (!catalogue_data) { std::printf("cannot read %s\n", catalogue_path); return 1; }

    BinaryCatalogueView binary_catalogue;
    if (!detect_binary_catalogue(catalogue_data, 0, binary_catalogue)) {
        std::printf("expected a binary catalogue\n");
        return 1;
    }

    // Common epoch exactly as k0_pipeline.cpp and route_census derive it: the header value for
    // a version-2 catalogue, else the latest epoch present. This is the t=0 every horizon in
    // the paper is measured from.
    double common_epoch_julian_date = binary_catalogue.common_epoch_julian_date_from_header;
    if (common_epoch_julian_date == 0.0) {
        for (int i = 0; i < binary_catalogue.object_count; ++i) {
            if (binary_catalogue.records[i].is_valid != 0) {
                common_epoch_julian_date = std::max(common_epoch_julian_date,
                    binary_catalogue.records[i].epoch_julian_date
                    + binary_catalogue.records[i].epoch_julian_fraction);
            }
        }
    }

    int index_a = -1, index_b = -1;
    for (int i = 0; i < binary_catalogue.object_count; ++i) {
        if (binary_catalogue.records[i].norad_catalogue_id == norad_a) index_a = i;
        if (binary_catalogue.records[i].norad_catalogue_id == norad_b) index_b = i;
    }
    if (index_a < 0 || index_b < 0) {
        std::printf("norad id not found: a=%d (%d) b=%d (%d)\n",
                    norad_a, index_a, norad_b, index_b);
        return 1;
    }

    elsetrec satrec_a, satrec_b;
    RawInit init_a, init_b;
    const TleInput input_a = binary_record_to_tle_input(binary_catalogue.records[index_a]);
    const TleInput input_b = binary_record_to_tle_input(binary_catalogue.records[index_b]);
    if (initialize_satrec_from_tle(input_a, satrec_a, init_a) != 0
        || initialize_satrec_from_tle(input_b, satrec_b, init_b) != 0) {
        std::printf("sgp4 initialisation failed for one of the two objects\n");
        return 1;
    }

    const double offset_a_minutes =
        (common_epoch_julian_date - (input_a.epoch_julian_date + input_a.epoch_julian_fraction)) * 1440.0;
    const double offset_b_minutes =
        (common_epoch_julian_date - (input_b.epoch_julian_date + input_b.epoch_julian_fraction)) * 1440.0;

    FILE* out = std::fopen(out_path, "wb");
    if (!out) { std::printf("cannot write %s\n", out_path); return 1; }
    std::fprintf(out, "t_min,distance_km\n");

    const double step_min = step_s / 60.0;
    int written = 0, failed = 0;
    for (double t = start_min; t <= end_min + 1e-9; t += step_min) {
        double pos_a[3], vel_a[3], pos_b[3], vel_b[3];
        const bool ok_a = SGP4Funcs::sgp4(satrec_a, offset_a_minutes + t, pos_a, vel_a) && satrec_a.error == 0;
        const bool ok_b = SGP4Funcs::sgp4(satrec_b, offset_b_minutes + t, pos_b, vel_b) && satrec_b.error == 0;
        if (!ok_a || !ok_b) { ++failed; continue; }
        const double dx = pos_a[0] - pos_b[0], dy = pos_a[1] - pos_b[1], dz = pos_a[2] - pos_b[2];
        const double distance_km = std::sqrt(dx * dx + dy * dy + dz * dz);
        std::fprintf(out, "%.6f,%.6f\n", t, distance_km);
        ++written;
    }
    std::fclose(out);
    std::printf("wrote %d samples (%d failed) to %s\n", written, failed, out_path);
    std::printf("norad_a=%d idx=%d  norad_b=%d idx=%d  common_epoch_jd=%.8f\n",
                norad_a, index_a, norad_b, index_b, common_epoch_julian_date);
    return 0;
}
