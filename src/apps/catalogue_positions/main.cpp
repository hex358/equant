// ============================================================================
// Catalogue Positions
// ============================================================================

// Propagates every valid object in a real catalogue to a single instant with the shipped SGP4
// adapter and writes its ECI position -- no smoothing, one SGP4 call per object. Used to source
// a real point cloud of the actual catalogue for a paper figure, rather than a synthetic one.
//
//   catalogue_positions <catalogue.bin> <t_min> <out.csv>

#include "../../screening/ingest/catalogue.h"
#include "../../screening/ingest/sgp4_adapter.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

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
    if (argc < 4) {
        std::printf("usage: catalogue_positions <catalogue.bin> <t_min> <out.csv>\n");
        return 1;
    }
    const char* catalogue_path = argv[1];
    const double t_min = std::atof(argv[2]);
    const char* out_path = argv[3];

    char* catalogue_data = read_file_bytes(catalogue_path, nullptr);
    if (!catalogue_data) { std::printf("cannot read %s\n", catalogue_path); return 1; }

    BinaryCatalogueView binary_catalogue;
    if (!detect_binary_catalogue(catalogue_data, 0, binary_catalogue)) {
        std::printf("expected a binary catalogue\n");
        return 1;
    }

    // Same common-epoch derivation as pair_curve and k0_pipeline.cpp.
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

    FILE* out = std::fopen(out_path, "wb");
    if (!out) { std::printf("cannot write %s\n", out_path); return 1; }
    std::fprintf(out, "norad_id,x_km,y_km,z_km\n");

    int written = 0, failed = 0, skipped = 0;
    for (int i = 0; i < binary_catalogue.object_count; ++i) {
        const PackedTleRecord& record = binary_catalogue.records[i];
        if (record.is_valid == 0) { ++skipped; continue; }

        elsetrec satrec;
        RawInit init;
        const TleInput input = binary_record_to_tle_input(record);
        if (initialize_satrec_from_tle(input, satrec, init) != 0) { ++failed; continue; }

        const double offset_minutes =
            (common_epoch_julian_date - (input.epoch_julian_date + input.epoch_julian_fraction)) * 1440.0;

        double pos[3], vel[3];
        const bool ok = SGP4Funcs::sgp4(satrec, offset_minutes + t_min, pos, vel) && satrec.error == 0;
        if (!ok) { ++failed; continue; }

        std::fprintf(out, "%d,%.6f,%.6f,%.6f\n", record.norad_catalogue_id, pos[0], pos[1], pos[2]);
        ++written;
    }
    std::fclose(out);
    std::printf("wrote %d positions (%d failed, %d invalid) to %s\n", written, failed, skipped, out_path);
    return 0;
}
