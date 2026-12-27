// ============================================================================
// Routing Census
// ============================================================================

// Attributes every routed object to the condition that routed it. The classifier tests four
// conditions in order and returns ROUTE without naming one: the first two are readable off
// RawInit, and the last two separate by classifying twice, with and without the residual
// threshold. Still routing without it means harmonic order. The relaxed pass also fills the
// descriptor, so it yields the residual radius itself.
//
//   route_census <catalogue> <horizon_min> [radius_km] [route_km] [ecc_threshold] [spectrum.csv]
//
// The optional last argument writes one row per screened object holding its harmonic spectrum:
// A_1, then A_k/A_1 up to N_TAIL. The amplitudes come from the same projection the descriptor
// builder runs, called on the effective elements the descriptor already carries, so the file
// reports what the pipeline computed rather than a second implementation of it.

#include "../../screening/types/descriptor.h"
#include "../../screening/math/descriptor_math.cuh"
#include "../../screening/ingest/catalogue.h"
#include "../../screening/ingest/sgp4_adapter.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace screening;

namespace {

enum RouteCause { SCREENED = 0, CAUSE_INIT, CAUSE_ECCENTRICITY, CAUSE_HARMONIC, CAUSE_RESIDUAL };
const char* const CAUSE_NAME[] = { "screened", "sgp4 init", "eccentricity", "harmonic order",
                                   "residual bound" };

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

// Percentile of an already-sorted vector, by nearest rank.
double percentile(const std::vector<double>& sorted_values, double fraction) {
    if (sorted_values.empty()) return 0.0;
    size_t index = (size_t)(fraction * (double)(sorted_values.size() - 1) + 0.5);
    return sorted_values[std::min(index, sorted_values.size() - 1)];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: route_census <catalogue> <horizon_min> "
                    "[radius_km] [route_km] [ecc_threshold]\n");
        return 1;
    }
    const char* catalogue_path = argv[1];
    K0Config config;
    config.horizon_minutes = std::atof(argv[2]);
    config.screening_radius_km = (argc > 3) ? std::atof(argv[3]) : 5.0;
    config.residual_route_threshold_km = (argc > 4) ? std::atof(argv[4]) : 90.0;
    config.eccentricity_route_threshold = (argc > 5) ? std::atof(argv[5]) : 0.5;

    char* catalogue_data = read_file_bytes(catalogue_path, nullptr);
    if (!catalogue_data) { std::printf("cannot read %s\n", catalogue_path); return 1; }

    BinaryCatalogueView binary_catalogue;
    std::vector<TleInput> json_inputs;
    const bool uses_binary_catalogue =
        detect_binary_catalogue(catalogue_data, 0, binary_catalogue);
    if (!uses_binary_catalogue) parse_json_catalogue(catalogue_data, 0, json_inputs);
    const int object_count = uses_binary_catalogue ? binary_catalogue.object_count
                                                   : (int)json_inputs.size();
    if (object_count <= 0) { std::printf("empty catalogue\n"); return 1; }

    // Derived as k0_run_ex derives it: the header value, else the latest epoch present.
    double common_epoch_julian_date =
        uses_binary_catalogue ? binary_catalogue.common_epoch_julian_date_from_header : 0.0;
    if (common_epoch_julian_date == 0.0) {
        for (int object_index = 0; object_index < object_count; ++object_index) {
            const TleInput input = uses_binary_catalogue
                ? binary_record_to_tle_input(binary_catalogue.records[object_index])
                : json_inputs[object_index];
            if (input.is_valid) {
                common_epoch_julian_date = std::max(common_epoch_julian_date,
                    input.epoch_julian_date + input.epoch_julian_fraction);
            }
        }
    }

    K0Config relaxed_config = config;
    relaxed_config.residual_route_threshold_km = 1e30;

    const char* spectrum_path = (argc > 6) ? argv[6] : nullptr;

    std::vector<unsigned char> causes((size_t)object_count, SCREENED);
    std::vector<unsigned char> harmonic_counts((size_t)object_count, 0);
    std::vector<unsigned char> is_deep_space((size_t)object_count, 0);
    std::vector<double> residual_radii((size_t)object_count, -1.0);
    std::vector<int> norad_ids((size_t)object_count, 0);
    // Row-major spectrum, N_TAIL + 1 amplitudes per object, filled only when a dump is asked for.
    std::vector<double> spectra;
    if (spectrum_path) spectra.assign((size_t)object_count * (N_TAIL + 1), 0.0);

    #pragma omp parallel for schedule(dynamic, 256)
    for (int object_index = 0; object_index < object_count; ++object_index) {
        const TleInput input = uses_binary_catalogue
            ? binary_record_to_tle_input(binary_catalogue.records[object_index])
            : json_inputs[object_index];

        elsetrec propagation_context;
        RawInit initialization;
        initialize_satrec_from_tle(input, propagation_context, initialization);
        propagate_to_common_epoch(propagation_context, common_epoch_julian_date,
                                  config.horizon_minutes, initialization);

        norad_ids[object_index] = input.norad_catalogue_id;
        is_deep_space[object_index] = (initialization.sgp4_method == 'd') ? 1 : 0;

        if (initialization.initialization_status != 0) {
            causes[object_index] = CAUSE_INIT;
            continue;
        }
        if (initialization.eccentricity > config.eccentricity_route_threshold) {
            causes[object_index] = CAUSE_ECCENTRICITY;
            continue;
        }

        // With the residual threshold removed, a ROUTE can only be harmonic order.
        HarmonicDescriptor relaxed_descriptor;
        const DescriptorClass relaxed_class =
            build_and_classify_k0_descriptor(initialization, relaxed_config, relaxed_descriptor);
        if (relaxed_class == DescriptorClass::ROUTE) {
            causes[object_index] = CAUSE_HARMONIC;
            continue;
        }

        residual_radii[object_index] = (double)relaxed_descriptor.k1_k2_residual_radius_km;
        harmonic_counts[object_index] = relaxed_descriptor.retained_harmonic_count;
        causes[object_index] = (residual_radii[object_index] > config.residual_route_threshold_km)
            ? CAUSE_RESIDUAL : SCREENED;

        if (spectrum_path) {
            // The descriptor keeps only k <= K_MAX, and for near-circular orbits it takes a
            // closed form instead of projecting at all. Running the projection here over the
            // full tail gives every object the same spectrum on the same effective elements.
            double x_real[N_TAIL + 1], x_imaginary[N_TAIL + 1];
            double y_real[N_TAIL + 1], y_imaginary[N_TAIL + 1];
            compute_fourier_bessel_coefficients(
                (double)relaxed_descriptor.effective_semi_major_axis_km,
                (double)relaxed_descriptor.effective_eccentricity,
                N_TAIL, x_real, x_imaginary, y_real, y_imaginary);
            for (int harmonic_index = 0; harmonic_index <= N_TAIL; ++harmonic_index) {
                spectra[(size_t)object_index * (N_TAIL + 1) + harmonic_index] =
                    harmonic_amplitude(x_real[harmonic_index], x_imaginary[harmonic_index],
                                       y_real[harmonic_index], y_imaginary[harmonic_index]);
            }
        }
    }

    std::free(catalogue_data);

    int cause_totals[5] = {0, 0, 0, 0, 0};
    int deep_space_totals[5] = {0, 0, 0, 0, 0};
    int retained_totals[K_MAX + 1] = {0};
    std::vector<double> routed_residuals, screened_residuals;
    for (int object_index = 0; object_index < object_count; ++object_index) {
        const int cause = causes[object_index];
        cause_totals[cause]++;
        deep_space_totals[cause] += is_deep_space[object_index];
        if (cause == CAUSE_RESIDUAL) routed_residuals.push_back(residual_radii[object_index]);
        if (cause == SCREENED) {
            screened_residuals.push_back(residual_radii[object_index]);
            const int retained = harmonic_counts[object_index];
            if (retained >= 1 && retained <= K_MAX) retained_totals[retained]++;
        }
    }
    std::sort(routed_residuals.begin(), routed_residuals.end());
    std::sort(screened_residuals.begin(), screened_residuals.end());
    const int routed_total = object_count - cause_totals[SCREENED];

    std::printf("\nRouting census\n");
    std::printf(" Catalogue    : %s\n", catalogue_path);
    std::printf(" Horizon      : %.0f min\n", config.horizon_minutes);
    std::printf(" Route margin : %.1f km residual, %.2f eccentricity\n",
                config.residual_route_threshold_km, config.eccentricity_route_threshold);
    std::printf(" Objects      : %d (%d screened, %d routed)\n",
                object_count, cause_totals[SCREENED], routed_total);

    std::printf("\nRoutes by cause\n");
    std::printf(" %-16s %8s %9s %10s\n", "cause", "objects", "of routed", "deep space");
    for (int cause = CAUSE_INIT; cause <= CAUSE_RESIDUAL; ++cause) {
        std::printf(" %-16s %8d %8.1f%% %10d\n", CAUSE_NAME[cause], cause_totals[cause],
                    routed_total ? 100.0 * cause_totals[cause] / routed_total : 0.0,
                    deep_space_totals[cause]);
    }

    if (!routed_residuals.empty()) {
        std::printf("\nResidual radius of residual-routed objects (km)\n");
        std::printf(" min %.1f  p50 %.1f  p90 %.1f  max %.1f\n",
                    routed_residuals.front(), percentile(routed_residuals, 0.50),
                    percentile(routed_residuals, 0.90), routed_residuals.back());
    }
    if (!screened_residuals.empty()) {
        std::printf("\nResidual radius of screened objects (km)\n");
        std::printf(" p50 %.3f  p90 %.3f  p99 %.3f  max %.3f\n",
                    percentile(screened_residuals, 0.50), percentile(screened_residuals, 0.90),
                    percentile(screened_residuals, 0.99), screened_residuals.back());
        std::printf("\nRetained harmonics among screened objects\n");
        for (int retained = 1; retained <= K_MAX; ++retained) {
            std::printf(" K=%d %8d (%.1f%%)\n", retained, retained_totals[retained],
                        100.0 * retained_totals[retained] / cause_totals[SCREENED]);
        }
    }
    if (spectrum_path) {
        FILE* out = std::fopen(spectrum_path, "wb");
        if (!out) {
            std::printf("cannot write %s\n", spectrum_path);
            return 1;
        }
        std::fprintf(out, "norad_id,residual_radius_km,retained_k,a1_km");
        for (int harmonic_index = 2; harmonic_index <= N_TAIL; ++harmonic_index)
            std::fprintf(out, ",a%d_over_a1", harmonic_index);
        std::fprintf(out, "\n");
        int written = 0;
        for (int object_index = 0; object_index < object_count; ++object_index) {
            if (causes[object_index] != SCREENED) continue;
            const double* amplitudes = &spectra[(size_t)object_index * (N_TAIL + 1)];
            const double fundamental_km = amplitudes[1];
            if (!(fundamental_km > 0.0)) continue;
            std::fprintf(out, "%d,%.6g,%d,%.6g", norad_ids[object_index],
                        residual_radii[object_index], (int)harmonic_counts[object_index],
                        fundamental_km);
            for (int harmonic_index = 2; harmonic_index <= N_TAIL; ++harmonic_index)
                std::fprintf(out, ",%.6g", amplitudes[harmonic_index] / fundamental_km);
            std::fprintf(out, "\n");
            ++written;
        }
        std::fclose(out);
        std::printf("\nWrote %d screened spectra to %s\n", written, spectrum_path);
    }
    std::printf("\n");
    return 0;
}
