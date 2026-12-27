// ============================================================================
// SGP4 Catalogue Ingestion, Propagation, and K0 Descriptor Setup
// ============================================================================

// Ingests TLE orbital catalogues in binary or JSON formats, initializes SGP4
// propagation contexts, computes secular drift rates to a common reference epoch,
// and constructs GPU harmonic descriptor tables.
#include "../types/pipeline_state.h"
#include "../api/screening.h"
#include "catalogue.h"
#include "sgp4_adapter.h"
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

using namespace screening;

extern "C" {

// ============================================================================
// Catalogue Ingestion Entry Point
// ============================================================================
// The whole of K0: parses the catalogue, initializes SGP4 for every object, propagates each to
// the common epoch, and builds the device descriptor SoA. Returns an opaque K0Result handle,
// or nullptr if the catalogue could not be read.
SCREENING_EXPORT void* k0_run_ex(const char* serialized_catalogue, int object_limit,
                                      const K0Config* config_override) {
    if (!serialized_catalogue) return nullptr;
    K0Config config = config_override ? *config_override : K0Config{};

    // Detect catalogue format: binary (zero-copy) or JSON (parsed into vector).
    BinaryCatalogueView binary_catalogue;
    std::vector<TleInput> json_inputs;   // only populated for the JSON path
    const bool uses_binary_catalogue = detect_binary_catalogue(
        serialized_catalogue, object_limit, binary_catalogue);
    int object_count;

    if (uses_binary_catalogue) {
        object_count = binary_catalogue.object_count;
    } else {
        parse_json_catalogue(serialized_catalogue, object_limit, json_inputs);
        object_count = (int)json_inputs.size();
    }

    // Both arrays are scratch for this call. The propagation contexts exist only to produce the
    // RawInit records, and are released when it returns; the initializations are pinned because they cross
    // to the device once, at the end.
    PodArray<elsetrec> propagation_contexts((size_t)std::max(object_count, 1));
    PodArray<RawInit> initializations((size_t)std::max(object_count, 1), true);
    std::atomic<int> failed_object_count{0};

    // Determines common epoch t0: read from header (v2) or scan (v1/JSON).
    double common_epoch_julian_date = config.common_epoch_julian_date;
    if (common_epoch_julian_date == 0.0) {
        if (uses_binary_catalogue
            && binary_catalogue.common_epoch_julian_date_from_header != 0.0) {
            // Version 2 stores the common epoch directly in the header; no scan needed.
            common_epoch_julian_date = binary_catalogue.common_epoch_julian_date_from_header;
        } else if (uses_binary_catalogue) {
            // Version 1 does not store the common epoch; scan every record for the maximum.
            for (int object_index = 0; object_index < object_count; ++object_index) {
                if (binary_catalogue.records[object_index].is_valid != 0) {
                    common_epoch_julian_date = std::max(common_epoch_julian_date,
                        binary_catalogue.records[object_index].epoch_julian_date
                        + binary_catalogue.records[object_index].epoch_julian_fraction);
                }
            }
        } else {
            for (int object_index = 0; object_index < object_count; ++object_index) {
                if (json_inputs[object_index].is_valid) {
                    common_epoch_julian_date = std::max(common_epoch_julian_date,
                        json_inputs[object_index].epoch_julian_date
                        + json_inputs[object_index].epoch_julian_fraction);
                }
            }
        }
    }

    {
        // Parallel SGP4 initialization and secular propagation to common epoch.
        #pragma omp parallel
        {
            int local_failed_object_count = 0;
            #pragma omp for schedule(dynamic, 256) nowait
            for (int object_index = 0; object_index < object_count; ++object_index) {
                // Reads input data directly from the binary buffer or the parsed JSON input array.
                const TleInput input = uses_binary_catalogue
                    ? binary_record_to_tle_input(binary_catalogue.records[object_index])
                    : json_inputs[object_index];
                elsetrec& propagation_context = propagation_contexts[(size_t)object_index];
                local_failed_object_count += (initialize_satrec_from_tle(
                    input, propagation_context, initializations[object_index]) != 0);
                propagate_to_common_epoch(propagation_context, common_epoch_julian_date,
                                          config.horizon_minutes,
                                          initializations[object_index]);
            }
            if (local_failed_object_count > 0) {
                failed_object_count.fetch_add(local_failed_object_count, std::memory_order_relaxed);
            }
        }
    }

    K0Result* result = new K0Result();
    result->total_catalogue_object_count = object_count;
    result->failed_initialization_count = failed_object_count.load(std::memory_order_relaxed);

    // Builds the device descriptor SoA and the host-side summary (object counts, bucket
    // assignment) the pipeline stages read directly. The final false skips the host-side
    // descriptor mirror: the screening path never reads it, and copying it back would put a
    // full device-to-host transfer of every descriptor plane inside the timed K0 stage. A caller
    // that needs those arrays asks for them afterwards through k0_materialize_host_desc.
    screening::build_device_soa(object_count, initializations.data(), config, result->device_descriptors,
                         result->host_descriptors, result->harmonic_bucket_object_indices,
                         result->routed_norad_catalogue_ids,
                         /*retain_host_descriptors=*/false);

    return result;
}

}  // extern "C"
