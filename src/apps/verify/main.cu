// ============================================================================
// Pipeline Verification and Benchmarking
// ============================================================================

// Runs K0 through K3 against binary truth shards keyed by catalogue NORAD identifiers.
// It records whether each near-earth truth pair reaches K1, K2, and final confirmation.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <iterator>
#include <ctime>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include "../../screening/types/descriptor.h"
#include "../../screening/types/pipeline_state.h"
#include "../../screening/ingest/catalogue.h"
#include "../../screening/schedule/schedule.h"
#include "../../screening/api/screening.h"
#include "../../screening/types/truth_format.h"
#include "verification_kernels.cuh"
#include "verification_truth_io.h"
#include "verification_observer.cuh"

using namespace screening;
using namespace verify;

int main(int argc, char** argv) {
    const char* catalogue_path = (argc > 1) ? argv[1] : "../active_omm.json";
    const char* truth_path = (argc > 2) ? argv[2] : "oracle_truth.truthbin";
    double horizon_minutes = (argc > 3) ? atof(argv[3]) : 1440.0;
    double screening_radius_km = (argc > 4) ? atof(argv[4]) : 5.0;

    // Block size in objects. 0 disables blocking (single full sweep). >0 processes pair space
    // in block-pairs (O(n + buffers) peak memory) to fit within limited memory.
    int block_size = (argc > 5) ? atoi(argv[5]) : 0;

    // skip_validation_bookkeeping = 1 bypasses truth bookkeeping to measure pipeline throughput alone.
    int skip_validation_bookkeeping = (argc > 6) ? atoi(argv[6]) : 0;

    // warm_bench = 1 runs a full pass first and excludes it, so the measured pass is not paying cold start.
    const bool warm_benchmark = (argc > 7) && atoi(argv[7]);
    const char* capture_env = std::getenv("BENCH_CAPTURE");
    const bool profiler_capture = capture_env && std::atoi(capture_env) != 0;

    // Forces CUDA context creation before the clock starts. The first CUDA call in a process
    // pays for context setup, and without this that cost would land inside the K0 measurement.
    cudaFree(0);
    char* catalogue_data = read_file_bytes(catalogue_path);
    if (!catalogue_data) {
        printf("cannot read %s\n", catalogue_path);
        return 1;
    }

    K0Config config;
    config.screening_radius_km = screening_radius_km;
    config.horizon_minutes = horizon_minutes;
    config.harmonic_tolerance_km = 5.0;
    config.eccentricity_route_threshold = 0.5;
    config.residual_route_threshold_km = 25.0;
    config.sgp4_model_allowance_km = 1.0;
    config.common_epoch_julian_date = 0.0;

    // When set, this replaces the routing threshold with its value, zero included. Callers that
    // want the configured default leave the variable unset.
    if (const char* routing_margin_km = std::getenv("DELTA_ROUTE_KM")) {
        config.residual_route_threshold_km = std::atof(routing_margin_km);
    }

    using WallClock = std::chrono::steady_clock;
    auto elapsed_wall_milliseconds = [](WallClock::time_point interval_start_time) {
        return std::chrono::duration<double, std::milli>(
            WallClock::now() - interval_start_time).count();
    };

    // End-to-end CPU wall time includes algorithm execution, allocation, launch, and stage setup.
    auto end_to_end_start_time = WallClock::now();
    auto k0_start_time = WallClock::now();
    void* k0_handle = k0_run_ex(catalogue_data, 0, &config);
    cudaDeviceSynchronize();
    double k0_wall_milliseconds = elapsed_wall_milliseconds(k0_start_time);
    if (!k0_handle) {
        printf("K0 failed\n");
        return 1;
    }
    BinaryCatalogueView binary_catalogue_view;
    const bool uses_binary_catalogue = detect_binary_catalogue(
        catalogue_data, 0, binary_catalogue_view);
    const uint64_t input_catalogue_signature = uses_binary_catalogue
        ? packed_catalogue_signature(binary_catalogue_view) : 0;
    // Warm mode runs K0 again for the measured pass, so the catalogue buffer has to survive
    // until then; it is released on the paths below instead.
    if (!warm_benchmark) {
        free(catalogue_data);
    }
    K0Result* k0_result = (K0Result*)k0_handle;

    // Truth records carry stable catalogue NORAD IDs. K0 maps near-earth members to local slots
    // for device matching; any pair containing a routed member is covered by routed processing.
    const bool skip_truth_validation = (strcmp(truth_path, "none") == 0);
    std::vector<const char*> truth_paths;
    if (!skip_truth_validation) {
        truth_paths.push_back(truth_path);
        for (int argument_index = 8; argument_index < argc; ++argument_index) {
            truth_paths.push_back(argv[argument_index]);
        }
    }
    std::vector<int> truth_object_indices;
    int routed_truth_pair_count = 0;
    uint64_t total_truth_pair_count = 0;
    if (!skip_truth_validation) {
        std::vector<screening::TruthPairRecord> truth_pairs;
        screening::TruthFileHeader common_truth_header{};
        double loaded_horizon_minutes = 0.0;
        for (const char* path : truth_paths) {
            screening::TruthFileHeader truth_header{};
            std::vector<screening::TruthPairRecord> shard_pairs;
            if (!read_truth_file(path, truth_header, shard_pairs)) {
                printf("cannot read truth %s\n", path);
                return 1;
            }
            if (std::abs(static_cast<double>(truth_header.screening_radius_km)
                         - screening_radius_km) > 1e-5
                || truth_header.horizon_minutes > horizon_minutes + 1e-9) {
                printf("truth parameters do not match horizon or screening radius\n");
                k0_free(k0_handle);
                return 1;
            }
            if (truth_paths.size() == 1 || loaded_horizon_minutes == 0.0) {
                common_truth_header = truth_header;
            } else if (truth_header.catalogue_signature
                           != common_truth_header.catalogue_signature
                       || truth_header.catalogue_object_count
                           != common_truth_header.catalogue_object_count
                       || truth_header.sampling_step_seconds
                           != common_truth_header.sampling_step_seconds
                       || truth_header.screening_radius_km
                           != common_truth_header.screening_radius_km
                       || truth_header.common_epoch_julian_date
                           != common_truth_header.common_epoch_julian_date) {
                printf("truth shards do not describe one configuration\n");
                k0_free(k0_handle);
                return 1;
            }
            loaded_horizon_minutes = std::max(
                loaded_horizon_minutes, truth_header.horizon_minutes);
            total_truth_pair_count += truth_header.pair_count;
            truth_pairs.insert(truth_pairs.end(), shard_pairs.begin(), shard_pairs.end());
        }
        if (std::abs(loaded_horizon_minutes - horizon_minutes) > 1e-9) {
            printf("truth shards do not reach the requested horizon\n");
            k0_free(k0_handle);
            return 1;
        }
        if (uses_binary_catalogue
            && (common_truth_header.catalogue_signature != input_catalogue_signature
                || common_truth_header.catalogue_object_count
                   != static_cast<uint64_t>(binary_catalogue_view.object_count))) {
            printf("truth catalogue does not match the input catalogue\n");
            k0_free(k0_handle);
            return 1;
        }
        std::unordered_map<int, int> near_earth_index_by_norad;
        near_earth_index_by_norad.reserve((size_t)k0_result->host_descriptors.n * 2);
        for (int object_index = 0; object_index < k0_result->host_descriptors.n; ++object_index) {
            near_earth_index_by_norad.emplace(
                k0_result->host_descriptors.norad_catalogue_ids[object_index], object_index);
        }
        std::unordered_set<int> routed_norad_ids;
        routed_norad_ids.reserve(k0_result->routed_norad_catalogue_ids.size() * 2 + 1);
        for (int norad_id : k0_result->routed_norad_catalogue_ids) {
            routed_norad_ids.insert(norad_id);
        }
        truth_object_indices.reserve(truth_pairs.size() * 2);
        for (const screening::TruthPairRecord& truth_pair : truth_pairs) {
            const auto object_a = near_earth_index_by_norad.find((int)truth_pair.norad_a);
            const auto object_b = near_earth_index_by_norad.find((int)truth_pair.norad_b);
            if (object_a != near_earth_index_by_norad.end()
                && object_b != near_earth_index_by_norad.end()) {
                truth_object_indices.push_back(object_a->second);
                truth_object_indices.push_back(object_b->second);
            } else if (routed_norad_ids.count((int)truth_pair.norad_a)
                       || routed_norad_ids.count((int)truth_pair.norad_b)) {
                ++routed_truth_pair_count;
            } else {
                printf("truth object %u/%u is absent from the catalogue classification\n",
                       truth_pair.norad_a, truth_pair.norad_b);
                k0_free(k0_handle);
                return 1;
            }
        }
    }

    const int truth_pair_count = (int)truth_object_indices.size() / 2;
    std::vector<int64_t> host_truth_pair_keys(truth_pair_count);
    for (int truth_pair_index = 0; truth_pair_index < truth_pair_count; truth_pair_index++) {
        host_truth_pair_keys[truth_pair_index] = make_sorted_pair_key(
            truth_object_indices[2 * truth_pair_index],
            truth_object_indices[2 * truth_pair_index + 1]);
    }

    // sorted+unique so the device binary search is valid; the pair list maps back by index
    std::vector<int64_t> sorted_unique_truth_pair_keys = host_truth_pair_keys;
    std::sort(sorted_unique_truth_pair_keys.begin(), sorted_unique_truth_pair_keys.end());
    sorted_unique_truth_pair_keys.erase(
        std::unique(sorted_unique_truth_pair_keys.begin(), sorted_unique_truth_pair_keys.end()),
        sorted_unique_truth_pair_keys.end());

    const int unique_truth_pair_count = (int)sorted_unique_truth_pair_keys.size();
    const bool check_k1_truth = (getenv("VERIFY_K1") && atoi(getenv("VERIFY_K1")));
    std::vector<unsigned char> host_k1_truth_hits(
        check_k1_truth ? unique_truth_pair_count : 0, 0);
    std::vector<unsigned char> emitted_truth_hits(unique_truth_pair_count, 0);
    std::vector<unsigned char> confirmed_truth_hits(unique_truth_pair_count, 0);
    std::vector<unsigned char> persistent_truth_hits(unique_truth_pair_count, 0);
    std::vector<unsigned int> truth_minimum_distance_squared_bits(
        unique_truth_pair_count, 0x7F7F7F7Fu);
    std::vector<unsigned int> earliest_arc_start_bits(
        unique_truth_pair_count, 0xFFFFFFFFu);
    std::vector<unsigned int> latest_arc_end_bits(unique_truth_pair_count, 0);
    std::vector<float> total_arc_duration_minutes(unique_truth_pair_count, 0.0f);
    std::vector<int> truth_arc_count(unique_truth_pair_count, 0);
    std::vector<unsigned int> latest_arc_start_bits(unique_truth_pair_count, 0);

    // False-positive diagnostics copy confirmed records to the host when requested.
    const bool collect_false_positive_curve = (getenv("VERIFY_FPCURVE") && atoi(getenv("VERIFY_FPCURVE")));

    BlockedScheduleStats schedule_statistics;
    BlockedScheduleContext* blocked_schedule = create_blocked_schedule(
        k0_result->device_descriptors,
        horizon_minutes,
        screening_radius_km,
        block_size,
        !warm_benchmark,
        schedule_statistics);
    if (!blocked_schedule) {
        printf("cannot allocate blocked pipeline schedule\n");
        return 2;
    }
    if (block_size < 0) {
        printf("Automatic block sizing: free=%.0f MB block=%d max_surv=%d cand=%d pers=%d conf=%d\n",
               schedule_statistics.adaptive_free_device_bytes / 1048576.0,
               schedule_statistics.objects_per_block,
               schedule_statistics.survivor_capacity,
               schedule_statistics.candidate_arc_capacity,
               schedule_statistics.persistent_arc_capacity,
               schedule_statistics.confirmed_approach_capacity);
    }

    std::vector<std::pair<int64_t, float>> pair_minimum_distance_records;
    // Distinct-pair counting copies emitted records to the host and deduplicates them there.
    const bool collect_unique_pair_counts =
        (getenv("VERIFY_UNIQUE_COUNTS") && atoi(getenv("VERIFY_UNIQUE_COUNTS")));
    if (warm_benchmark) {
        int warm_pass_count = 0;
        const auto warm_loop_start_time = WallClock::now();

        // Repeated unmeasured passes populate caches, grow K3 scratch to the observed arc volume,
        // and let device clocks settle before the measured K0-K3 pass.
        do {
            BlockedScheduleStats warm_statistics{};
            run_blocked_schedule(
                blocked_schedule, false, nullptr, nullptr, warm_statistics);
            if (warm_statistics.capacity_overflow) {
                free(catalogue_data);
                destroy_blocked_schedule(blocked_schedule);
                k0_free(k0_handle);
                return 2;
            }
            warm_pass_count++;
        } while (elapsed_wall_milliseconds(warm_loop_start_time) < 1500.0 && warm_pass_count < 128);

        cudaDeviceSynchronize();
        // A fresh K0 state begins the measured pass while the schedule retains its warmed queues
        // and K3 scratch. The object classification must remain identical because the fixed block
        // geometry and the radial-order buffers are sized for that object count.
        const int warm_total_object_count = k0_result->total_catalogue_object_count;
        const int warm_near_earth_object_count = k0_result->host_descriptors.n;
        k0_free(k0_handle);
        if (profiler_capture) cudaProfilerStart();
        end_to_end_start_time = WallClock::now();
        k0_start_time = WallClock::now();
        k0_handle = k0_run_ex(catalogue_data, 0, &config);
        free(catalogue_data);
        cudaDeviceSynchronize();
        k0_wall_milliseconds = elapsed_wall_milliseconds(k0_start_time);
        if (!k0_handle) {
            printf("measured K0 failed after warmup\n");
            destroy_blocked_schedule(blocked_schedule);
            return 1;
        }
        k0_result = (K0Result*)k0_handle;
        if (k0_result->total_catalogue_object_count != warm_total_object_count
            || k0_result->host_descriptors.n != warm_near_earth_object_count) {
            printf("K0 classification changed between warmup and measurement: warm %d/%d measured %d/%d\n",
                   warm_total_object_count, warm_near_earth_object_count,
                   k0_result->total_catalogue_object_count, k0_result->host_descriptors.n);
            destroy_blocked_schedule(blocked_schedule);
            k0_free(k0_handle);
            return 2;
        }

        if (!rebind_blocked_schedule(
                blocked_schedule,
                k0_result->device_descriptors,
                true,
                schedule_statistics)) {
            printf("cannot bind measured K0 state to blocked schedule\n");
            destroy_blocked_schedule(blocked_schedule);
            k0_free(k0_handle);
            return 2;
        }
    }

    VerificationObserverContext verification_observer{};
    verification_observer.check_k1_truth = check_k1_truth;
    verification_observer.skip_validation_bookkeeping = skip_validation_bookkeeping != 0;
    verification_observer.collect_false_positive_curve = collect_false_positive_curve;
    verification_observer.collect_unique_pair_counts = collect_unique_pair_counts;
    verification_observer.host_truth_pair_keys = &sorted_unique_truth_pair_keys;
    verification_observer.host_k1_truth_hits = &host_k1_truth_hits;
    verification_observer.host_emitted_truth_hits = &emitted_truth_hits;
    verification_observer.host_confirmed_truth_hits = &confirmed_truth_hits;
    verification_observer.host_persistent_truth_hits = &persistent_truth_hits;
    verification_observer.host_minimum_distance_squared_bits =
        &truth_minimum_distance_squared_bits;
    verification_observer.host_earliest_arc_start_bits = &earliest_arc_start_bits;
    verification_observer.host_latest_arc_end_bits = &latest_arc_end_bits;
    verification_observer.host_total_arc_duration_minutes = &total_arc_duration_minutes;
    verification_observer.host_truth_arc_count = &truth_arc_count;
    verification_observer.host_latest_arc_start_bits = &latest_arc_start_bits;
    verification_observer.pair_minimum_distance_records = &pair_minimum_distance_records;

    const bool observes_batches = check_k1_truth || !skip_validation_bookkeeping
        || collect_unique_pair_counts;
    run_blocked_schedule(
        blocked_schedule,
        true,
        observes_batches ? observe_verification_batch : nullptr,
        observes_batches ? &verification_observer : nullptr,
        schedule_statistics);

    cudaDeviceSynchronize();
    const double end_to_end_wall_milliseconds = elapsed_wall_milliseconds(end_to_end_start_time);
    if (profiler_capture) cudaProfilerStop();

    const double k1_stage_milliseconds = schedule_statistics.k1_allocation_wall_milliseconds
        + schedule_statistics.k1_preparation_wall_milliseconds
        + schedule_statistics.k1_metadata_wall_milliseconds
        + schedule_statistics.k1_screening_wall_milliseconds;
    const double k2_stage_milliseconds = schedule_statistics.k2_allocation_wall_milliseconds
        + schedule_statistics.k2_preparation_wall_milliseconds
        + schedule_statistics.k2_blocks_wall_milliseconds;
    const double k3_stage_milliseconds = schedule_statistics.k3_allocation_wall_milliseconds
        + schedule_statistics.k3_blocks_wall_milliseconds;
    const double stage_sum_milliseconds = k0_wall_milliseconds
        + k1_stage_milliseconds + k2_stage_milliseconds + k3_stage_milliseconds;

    printf("\nConjunction screening pipeline\n");
    printf(" Catalog      : %d objects (%d near-earth, %d routed)\n",
           k0_result->total_catalogue_object_count,
           k0_result->host_descriptors.n,
           (int)k0_result->routed_norad_catalogue_ids.size());
    printf(" Horizon      : %.0f min\n", horizon_minutes);
    printf(" Threshold    : %.1f km\n\n", screening_radius_km);
    printf("Timings\n");
    printf(" K0 Descriptor: %7.2f ms\n", k0_wall_milliseconds);
    printf(" K1 Prune     : %7.2f ms  (Survivors: %lld)\n",
           k1_stage_milliseconds, schedule_statistics.survivor_count);
    printf(" K2 Emit      : %7.2f ms  (Arcs     : %lld)\n",
           k2_stage_milliseconds, schedule_statistics.candidate_arc_count);
    printf(" K3 Confirm   : %7.2f ms  (Records  : %lld)\n",
           k3_stage_milliseconds, schedule_statistics.confirmed_approach_count);
    printf(" Total Wall   : %7.2f ms\n", stage_sum_milliseconds);

    if (schedule_statistics.capacity_overflow) {
        printf("\nBuffer overflow: records and derived metrics are incomplete.\n\n");
        release_truth_window(verification_observer);
        destroy_blocked_schedule(blocked_schedule);
        k0_free(k0_handle);
        return 2;
    }

    if (verification_observer.truth_window_failed) {
        printf("\nCannot allocate or read the truth window.\n\n");
        release_truth_window(verification_observer);
        destroy_blocked_schedule(blocked_schedule);
        k0_free(k0_handle);
        return 2;
    }

    double reduction_seconds = (double)clock() / CLOCKS_PER_SEC;
    std::vector<float> truth_minimum_distance_squared_km2(unique_truth_pair_count);
    std::memcpy(truth_minimum_distance_squared_km2.data(),
                truth_minimum_distance_squared_bits.data(),
                (size_t)unique_truth_pair_count * sizeof(float));

    // Dumps each local truth pair with its closest modeled distance. The pair IDs are local K0
    // slots because this diagnostic is consumed together with the current verifier run.
    if (getenv("VERIFY_DUMP")) {
        FILE* dump_file = fopen(getenv("VERIFY_DUMP"), "wb");
        if (dump_file) {
            int32_t dumped_pair_count = unique_truth_pair_count;
            fwrite(&dumped_pair_count, 4, 1, dump_file);
            for (int truth_pair_index = 0; truth_pair_index < unique_truth_pair_count; truth_pair_index++) {
                int32_t object_a_index = (int32_t)(sorted_unique_truth_pair_keys[truth_pair_index] >> 32);
                int32_t object_b_index = (int32_t)(uint32_t)sorted_unique_truth_pair_keys[truth_pair_index];
                fwrite(&object_a_index, 4, 1, dump_file);
                fwrite(&object_b_index, 4, 1, dump_file);
                fwrite(&truth_minimum_distance_squared_km2[truth_pair_index], 4, 1, dump_file);
            }
            fclose(dump_file);
            printf("Dumped %d truth pairs with modeled dist^2 to %s\n",
                   unique_truth_pair_count, getenv("VERIFY_DUMP"));
        }
    }

    // Computes the normalized confirmation margin
    // sqrt(dmin) / (rho + delta3_A + delta3_B + eps3_A + eps3_B) for each truth pair. Values near
    // one lie at the confirmation threshold; sorting exposes the distribution without affecting
    // verification counters. Host descriptors are materialized here because the calculation uses
    // their residual radii and must remain outside the timed pipeline stages.
    k0_materialize_host_desc(k0_handle);
    {
        const int host_object_count = k0_result->host_descriptors.n;
        std::vector<float> third_harmonic_margin_km((size_t)host_object_count, 0.0f);
        for (int object_index = 0; object_index < host_object_count; object_index++) {
            if ((int)k0_result->host_descriptors.retained_harmonic_count[object_index] < 3) continue;
            // Harmonic-major layout, so slot k=3 for this object. For an object retaining three
            // harmonics that is the first dropped one, whose amplitude is the eps3 margin K3
            // charges for the truncated tail.
            const size_t harmonic_offset = (size_t)3 * host_object_count + object_index;
            const double x_real = k0_result->host_descriptors.Xre[harmonic_offset];
            const double x_imaginary = k0_result->host_descriptors.Xim[harmonic_offset];
            const double y_real = k0_result->host_descriptors.Yre[harmonic_offset];
            const double y_imaginary = k0_result->host_descriptors.Yim[harmonic_offset];
            third_harmonic_margin_km[object_index] = (float)(
                sqrt(x_real * x_real + x_imaginary * x_imaginary + y_real * y_real + y_imaginary * y_imaginary)
                * (1.0 + screening::HARM_GUARD));
        }

        std::vector<std::pair<float, int>> normalized_margins;
        normalized_margins.reserve(unique_truth_pair_count);
        int unconfirmed_truth_pair_count = 0;
        // Modelled distance of each confirmed truth pair in km, and the part of its threshold left
        // over (threshold minus distance), for the margin census printed below.
        std::vector<double> modelled_distance_km;
        std::vector<double> remaining_slack_km;
        modelled_distance_km.reserve(unique_truth_pair_count);
        remaining_slack_km.reserve(unique_truth_pair_count);
        for (int truth_pair_index = 0; truth_pair_index < unique_truth_pair_count; truth_pair_index++) {
            const int object_a_index = (int)(sorted_unique_truth_pair_keys[truth_pair_index] >> 32);
            const int object_b_index = (int)(uint32_t)sorted_unique_truth_pair_keys[truth_pair_index];
            if (object_a_index < 0 || object_a_index >= host_object_count
                || object_b_index < 0 || object_b_index >= host_object_count) continue;
            // A pair the pipeline never evaluated still carries the initialized sentinel near
            // FLT_MAX. Written as a negated comparison so a NaN falls into the same branch rather
            // than passing as a distance.
            if (!(truth_minimum_distance_squared_km2[truth_pair_index] < 3.0e38f)) {
                ++unconfirmed_truth_pair_count;
                continue;
            }
            const double inflated_screening_radius_km = screening_radius_km
                + k0_result->host_descriptors.k3_residual_radius_km[object_a_index]
                + k0_result->host_descriptors.k3_residual_radius_km[object_b_index]
                + third_harmonic_margin_km[object_a_index]
                + third_harmonic_margin_km[object_b_index];
            normalized_margins.push_back(std::make_pair(
                (float)(sqrt((double)truth_minimum_distance_squared_km2[truth_pair_index])
                        / (inflated_screening_radius_km > 0.0 ? inflated_screening_radius_km : 1.0)),
                truth_pair_index));
            const double distance_km = sqrt(fmax((double)truth_minimum_distance_squared_km2[truth_pair_index], 0.0));
            modelled_distance_km.push_back(distance_km);
            remaining_slack_km.push_back(inflated_screening_radius_km - distance_km);
        }
        std::sort(normalized_margins.begin(), normalized_margins.end());

        // Margin census: how close each confirmed truth pair came to being lost. A pair whose
        // modelled distance is already below rho needs none of the widening to be confirmed; the
        // rest depend on the error budget, and the smallest remaining slack is the tightest call.
        if (getenv("VERIFY_MARGIN") && !normalized_margins.empty()) {
            const size_t confirmed_count = modelled_distance_km.size();
            size_t within_rho = 0, within_rho_plus_one = 0, negative_estimate = 0;
            // A negative squared distance is an estimate that undershot zero (the harmonic form
            // a - sqrt(b^2 + c^2) can), which the census would otherwise count as distance 0.
            for (const auto& margin : normalized_margins) {
                if (truth_minimum_distance_squared_km2[margin.second] < 0.0f) ++negative_estimate;
            }
            for (double distance_km : modelled_distance_km) {
                if (distance_km <= screening_radius_km) ++within_rho;
                if (distance_km <= screening_radius_km + 1.0) ++within_rho_plus_one;
            }
            std::vector<double> sorted_slack = remaining_slack_km;
            std::sort(sorted_slack.begin(), sorted_slack.end());
            auto quantile = [](const std::vector<double>& values, double fraction) {
                return values[(size_t)(fraction * (double)(values.size() - 1))];
            };
            auto ratio_quantile = [&normalized_margins](double fraction) {
                return (double)normalized_margins[(size_t)(fraction * (double)(normalized_margins.size() - 1))].first;
            };
            printf("\nMargin census (confirmed truth pairs)\n");
            printf(" Confirmed truth pairs     : %zu (%d returned only as time windows)\n",
                   confirmed_count, unconfirmed_truth_pair_count);
            printf(" Negative squared estimate : %zu (%.3f%%)\n", negative_estimate, 100.0 * negative_estimate / confirmed_count);
            printf(" Modelled distance <= rho  : %zu (%.3f%%)\n", within_rho, 100.0 * within_rho / confirmed_count);
            printf(" Modelled distance <= rho+1: %zu (%.3f%%)\n", within_rho_plus_one, 100.0 * within_rho_plus_one / confirmed_count);
            printf(" Distance/threshold  max %.4f  p99.99 %.4f  p99.9 %.4f  p99 %.4f  p50 %.4f\n",
                   ratio_quantile(1.0), ratio_quantile(0.9999), ratio_quantile(0.999),
                   ratio_quantile(0.99), ratio_quantile(0.5));
            printf(" Remaining slack (km)  min %.3f  p0.01 %.3f  p0.1 %.3f  p1 %.3f  p50 %.3f\n",
                   sorted_slack.front(), quantile(sorted_slack, 0.0001), quantile(sorted_slack, 0.001),
                   quantile(sorted_slack, 0.01), quantile(sorted_slack, 0.5));
        }
    }

    // Sorted in place for the distance distribution, which destroys the correspondence between
    // index i and truth pair i. Everything keyed by pair, the dump and the margin census above,
    // must therefore run before this line.
    std::sort(truth_minimum_distance_squared_km2.begin(), truth_minimum_distance_squared_km2.end());
    std::vector<float> pair_minimum_distances_squared_km2;
    // Under VERIFY_FPCURVE, reduce the per-record distances to one sorted minimum per pair for the
    // optional false-positive-curve diagnostic.
    if (collect_false_positive_curve) {
        // Lexicographical sort by (key, dmin) guarantees the first record per key provides the minimum.
        std::sort(pair_minimum_distance_records.begin(), pair_minimum_distance_records.end());
        pair_minimum_distances_squared_km2.reserve(pair_minimum_distance_records.size() / 2 + 1);
        for (size_t record_index = 0; record_index < pair_minimum_distance_records.size(); ) {
            pair_minimum_distances_squared_km2.push_back(pair_minimum_distance_records[record_index].second);
            const int64_t pair_key = pair_minimum_distance_records[record_index].first;
            while (record_index < pair_minimum_distance_records.size()
                   && pair_minimum_distance_records[record_index].first == pair_key) {
                ++record_index;
            }
        }
        std::sort(pair_minimum_distances_squared_km2.begin(), pair_minimum_distances_squared_km2.end());
    }

    reduction_seconds = (double)clock() / CLOCKS_PER_SEC - reduction_seconds;

    // truth pair i -> its slot in the sorted/unique key array
    const auto truth_slot = [&sorted_unique_truth_pair_keys](int64_t truth_key) {
        return static_cast<int>(std::lower_bound(
            sorted_unique_truth_pair_keys.begin(),
            sorted_unique_truth_pair_keys.end(),
            truth_key) - sorted_unique_truth_pair_keys.begin());
    };

    // Truth pairs K2 never emitted an arc for. This count feeds the process exit status below.
    int emitted_false_negative_count = 0;
    std::vector<std::pair<int, int>> missing_emitted_pairs;
    for (int truth_pair_index = 0; truth_pair_index < truth_pair_count; truth_pair_index++) {
        int object_a_index = truth_object_indices[2 * truth_pair_index];
        int object_b_index = truth_object_indices[2 * truth_pair_index + 1];
        if (!emitted_truth_hits[truth_slot(make_sorted_pair_key(object_a_index, object_b_index))]) {
            emitted_false_negative_count++;
            if ((int)missing_emitted_pairs.size() < 15) {
                missing_emitted_pairs.push_back(std::make_pair(object_a_index, object_b_index));
            }
        }
    }

    // Counts truth pairs that K1 never passed, separating a drop at the annulus test from a drop
    // during K2 arc placement.
    if (check_k1_truth) {
        int k1_false_negative_count = 0;
        for (int truth_pair_index = 0; truth_pair_index < truth_pair_count; truth_pair_index++) {
            if (!host_k1_truth_hits[truth_slot(make_sorted_pair_key(
                    truth_object_indices[2 * truth_pair_index],
                    truth_object_indices[2 * truth_pair_index + 1]))]) {
                k1_false_negative_count++;
            }
        }
    }

    // A truth pair counts as found if K3 confirmed it or if K2 routed it to a persistent arc,
    // since a persistent arc hands the whole horizon to the confirm stage and so cannot drop it.
    // Anything in neither category is a real miss.
    int confirmed_truth_pair_count = 0;
    int persistent_truth_pair_count = 0;
    int final_false_negative_count = 0;
    std::vector<std::pair<int, int>> missing_final_pairs;

    for (int truth_pair_index = 0; truth_pair_index < truth_pair_count; truth_pair_index++) {
        int object_a_index = truth_object_indices[2 * truth_pair_index];
        int object_b_index = truth_object_indices[2 * truth_pair_index + 1];
        int truth_index = truth_slot(make_sorted_pair_key(object_a_index, object_b_index));
        bool is_confirmed = (confirmed_truth_hits[truth_index] != 0);
        bool is_persistent = (persistent_truth_hits[truth_index] != 0);
        if (is_confirmed) {
            confirmed_truth_pair_count++;
        } else if (is_persistent) {
            persistent_truth_pair_count++;
        } else {
            final_false_negative_count++;
            missing_final_pairs.push_back({object_a_index, object_b_index});
        }
    }

    // Splits the false negatives by where they were lost. A pair with an arc reached K2, which
    // placed a window over it, and was then rejected in K3, so the fault is in the confirmation
    // geometry or the residual budget. A pair with no arc never got that far, and the fault is in
    // the K1 bound or in K2 arc placement. The earliest-start sentinel distinguishes these cases.
    if (final_false_negative_count > 0) {
        int missing_pair_without_arc_count = 0;
        int missing_pair_with_arc_count = 0;
        for (size_t missing_pair_index = 0; missing_pair_index < missing_final_pairs.size(); ++missing_pair_index) {
            int truth_index = truth_slot(make_sorted_pair_key(
                missing_final_pairs[missing_pair_index].first,
                missing_final_pairs[missing_pair_index].second));
            bool has_arc = (earliest_arc_start_bits[truth_index] != 0xFFFFFFFFu);
            if (has_arc) {
                ++missing_pair_with_arc_count;
            } else {
                ++missing_pair_without_arc_count;
            }
        }
        printf("   FN pairs with K2 arc: %d\n", missing_pair_with_arc_count);
        printf("   FN pairs lacking K2 arc: %d\n", missing_pair_without_arc_count);
    }

    long long screened_pair_count = (long long)k0_result->host_descriptors.n
        * (k0_result->host_descriptors.n - 1) / 2;

    if (collect_unique_pair_counts) {
        printf("\nDistinct pairs\n");
        printf(" K3 Distinct Pairs : %lld\n",
               verification_observer.total_distinct_confirmed_pairs);
        printf(" Persist Distinct  : %lld\n",
               verification_observer.total_distinct_persistent_pairs);
        printf(" Final Distinct    : %lld\n",
               verification_observer.total_final_near_earth_pairs);
    }

    printf("\nVerification\n");
    printf(" Total Pairs Screened : %lld\n", screened_pair_count);
    if (!skip_truth_validation) {
        printf(" Truth Pairs          : %llu (%d routed)\n",
               static_cast<unsigned long long>(total_truth_pair_count), routed_truth_pair_count);
    }
    // With no truth file, false negatives are not checked; zero would imply a measured result
    // that this mode does not produce.
    if (skip_truth_validation) {
        printf(" False Negatives (FN) : not checked, no truth file given\n");
    } else {
        printf(" False Negatives (FN) : %d\n", final_false_negative_count);
    }
    printf("\n");

    destroy_blocked_schedule(blocked_schedule);
    release_truth_window(verification_observer);
    k0_free(k0_handle);
    return (emitted_false_negative_count == 0 && final_false_negative_count == 0) ? 0 : 1;
}
