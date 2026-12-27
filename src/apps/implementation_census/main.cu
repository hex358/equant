// ============================================================================
// Implementation Census: Measured Inputs for the Implementation-Section Figures
// ============================================================================

// Runs K0 and the shipped K1 ordering, K2 emission and K3 key formula on one catalogue and writes
// the four measurements the Implementation figures are drawn from. Nothing here re-implements a
// screening decision: the annulus bounds and radial order are read out of k1_prep_order's own
// scratch, the arcs are the ones run_blocked_schedule emits, and the double-single phase is
// evaluated by the shipped evaluate_reduced_mean_anomaly.
//
//   implementation_census CATALOGUE HORIZON_MIN RHO_KM OVERLAY_BLOCK OUT_DIR [k1]
//
// OVERLAY_BLOCK is the block size, in objects, whose block-pair skip pattern is written for the
// traversal figure; 0 skips that output and a negative value takes the size the adaptive
// scheduler picks on this device. A trailing "k1" stops after the K1 outputs. Files written to
// OUT_DIR:
//   traversal.txt  pair-space tile map, downsampled, and the block-pair launch pattern
//   k1_tile.txt    lane occupancy of the star bound with and without compaction, and one tile
//   arcs.bin       per-arc fast-cycle counts in K2 emission order (whole-catalogue block)
//   precision.bin  phase error of the double-single and plain FP32 paths against FP64

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <map>
#include <cuda_runtime.h>
#include "../../screening/types/descriptor.h"
#include "../../screening/types/pipeline_state.h"
#include "../../screening/schedule/schedule.h"
#include "../../screening/api/screening.h"
#include "../../screening/stages/stages.h"
#include "../../screening/math/orbital_state.cuh"

using namespace screening;

namespace {

// K1 tiles are 32 x 32 pairs; see K1_TILE_SIZE in math/pair_bounds.cuh.
constexpr int TILE = 32;
// Pixels per side of the downsampled traversal map.
constexpr int TRAVERSAL_MAP_PIXELS = 400;
// Samples across [0, H] for the phase-precision measurement, endpoints included.
constexpr int PRECISION_TIME_SAMPLES = 65;

char* read_catalogue(const char* path) {
    FILE* file = fopen(path, "rb");
    if (!file) return nullptr;
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    char* bytes = (char*)malloc(size + 1);
    size_t read = fread(bytes, 1, size, file);
    fclose(file);
    bytes[read] = 0;
    return bytes;
}

// ----------------------------------------------------------------------------
// Pair-space traversal and K1 two-phase tile
// ----------------------------------------------------------------------------
// Replays screen_k1_pair_tiles' loop structure on the host over the bounds K1 itself computed:
// the diagonal skip, the interval-stabbing exit and the Phase 1 annulus test, evaluated in the
// same FP32 expressions. It counts, per warp of Phase 1, how many lanes would run the star bound
// if it were evaluated in place, against the lanes it occupies after compaction.
void census_k1(const DeviceDescriptorArrays& descriptors, double screening_radius_km,
               int overlay_block_size, const std::string& out_dir) {
    const int n = descriptors.n;
    float* device_scratch = nullptr;
    cudaMalloc(&device_scratch, k1_scratch_floats(n) * sizeof(float));
    k1_prep_order(descriptors, screening_radius_km, device_scratch);
    cudaDeviceSynchronize();

    std::vector<float> minimum_radius(n), maximum_radius(n), residual(n), sorted_lower(n);
    std::vector<int> order(n);
    cudaMemcpy(minimum_radius.data(), device_scratch, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(maximum_radius.data(), device_scratch + n, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(sorted_lower.data(), device_scratch + 8 * (size_t)n, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(order.data(), device_scratch + 10 * (size_t)n, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(residual.data(), descriptors.k1_k2_residual_radius_km, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(device_scratch);

    std::vector<float> lower(n), upper(n);
    for (int slot = 0; slot < n; ++slot) {
        const int object = order[slot];
        lower[slot] = minimum_radius[object] - residual[object] - (float)screening_radius_km;
        upper[slot] = maximum_radius[object] + residual[object];
    }

    const int tile_count = (n + TILE - 1) / TILE;
    const int tiles_per_pixel = std::max(1, (tile_count + TRAVERSAL_MAP_PIXELS - 1) / TRAVERSAL_MAP_PIXELS);
    const int pixels = (tile_count + tiles_per_pixel - 1) / tiles_per_pixel;
    std::vector<double> pixel_visited(pixels * (size_t)pixels, 0.0), pixel_upper(pixels * (size_t)pixels, 0.0);
    std::vector<double> pixel_survivors(pixels * (size_t)pixels, 0.0), pixel_tested(pixels * (size_t)pixels, 0.0);

    long long visited_tile_pairs = 0, upper_tile_pairs = 0, tested_pairs = 0, annulus_survivors = 0;
    long long in_place_warps = 0, in_place_lanes = 0, compacted_warps = 0;
    // One tile for the figure: the first visited off-diagonal tile pair whose annulus survival
    // lies between 30% and 60%, so both states of the mask are visible.
    int example_a = -1, example_b = -1;
    std::vector<uint8_t> example_mask(TILE * TILE, 0);

    for (int a_tile = 0; a_tile < tile_count; ++a_tile) {
        const int a_first = a_tile * TILE;
        float maximum_upper_a = -1e30f;
        for (int i = 0; i < TILE; ++i)
            if (a_first + i < n) maximum_upper_a = std::max(maximum_upper_a, upper[a_first + i]);
        for (int b_tile = a_tile; b_tile < tile_count; ++b_tile) ++upper_tile_pairs;

        for (int b_tile = 0; b_tile < tile_count; ++b_tile) {
            const int b_first = b_tile * TILE;
            if (b_first + TILE <= a_first) continue;
            if (b_first >= n) break;
            if (sorted_lower[b_first] > maximum_upper_a) break;
            ++visited_tile_pairs;

            int tile_survivors = 0, tile_tested = 0;
            std::vector<uint8_t> mask(TILE * TILE, 0);
            for (int b = 0; b < TILE; ++b) {
                int row_survivors = 0;
                for (int a = 0; a < TILE; ++a) {
                    const bool valid = (a_first + a < n) && (b_first + b < n)
                        && !(a_first == b_first && a >= b);
                    if (!valid) continue;
                    ++tile_tested;
                    const bool overlap = lower[a_first + a] <= upper[b_first + b]
                        && lower[b_first + b] <= upper[a_first + a];
                    if (overlap) { ++row_survivors; mask[b * TILE + a] = 1; }
                }
                // A Phase 1 warp is one tile row: 32 A lanes against a fixed B object.
                if (row_survivors > 0) { ++in_place_warps; in_place_lanes += row_survivors; }
                tile_survivors += row_survivors;
            }
            compacted_warps += (tile_survivors + 31) / 32;
            tested_pairs += tile_tested;
            annulus_survivors += tile_survivors;

            const size_t pixel = (size_t)(a_tile / tiles_per_pixel) * pixels + (b_tile / tiles_per_pixel);
            pixel_visited[pixel] += 1.0;
            pixel_survivors[pixel] += tile_survivors;
            pixel_tested[pixel] += tile_tested;

            const double survival = tile_tested ? (double)tile_survivors / tile_tested : 0.0;
            if (example_a < 0 && a_tile != b_tile && survival > 0.3 && survival < 0.6) {
                example_a = a_tile;
                example_b = b_tile;
                example_mask = mask;
            }
        }
    }
    for (int a_tile = 0; a_tile < tile_count; ++a_tile)
        for (int b_tile = a_tile; b_tile < tile_count; ++b_tile)
            pixel_upper[(size_t)(a_tile / tiles_per_pixel) * pixels + (b_tile / tiles_per_pixel)] += 1.0;

    FILE* traversal = fopen((out_dir + "/traversal.txt").c_str(), "w");
    fprintf(traversal, "objects %d\ntiles %d\ntiles_per_pixel %d\npixels %d\n", n, tile_count, tiles_per_pixel, pixels);
    fprintf(traversal, "upper_tile_pairs %lld\nvisited_tile_pairs %lld\n", upper_tile_pairs, visited_tile_pairs);
    // Per pixel: the share of its upper-triangle tile pairs K1 visits, and the annulus survival
    // among the pairs it tests (-1 where nothing is visited). Rows are A, columns B.
    fprintf(traversal, "visited_share\n");
    for (int row = 0; row < pixels; ++row) {
        for (int column = 0; column < pixels; ++column) {
            const size_t pixel = (size_t)row * pixels + column;
            fprintf(traversal, "%.4f ", pixel_upper[pixel] > 0 ? pixel_visited[pixel] / pixel_upper[pixel] : -1.0);
        }
        fprintf(traversal, "\n");
    }
    fprintf(traversal, "annulus_survival\n");
    for (int row = 0; row < pixels; ++row) {
        for (int column = 0; column < pixels; ++column) {
            const size_t pixel = (size_t)row * pixels + column;
            fprintf(traversal, "%.4f ", pixel_tested[pixel] > 0 ? pixel_survivors[pixel] / pixel_tested[pixel] : -1.0);
        }
        fprintf(traversal, "\n");
    }

    // Block-pair launch pattern for the overlay block size, by the rule run_blocked_schedule
    // applies: a block-pair is skipped when B's lowest annulus lies above A's highest.
    if (overlay_block_size > 0) {
        const int block_count = (n + overlay_block_size - 1) / overlay_block_size;
        std::vector<float> block_lower(block_count, 1e30f), block_upper(block_count, -1e30f);
        for (int slot = 0; slot < n; ++slot) {
            const int block = slot / overlay_block_size;
            block_lower[block] = std::min(block_lower[block], sorted_lower[slot]);
            block_upper[block] = std::max(block_upper[block], upper[slot]);
        }
        int launched = 0, skipped = 0;
        fprintf(traversal, "block_size %d\nblocks %d\nblock_launch\n", overlay_block_size, block_count);
        for (int a = 0; a < block_count; ++a) {
            for (int b = 0; b < block_count; ++b) {
                int state = -1;
                if (b >= a) {
                    state = block_lower[b] > block_upper[a] ? 0 : 1;
                    (state ? launched : skipped)++;
                }
                fprintf(traversal, "%d ", state);
            }
            fprintf(traversal, "\n");
        }
        fprintf(traversal, "launched_block_pairs %d\nskipped_block_pairs %d\n", launched, skipped);
    }
    fclose(traversal);

    FILE* tile = fopen((out_dir + "/k1_tile.txt").c_str(), "w");
    fprintf(tile, "visited_tile_pairs %lld\ntested_pairs %lld\nannulus_survivors %lld\n",
            visited_tile_pairs, tested_pairs, annulus_survivors);
    fprintf(tile, "in_place_warps %lld\nin_place_mean_lanes %.4f\n", in_place_warps,
            in_place_warps ? (double)in_place_lanes / in_place_warps : 0.0);
    fprintf(tile, "compacted_warps %lld\ncompacted_mean_lanes %.4f\n", compacted_warps,
            compacted_warps ? (double)annulus_survivors / compacted_warps : 0.0);
    fprintf(tile, "example_tiles %d %d\nexample_mask\n", example_a, example_b);
    for (int b = 0; b < TILE; ++b) {
        for (int a = 0; a < TILE; ++a) fprintf(tile, "%d", example_mask[b * TILE + a]);
        fprintf(tile, "\n");
    }
    fclose(tile);
    printf("[k1] %d tiles, %lld of %lld upper tile pairs visited, star-bound lanes %.2f in place vs %.2f compacted\n",
           tile_count, visited_tile_pairs, upper_tile_pairs,
           in_place_warps ? (double)in_place_lanes / in_place_warps : 0.0,
           compacted_warps ? (double)annulus_survivors / compacted_warps : 0.0);
}

// ----------------------------------------------------------------------------
// K3 arc lengths in emission order
// ----------------------------------------------------------------------------
struct ArcCensus {
    const double* mean_anomaly_rate;  // host, per near-earth object
    std::vector<uint16_t> cycle_counts;
    int batches = 0;
};

// Computes each candidate arc's fast-cycle count with build_k3_approach_count_sort_keys' own
// expression, unclamped, in the order K2 emitted the arcs.
void observe_arcs(const BlockedBatchView& batch, void* user_data) {
    ArcCensus& census = *static_cast<ArcCensus*>(user_data);
    ++census.batches;
    std::vector<CandidateArc> arcs(batch.candidate_arc_count);
    cudaMemcpy(arcs.data(), batch.device_candidate_arcs,
               arcs.size() * sizeof(CandidateArc), cudaMemcpyDeviceToHost);
    auto global_object = [&](int local_index) {
        const int slot = (local_index < batch.block_a_count)
            ? batch.block_a_offset + local_index
            : batch.block_b_offset + (local_index - batch.block_a_count);
        return batch.host_radius_order_to_object[slot];
    };
    for (const CandidateArc& arc : arcs) {
        const float summed_rate = (float)census.mean_anomaly_rate[global_object(arc.object_a_index)]
            + (float)census.mean_anomaly_rate[global_object(arc.object_b_index)];
        int count = (int)floorf((arc.end_time_minutes - arc.start_time_minutes) * summed_rate
                                * (float)INV_TWO_PI + 0.5f) + 1;
        if (count < 1) count = 1;
        census.cycle_counts.push_back((uint16_t)std::min(count, 65535));
    }
}

void census_arcs(const DeviceDescriptorArrays& descriptors, const HostDescriptorArrays& host,
                 double horizon_minutes, double screening_radius_km, int objects_per_block,
                 const std::string& out_dir) {
    BlockedScheduleStats statistics{};
    // Zero selects one catalogue-wide block, so the whole emission order is a single batch; a
    // negative value selects the adaptive blocks the pipeline uses, which large catalogues need
    // because one block overflows the survivor queue. Blocking changes the order of the arcs,
    // not which arcs are emitted.
    BlockedScheduleContext* schedule = create_blocked_schedule(
        descriptors, horizon_minutes, screening_radius_km, objects_per_block, false, statistics);
    ArcCensus census;
    census.mean_anomaly_rate = host.mean_anomaly_rate_rad_per_min.data();
    run_blocked_schedule(schedule, false, observe_arcs, &census, statistics);
    destroy_blocked_schedule(schedule);

    FILE* file = fopen((out_dir + "/arcs.bin").c_str(), "wb");
    const int32_t count = (int32_t)census.cycle_counts.size();
    fwrite(&count, sizeof(count), 1, file);
    fwrite(census.cycle_counts.data(), sizeof(uint16_t), census.cycle_counts.size(), file);
    fclose(file);
    printf("[arcs] %d batches, %d candidate arcs\n", census.batches, count);
}

// ----------------------------------------------------------------------------
// One pair's arcs
// ----------------------------------------------------------------------------
struct PairArc {
    bool persistent;
    float start_minutes;
    float end_minutes;
};

struct PairArcs {
    int objects[2];  // near-earth object indices
    std::vector<PairArc> arcs;
};

// Keeps the candidate and persistent arcs whose two block-local indices map to the pair.
void observe_pair_arcs(const BlockedBatchView& batch, void* user_data) {
    PairArcs& wanted = *static_cast<PairArcs*>(user_data);
    auto global_object = [&](int local_index) {
        const int slot = (local_index < batch.block_a_count)
            ? batch.block_a_offset + local_index
            : batch.block_b_offset + (local_index - batch.block_a_count);
        return batch.host_radius_order_to_object[slot];
    };
    auto is_pair = [&](int a, int b) {
        const int ga = global_object(a), gb = global_object(b);
        return (ga == wanted.objects[0] && gb == wanted.objects[1])
            || (ga == wanted.objects[1] && gb == wanted.objects[0]);
    };
    std::vector<CandidateArc> candidates(batch.candidate_arc_count);
    cudaMemcpy(candidates.data(), batch.device_candidate_arcs,
               candidates.size() * sizeof(CandidateArc), cudaMemcpyDeviceToHost);
    for (const CandidateArc& arc : candidates)
        if (is_pair(arc.object_a_index, arc.object_b_index))
            wanted.arcs.push_back({false, arc.start_time_minutes, arc.end_time_minutes});
    std::vector<PersistentArc> persistent(batch.persistent_arc_count);
    cudaMemcpy(persistent.data(), batch.device_persistent_arcs,
               persistent.size() * sizeof(PersistentArc), cudaMemcpyDeviceToHost);
    for (const PersistentArc& arc : persistent)
        if (is_pair(arc.object_a_index, arc.object_b_index))
            wanted.arcs.push_back({true, arc.start_time_minutes, arc.end_time_minutes});
}

// ----------------------------------------------------------------------------
// Pair search for the K2 figure
// ----------------------------------------------------------------------------
// Groups every candidate arc and confirmed approach by pair, so a pair whose beat phase sweeps
// through several alignments, with a confirmed approach inside one of them, can be picked.
struct PairSearch {
    std::map<std::pair<int, int>, std::vector<std::pair<float, float>>> arcs;
    std::map<std::pair<int, int>, std::vector<std::pair<float, float>>> confirmed;  // (tca, d2)
};

void observe_pair_search(const BlockedBatchView& batch, void* user_data) {
    PairSearch& search = *static_cast<PairSearch*>(user_data);
    auto global_object = [&](int local_index) {
        const int slot = (local_index < batch.block_a_count)
            ? batch.block_a_offset + local_index
            : batch.block_b_offset + (local_index - batch.block_a_count);
        return batch.host_radius_order_to_object[slot];
    };
    auto key = [&](int a, int b) {
        const int ga = global_object(a), gb = global_object(b);
        return std::make_pair(std::min(ga, gb), std::max(ga, gb));
    };
    std::vector<CandidateArc> candidates(batch.candidate_arc_count);
    cudaMemcpy(candidates.data(), batch.device_candidate_arcs,
               candidates.size() * sizeof(CandidateArc), cudaMemcpyDeviceToHost);
    for (const CandidateArc& arc : candidates)
        search.arcs[key(arc.object_a_index, arc.object_b_index)].push_back(
            {arc.start_time_minutes, arc.end_time_minutes});
    std::vector<ConfirmedApproach> confirmed(batch.confirmed_approach_count);
    cudaMemcpy(confirmed.data(), batch.device_confirmed_approaches,
               confirmed.size() * sizeof(ConfirmedApproach), cudaMemcpyDeviceToHost);
    for (const ConfirmedApproach& c : confirmed)
        search.confirmed[key(c.object_a_index, c.object_b_index)].push_back(
            {c.tca_minutes, c.minimum_distance_squared_km2});
}

// ----------------------------------------------------------------------------
// Phase precision
// ----------------------------------------------------------------------------
// Evaluates each object's secular mean anomaly M0 + Mdot*t three ways at the same FP32 time:
// the shipped double-single path, a plain FP32 path (high limbs only, single-limb 2*pi), and an
// FP64 reference formed from the very limbs the double-single path holds. Drag terms are passed
// as zero to all three, so the difference isolates the arithmetic. The error is scaled by the
// effective semi-major axis to an along-track distance.
__global__ void measure_phase_error(
    const K2ScreeningObject* __restrict__ objects,
    const KilometersF* __restrict__ semi_major_axis_km,
    int object_count,
    const float* __restrict__ times_minutes,
    int time_count,
    float* __restrict__ double_single_error_km,
    float* __restrict__ single_error_km) {
    const int object = blockIdx.x * blockDim.x + threadIdx.x;
    if (object >= object_count) return;
    const K2ScreeningObject o = objects[object];
    const double reference_phase = (double)o.initial_mean_anomaly_high_radians + (double)o.initial_mean_anomaly_low_radians;
    const double reference_rate = (double)o.mean_anomaly_rate_high_rad_per_min + (double)o.mean_anomaly_rate_low_rad_per_min;
    const double axis_km = (double)semi_major_axis_km[object];
    for (int sample = 0; sample < time_count; ++sample) {
        const float t = times_minutes[sample];
        double reference = reference_phase + reference_rate * (double)t;
        reference -= TWO_PI * rint(reference * INV_TWO_PI);

        const float double_single = evaluate_reduced_mean_anomaly(
            o.initial_mean_anomaly_high_radians, o.initial_mean_anomaly_low_radians,
            o.mean_anomaly_rate_high_rad_per_min, o.mean_anomaly_rate_low_rad_per_min,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, t);

        float single = __fmaf_rn(o.mean_anomaly_rate_high_rad_per_min, t, o.initial_mean_anomaly_high_radians);
        single -= 6.2831855f * rintf(single * 0.15915494f);

        double ds_difference = (double)double_single - reference;
        ds_difference -= TWO_PI * rint(ds_difference * INV_TWO_PI);
        double single_difference = (double)single - reference;
        single_difference -= TWO_PI * rint(single_difference * INV_TWO_PI);
        double_single_error_km[(size_t)object * time_count + sample] = (float)(fabs(ds_difference) * axis_km);
        single_error_km[(size_t)object * time_count + sample] = (float)(fabs(single_difference) * axis_km);
    }
}

void census_precision(const DeviceDescriptorArrays& descriptors, double horizon_minutes,
                      const std::string& out_dir) {
    const int n = descriptors.n;
    K2ScreeningObject* device_objects = allocate_and_prepare_k2_objects(descriptors, horizon_minutes);
    std::vector<float> times(PRECISION_TIME_SAMPLES);
    for (int sample = 0; sample < PRECISION_TIME_SAMPLES; ++sample)
        times[sample] = (float)(horizon_minutes * sample / (PRECISION_TIME_SAMPLES - 1));
    float *device_times = nullptr, *device_ds = nullptr, *device_single = nullptr;
    const size_t values = (size_t)n * PRECISION_TIME_SAMPLES;
    cudaMalloc(&device_times, times.size() * sizeof(float));
    cudaMalloc(&device_ds, values * sizeof(float));
    cudaMalloc(&device_single, values * sizeof(float));
    cudaMemcpy(device_times, times.data(), times.size() * sizeof(float), cudaMemcpyHostToDevice);
    measure_phase_error<<<(n + 127) / 128, 128>>>(
        device_objects, descriptors.effective_semi_major_axis_km, n,
        device_times, PRECISION_TIME_SAMPLES, device_ds, device_single);
    cudaDeviceSynchronize();
    std::vector<float> ds(values), single(values);
    cudaMemcpy(ds.data(), device_ds, values * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(single.data(), device_single, values * sizeof(float), cudaMemcpyDeviceToHost);
    // The four limbs per object, so the arithmetic can be replayed off the device.
    std::vector<K2ScreeningObject> host_objects(n);
    cudaMemcpy(host_objects.data(), device_objects, n * sizeof(K2ScreeningObject), cudaMemcpyDeviceToHost);
    std::vector<float> limbs(4 * (size_t)n);
    for (int object = 0; object < n; ++object) {
        limbs[4 * (size_t)object + 0] = host_objects[object].initial_mean_anomaly_high_radians;
        limbs[4 * (size_t)object + 1] = host_objects[object].initial_mean_anomaly_low_radians;
        limbs[4 * (size_t)object + 2] = host_objects[object].mean_anomaly_rate_high_rad_per_min;
        limbs[4 * (size_t)object + 3] = host_objects[object].mean_anomaly_rate_low_rad_per_min;
    }
    cudaFree(device_times);
    cudaFree(device_ds);
    cudaFree(device_single);
    cudaFree(device_objects);

    FILE* file = fopen((out_dir + "/precision.bin").c_str(), "wb");
    const int32_t header[2] = {n, PRECISION_TIME_SAMPLES};
    fwrite(header, sizeof(int32_t), 2, file);
    fwrite(times.data(), sizeof(float), times.size(), file);
    fwrite(ds.data(), sizeof(float), values, file);
    fwrite(single.data(), sizeof(float), values, file);
    fwrite(limbs.data(), sizeof(float), limbs.size(), file);
    fclose(file);
    printf("[precision] %d objects x %d times\n", n, PRECISION_TIME_SAMPLES);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        printf("usage: implementation_census CATALOGUE HORIZON_MIN RHO_KM OVERLAY_BLOCK OUT_DIR\n");
        return 1;
    }
    const char* catalogue_path = argv[1];
    const double horizon_minutes = atof(argv[2]);
    const double screening_radius_km = atof(argv[3]);
    const int overlay_block_size = atoi(argv[4]);
    const std::string out_dir = argv[5];

    cudaFree(0);
    char* catalogue_data = read_catalogue(catalogue_path);
    if (!catalogue_data) {
        printf("cannot read %s\n", catalogue_path);
        return 1;
    }
    // The verifier's configuration, so the descriptors are the ones every measurement uses.
    K0Config config;
    config.screening_radius_km = screening_radius_km;
    config.horizon_minutes = horizon_minutes;
    config.harmonic_tolerance_km = 5.0;
    config.eccentricity_route_threshold = 0.5;
    config.residual_route_threshold_km = 25.0;
    config.sgp4_model_allowance_km = 1.0;
    config.common_epoch_julian_date = 0.0;
    void* k0_handle = k0_run_ex(catalogue_data, 0, &config);
    cudaDeviceSynchronize();
    free(catalogue_data);
    if (!k0_handle) {
        printf("K0 failed\n");
        return 1;
    }
    k0_materialize_host_desc(k0_handle);
    K0Result* k0_result = (K0Result*)k0_handle;
    printf("[k0] %d near-earth objects, %zu routed\n", k0_result->device_descriptors.n,
           k0_result->routed_norad_catalogue_ids.size());

    // Pair search: list every pair's candidate arcs, to be intersected with the oracle's truth
    // pairs when picking a pair for the K2 figure.
    if (argc > 6 && std::string(argv[6]) == "pairsearch") {
        const std::vector<int>& ids = k0_result->host_descriptors.norad_catalogue_ids;
        PairSearch search;
        BlockedScheduleStats statistics{};
        BlockedScheduleContext* schedule = create_blocked_schedule(
            k0_result->device_descriptors, horizon_minutes, screening_radius_km, 0, false, statistics);
        run_blocked_schedule(schedule, false, observe_pair_search, &search, statistics);
        destroy_blocked_schedule(schedule);
        FILE* file = fopen((out_dir + "/pairsearch.txt").c_str(), "w");
        int listed = 0;
        for (const auto& entry : search.arcs) {
            const auto& arcs = entry.second;
            double covered = 0.0;
            for (const auto& arc : arcs) covered += arc.second - arc.first;
            // K3's own minimum is not a selection criterion: its sinusoid can report a negative
            // squared distance for a pair that never comes close. Ground truth selects instead.
            fprintf(file, "%d %d arcs %zu covered %.1f |", ids[entry.first.first],
                    ids[entry.first.second], arcs.size(), covered);
            for (const auto& arc : arcs) fprintf(file, " [%.1f, %.1f]", arc.first, arc.second);
            fprintf(file, "\n");
            ++listed;
        }
        fclose(file);
        k0_free(k0_handle);
        printf("[pairsearch] %d pairs listed in %s/pairsearch.txt\n", listed, out_dir.c_str());
        return 0;
    }

    // Pair mode: write the two objects' shipped K2 records, the exact state every pair stage
    // evaluates, for the Approach figures.  implementation_census CAT H RHO 0 OUT pair A B
    if (argc > 8 && std::string(argv[6]) == "pair") {
        const int norad[2] = {atoi(argv[7]), atoi(argv[8])};
        const std::vector<int>& ids = k0_result->host_descriptors.norad_catalogue_ids;
        K2ScreeningObject* device_objects =
            allocate_and_prepare_k2_objects(k0_result->device_descriptors, horizon_minutes);
        FILE* file = fopen((out_dir + "/pair.txt").c_str(), "w");
        fprintf(file, "horizon_min %.6f\nrho_km %.6f\n", horizon_minutes, screening_radius_km);
        for (int side = 0; side < 2; ++side) {
            const auto found = std::find(ids.begin(), ids.end(), norad[side]);
            if (found == ids.end()) {
                printf("NORAD %d is not a near-earth object of this catalogue\n", norad[side]);
                return 1;
            }
            const int index = (int)(found - ids.begin());
            K2ScreeningObject o;
            cudaMemcpy(&o, device_objects + index, sizeof(o), cudaMemcpyDeviceToHost);
            fprintf(file, "object %d index %d\n", norad[side], index);
            for (int anchor = 0; anchor < 3; ++anchor) {
                fprintf(file, "anchor %d", anchor);
                for (int c = 0; c < 3; ++c) fprintf(file, " %.9g", o.anchor_offset_vector_km[anchor][c]);
                for (int c = 0; c < 3; ++c) fprintf(file, " %.9g", o.anchor_cosine_vector_km[anchor][c]);
                for (int c = 0; c < 3; ++c) fprintf(file, " %.9g", o.anchor_sine_vector_km[anchor][c]);
                fprintf(file, "\n");
            }
            fprintf(file, "phase %.9g %.9g %.9g %.9g\n", o.initial_mean_anomaly_high_radians,
                    o.initial_mean_anomaly_low_radians, o.mean_anomaly_rate_high_rad_per_min,
                    o.mean_anomaly_rate_low_rad_per_min);
            fprintf(file, "drag %.9g %.9g %.9g %.9g\n", o.half_mean_anomaly_acceleration_rad_per_min2,
                    o.cubic_phase_coefficient_rad_per_min3, o.quartic_phase_coefficient_rad_per_min4,
                    o.quintic_phase_coefficient_rad_per_min5);
            fprintf(file, "margins %.9g %.9g\n", o.screening_residual_radius_km,
                    o.higher_harmonic_margin_km);
            fprintf(file, "perifocal %.9g %.9g\n", o.perifocal_offset_x_km, o.perifocal_offset_y_km);
            fprintf(file, "rates %.9g %.9g\n", o.argument_of_perigee_rate_rad_per_min,
                    o.nodal_precession_rate_rad_per_min);
            fprintf(file, "energy %.9g %.9g %.9g\n", o.fundamental_harmonic_energy_km2,
                    o.orbit_average_position_norm_squared_km2,
                    o.double_mean_anomaly_self_harmonic_amplitude_km2);
            // K3's own residual, the delta_3 of the confirmation threshold.
            float k3_residual_km = 0.0f;
            cudaMemcpy(&k3_residual_km, k0_result->device_descriptors.k3_residual_radius_km + index,
                       sizeof(float), cudaMemcpyDeviceToHost);
            fprintf(file, "k3residual %.9g\n", k3_residual_km);
        }
        fclose(file);
        cudaFree(device_objects);

        // The arcs the shipped K2 emits for this pair, candidate and persistent, from a
        // whole-catalogue pass.
        PairArcs pair_arcs;
        for (int side = 0; side < 2; ++side)
            pair_arcs.objects[side] = (int)(std::find(ids.begin(), ids.end(), norad[side]) - ids.begin());
        BlockedScheduleStats statistics{};
        BlockedScheduleContext* schedule = create_blocked_schedule(
            k0_result->device_descriptors, horizon_minutes, screening_radius_km, 0, false, statistics);
        run_blocked_schedule(schedule, false, observe_pair_arcs, &pair_arcs, statistics);
        destroy_blocked_schedule(schedule);
        FILE* arcs = fopen((out_dir + "/pair_arcs.txt").c_str(), "w");
        for (const auto& arc : pair_arcs.arcs)
            fprintf(arcs, "%s %.6f %.6f\n", arc.persistent ? "persistent" : "candidate",
                    arc.start_minutes, arc.end_minutes);
        fclose(arcs);
        k0_free(k0_handle);
        printf("[pair] wrote %s/pair.txt and %zu arcs\n", out_dir.c_str(), pair_arcs.arcs.size());
        return 0;
    }

    // A negative overlay size asks the scheduler for the block size it would pick on this device,
    // the geometry run_blocked_schedule actually uses when no size is requested.
    int block_size = overlay_block_size;
    if (block_size < 0) {
        BlockedScheduleStats statistics{};
        BlockedScheduleContext* schedule = create_blocked_schedule(
            k0_result->device_descriptors, horizon_minutes, screening_radius_km, -1, false, statistics);
        block_size = schedule ? statistics.objects_per_block : 0;
        destroy_blocked_schedule(schedule);
        printf("[schedule] adaptive block size %d objects\n", block_size);
    }
    census_k1(k0_result->device_descriptors, screening_radius_km, block_size, out_dir);
    // K1 only: the traversal map at catalogue sizes where one whole-catalogue block would not fit.
    if (argc > 6 && std::string(argv[6]) == "k1") {
        k0_free(k0_handle);
        return 0;
    }
    census_precision(k0_result->device_descriptors, horizon_minutes, out_dir);
    census_arcs(k0_result->device_descriptors, k0_result->host_descriptors,
                horizon_minutes, screening_radius_km, overlay_block_size < 0 ? -1 : 0, out_dir);
    k0_free(k0_handle);
    return 0;
}
