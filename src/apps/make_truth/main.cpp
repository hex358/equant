// ============================================================================
// Multi-Horizon Ground-Truth Conjunction Generator
// ============================================================================

// SGP4 samples the catalogue on a fixed time grid. A GPU spatial oracle finds
// encounters, and each output stores pairs first observed in its horizon interval.
//
// Usage: make_truth <catalogue.bin> <step_s> <radius_km> <count>
//                   [<horizon_min> <truth.bin> ...]
#define NOMINMAX
#include "../../screening/ingest/catalogue.h"
#include "../../screening/ingest/sgp4_adapter.h"
#include "../../screening/types/oracle_api.h"
#include "../../screening/types/truth_format.h"
#include "truth_writer.h"
#include "truth_generation.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using screening::OracleGridStream;
using namespace truth;

namespace {

#if defined(_WIN32)
using OracleLibrary = HMODULE;
OracleLibrary open_oracle_library() {
    OracleLibrary library = LoadLibraryA("bin\\oracle.dll");
    return library ? library : LoadLibraryA("oracle.dll");
}
void* find_oracle_symbol(OracleLibrary library) {
    return reinterpret_cast<void*>(GetProcAddress(
        library, screening::ORACLE_GRID_STREAM_SYMBOL));
}
void close_oracle_library(OracleLibrary library) { FreeLibrary(library); }
#else
using OracleLibrary = void*;
OracleLibrary open_oracle_library() {
    OracleLibrary library = dlopen("./bin/oracle.so", RTLD_NOW);
    return library ? library : dlopen("./oracle.so", RTLD_NOW);
}
void* find_oracle_symbol(OracleLibrary library) {
    return dlsym(library, screening::ORACLE_GRID_STREAM_SYMBOL);
}
void close_oracle_library(OracleLibrary library) { dlclose(library); }
#endif

struct Target {
    double horizon_minutes = 0.0;
    int horizon_step = 0;
    std::string output_path;
    screening::TruthFileHeader header{};
};

#pragma pack(push, 1)
struct CheckpointHeader {
    char magic[8];
    uint32_t version;
    uint32_t reserved;
    uint64_t catalogue_signature;
    uint64_t catalogue_object_count;
    int64_t completed_step;
    uint64_t run_count;
    double step_seconds;
    double maximum_horizon_minutes;
    float screening_radius_km;
    float reserved_float;
};
#pragma pack(pop)

constexpr char CHECKPOINT_MAGIC[8] = {'E', 'Q', 'T', 'C', 'K', 'P', 'T', '1'};
constexpr uint32_t CHECKPOINT_VERSION = 1;

std::chrono::seconds checkpoint_interval() {
    const char* value = std::getenv("TRUTH_CHECKPOINT_SECONDS");
    if (!value) return std::chrono::minutes(2);
    const long seconds = std::strtol(value, nullptr, 10);
    return std::chrono::seconds(std::max(1L, seconds));
}

bool replace_file(const std::string& source, const std::string& destination) {
#if defined(_WIN32)
    return MoveFileExA(source.c_str(), destination.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(source.c_str(), destination.c_str()) == 0;
#endif
}

bool read_truth_header(const std::string& path, screening::TruthFileHeader& header) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) return false;
    const bool read = std::fread(&header, sizeof(header), 1, file) == 1;
    std::fclose(file);
    std::error_code error;
    const uintmax_t length = std::filesystem::file_size(path, error);
    return read
        && screening::truth_header_is_valid(header)
        && !error
        && static_cast<uint64_t>(length)
            == sizeof(header) + header.pair_count * sizeof(screening::TruthPairRecord);
}

bool compatible_truth(const screening::TruthFileHeader& header, uint64_t signature,
                      uint64_t object_count, double step_seconds,
                      float screening_radius_km, double maximum_horizon) {
    return header.catalogue_signature == signature
        && header.catalogue_object_count == object_count
        && header.sampling_step_seconds == step_seconds
        && header.screening_radius_km == screening_radius_km
        && header.horizon_minutes < maximum_horizon;
}

std::vector<std::pair<double, std::string>> find_prior_shards(
                              const std::vector<Target>& targets, uint64_t signature,
                              uint64_t object_count, double step_seconds,
                              float screening_radius_km) {
    namespace fs = std::filesystem;
    std::vector<std::pair<double, std::string>> shards;
    const double maximum_horizon = targets.back().horizon_minutes;
    std::error_code error;
    const fs::path directory = fs::path(targets.front().output_path).parent_path();
    for (const fs::directory_entry& entry : fs::directory_iterator(directory, error)) {
        if (error || !entry.is_regular_file(error) || entry.path().extension() != ".truthdelta") {
            continue;
        }
        screening::TruthFileHeader header{};
        const std::string candidate = entry.path().string();
        if (!read_truth_header(candidate, header)
            || !compatible_truth(header, signature, object_count, step_seconds,
                                 screening_radius_km, maximum_horizon)) {
            continue;
        }
        shards.emplace_back(header.horizon_minutes, candidate);
    }
    std::sort(shards.begin(), shards.end());
    return shards;
}

bool save_checkpoint(const std::string& path, const CheckpointHeader& header) {
    const std::string partial = path + ".partial";
    FILE* file = std::fopen(partial.c_str(), "wb");
    if (!file) return false;
    const bool written = std::fwrite(&header, sizeof(header), 1, file) == 1
                      && std::fflush(file) == 0;
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed || !replace_file(partial, path)) {
        std::remove(partial.c_str());
        return false;
    }
    return true;
}

bool load_checkpoint(const std::string& path, const CheckpointHeader& expected,
                     const TruthAccumulator& accumulator, CheckpointHeader& loaded,
                     std::vector<std::string>& runs) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) return false;
    const bool read = std::fread(&loaded, sizeof(loaded), 1, file) == 1;
    std::fclose(file);
    if (!read || std::memcmp(loaded.magic, CHECKPOINT_MAGIC, sizeof(CHECKPOINT_MAGIC)) != 0
        || loaded.version != CHECKPOINT_VERSION
        || loaded.catalogue_signature != expected.catalogue_signature
        || loaded.catalogue_object_count != expected.catalogue_object_count
        || loaded.step_seconds != expected.step_seconds
        || loaded.maximum_horizon_minutes != expected.maximum_horizon_minutes
        || loaded.screening_radius_km != expected.screening_radius_km
        || loaded.completed_step < 0) {
        return false;
    }
    for (uint64_t index = 0; index < loaded.run_count; ++index) {
        const std::string run = accumulator.run_path(static_cast<std::size_t>(index));
        std::error_code error;
        const uintmax_t size = std::filesystem::file_size(run, error);
        if (error || size == 0 || size % sizeof(uint64_t) != 0) return false;
        runs.push_back(run);
    }
    return true;
}

class ProgressReporter {
public:
    ProgressReporter(std::string catalogue, int start_step, int total_step,
                     double step_seconds, const TruthAccumulator& accumulator)
        : catalogue_(std::move(catalogue)), start_step_(start_step), total_step_(total_step),
          step_seconds_(step_seconds), accumulator_(accumulator),
          started_(std::chrono::steady_clock::now()), worker_([this]() { loop(); }) {}

    ~ProgressReporter() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) return;
            stopped_ = true;
        }
        wake_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    void set_stage(int stage) { stage_.store(stage, std::memory_order_relaxed); }
    void set_completed_step(int step) { completed_step_.store(step, std::memory_order_relaxed); }
    void add_propagation_us(uint64_t value) { propagation_us_.fetch_add(value); }
    void add_oracle_us(uint64_t value) { oracle_us_.fetch_add(value); }
    void add_long_segments(uint64_t value) { long_segments_.fetch_add(value); }
    void add_retries(uint64_t value) { retries_.fetch_add(value); }
    std::atomic<uint64_t>& merge_keys() { return merge_keys_; }

    void print() const {
        const auto elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started_).count();
        const int completed = completed_step_.load(std::memory_order_relaxed);
        const int covered = std::max(0, completed - start_step_);
        const int remaining = std::max(0, total_step_ - completed);
        const double percent = total_step_ > start_step_
            ? 100.0 * covered / (total_step_ - start_step_) : 100.0;
        const double eta = covered > 0 ? elapsed * remaining / covered : 0.0;
        const double minutes = completed * step_seconds_ / 60.0;
        const double maximum_minutes = total_step_ * step_seconds_ / 60.0;
        std::fprintf(stderr,
            "[truth] %s %.1f/%.1f min %.1f%% stage=%s elapsed=%.0fs eta=%.0fs "
            "events=%llu runs=%zu long=%llu retries=%llu "
            "propagate=%.1fs oracle=%.1fs sort=%.1fs run_io=%.1fs merge=%.1fs merge_keys=%llu\n",
            catalogue_.c_str(), minutes, maximum_minutes, percent,
            stage_name(stage_.load(std::memory_order_relaxed)), elapsed, eta,
            static_cast<unsigned long long>(accumulator_.event_count()), accumulator_.run_count(),
            static_cast<unsigned long long>(long_segments_.load()),
            static_cast<unsigned long long>(retries_.load()),
            propagation_us_.load() / 1e6, oracle_us_.load() / 1e6,
            accumulator_.sort_microseconds() / 1e6,
            accumulator_.run_io_microseconds() / 1e6,
            accumulator_.merge_microseconds() / 1e6,
            static_cast<unsigned long long>(merge_keys_.load()));
        std::fflush(stderr);
    }

private:
    static const char* stage_name(int stage) {
        switch (stage) {
            case 1: return "propagate";
            case 2: return "oracle";
            case 3: return "checkpoint";
            case 4: return "merge";
            case 5: return "validate";
            default: return "initialise";
        }
    }

    void loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!wake_.wait_for(lock, std::chrono::seconds(30), [this]() { return stopped_; })) {
            lock.unlock();
            print();
            lock.lock();
        }
    }

    std::string catalogue_;
    int start_step_ = 0;
    int total_step_ = 0;
    double step_seconds_ = 0.0;
    const TruthAccumulator& accumulator_;
    std::chrono::steady_clock::time_point started_;
    std::atomic<int> stage_{0};
    std::atomic<int> completed_step_{0};
    std::atomic<uint64_t> propagation_us_{0};
    std::atomic<uint64_t> oracle_us_{0};
    std::atomic<uint64_t> long_segments_{0};
    std::atomic<uint64_t> retries_{0};
    std::atomic<uint64_t> merge_keys_{0};
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    bool stopped_ = false;
    std::thread worker_;
};

uint64_t elapsed_microseconds(std::chrono::steady_clock::time_point start) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count());
}

struct Tile {
    int first_step = 0;
    int segment_count = 0;
};

Tile next_tile(int first_step, int total_step, const std::vector<Target>& targets) {
    int boundary = total_step;
    for (const Target& target : targets) {
        if (target.horizon_step > first_step) {
            boundary = target.horizon_step;
            break;
        }
    }
    return {first_step, std::min({kTruthTimeTileSteps, total_step - first_step,
                                  boundary - first_step})};
}

}  // namespace

int main(int argument_count, char** arguments) {
    if (argument_count == 5 && std::strcmp(arguments[1], "--difference") == 0) {
        return truth::write_truth_difference(arguments[2], arguments[3], arguments[4]) ? 0 : 1;
    }
    if (argument_count < 5) {
        std::fprintf(stderr,
                     "usage: make_truth <catalogue.bin> <step_s> <radius_km> <count> [<horizon_min> <truth.bin> ...]\n");
        return 1;
    }
    const char* catalogue_path = arguments[1];
    const double step_seconds = std::atof(arguments[2]);
    const float screening_radius_km = static_cast<float>(std::atof(arguments[3]));
    const int target_count = std::atoi(arguments[4]);
    if (target_count <= 0 || argument_count != 5 + target_count * 2) {
        std::fprintf(stderr, "invalid number of targets\n");
        return 1;
    }
    if (!(step_seconds > 0.0) || !(screening_radius_km > 0.0f)) {
        std::fprintf(stderr, "step and radius must be positive\n");
        return 1;
    }

    CatalogueBuffer catalogue_data = read_catalogue_file(catalogue_path);
    if (!catalogue_data.bytes) {
        std::fprintf(stderr, "cannot read %s\n", catalogue_path);
        return 1;
    }
    BinaryCatalogueView binary_catalogue;
    if (!detect_binary_catalogue(catalogue_data.bytes, 0, binary_catalogue)) {
        std::fprintf(stderr, "make_truth requires a packed binary catalogue\n");
        std::free(catalogue_data.bytes);
        return 1;
    }
    const int catalogue_object_count = binary_catalogue.object_count;
    const uint64_t signature = catalogue_signature(
        binary_catalogue.records, binary_catalogue.object_count);
    if (catalogue_object_count <= 1) {
        std::fprintf(stderr, "catalogue holds %d objects\n", catalogue_object_count);
        std::free(catalogue_data.bytes);
        return 1;
    }

    std::vector<elsetrec> satrecs;
    std::vector<double> epoch_offsets_minutes;
    std::vector<uint32_t> norad_ids;
    satrecs.reserve(static_cast<size_t>(catalogue_object_count));
    epoch_offsets_minutes.reserve(static_cast<size_t>(catalogue_object_count));
    norad_ids.reserve(static_cast<size_t>(catalogue_object_count));
    double common_epoch_julian_date = binary_catalogue.common_epoch_julian_date_from_header;
    if (!(common_epoch_julian_date > 0.0)) {
        for (int index = 0; index < catalogue_object_count; ++index) {
            const TleInput input = binary_record_to_tle_input(binary_catalogue.records[index]);
            if (input.is_valid) {
                common_epoch_julian_date = std::max(
                    common_epoch_julian_date,
                    input.epoch_julian_date + input.epoch_julian_fraction);
            }
        }
    }
    for (int index = 0; index < catalogue_object_count; ++index) {
        const TleInput input = binary_record_to_tle_input(binary_catalogue.records[index]);
        elsetrec satrec{};
        screening::RawInit initialization{};
        if (!input.is_valid || initialize_satrec_from_tle(input, satrec, initialization) != 0) continue;
        satrecs.push_back(satrec);
        epoch_offsets_minutes.push_back(
            (common_epoch_julian_date - (satrec.jdsatepoch + satrec.jdsatepochF)) * 1440.0);
        norad_ids.push_back(static_cast<uint32_t>(input.norad_catalogue_id));
    }
    std::free(catalogue_data.bytes);
    if (satrecs.size() <= 1) {
        std::fprintf(stderr, "no usable catalogue objects\n");
        return 1;
    }

    std::vector<Target> targets;
    targets.reserve(target_count);
    for (int index = 0; index < target_count; ++index) {
        Target target;
        target.horizon_minutes = std::atof(arguments[5 + index * 2]);
        target.output_path = arguments[6 + index * 2];
        if (!(target.horizon_minutes > 0.0) || target.output_path.empty()) {
            std::fprintf(stderr, "invalid truth target\n");
            return 1;
        }
        target.horizon_step = static_cast<int>(
            std::llround(target.horizon_minutes * 60.0 / step_seconds));
        std::memcpy(target.header.magic, screening::TRUTH_MAGIC, sizeof(target.header.magic));
        target.header.version = screening::TRUTH_FORMAT_VERSION;
        target.header.record_type = screening::TRUTH_PAIR_NORAD_IDS;
        target.header.catalogue_signature = signature;
        target.header.catalogue_object_count = static_cast<uint64_t>(catalogue_object_count);
        target.header.horizon_minutes = target.horizon_minutes;
        target.header.sampling_step_seconds = step_seconds;
        target.header.screening_radius_km = screening_radius_km;
        target.header.common_epoch_julian_date = common_epoch_julian_date;
        targets.push_back(std::move(target));
    }
    std::sort(targets.begin(), targets.end(), [](const Target& left, const Target& right) {
        return left.horizon_minutes < right.horizon_minutes;
    });
    for (std::size_t index = 1; index < targets.size(); ++index) {
        if (targets[index - 1].horizon_step >= targets[index].horizon_step) {
            std::fprintf(stderr, "truth horizons must be distinct\n");
            return 1;
        }
    }

    const int total_step = targets.back().horizon_step;
    const std::string work_path = targets.back().output_path + ".work";
    const std::string checkpoint_path = work_path + ".checkpoint";
    TruthAccumulator accumulator(work_path);

    const bool prefix_enabled = std::getenv("TRUTH_DISABLE_PREFIX") == nullptr;
    const auto prior_shards = prefix_enabled
        ? find_prior_shards(targets, signature,
                            static_cast<uint64_t>(catalogue_object_count), step_seconds,
                            screening_radius_km)
        : std::vector<std::pair<double, std::string>>{};
    const double prefix_horizon = prior_shards.empty() ? 0.0 : prior_shards.back().first;
    int first_step = static_cast<int>(std::llround(prefix_horizon * 60.0 / step_seconds));
    for (const auto& shard : prior_shards) accumulator.add_prior_shard(shard.second);

    CheckpointHeader checkpoint{};
    std::memcpy(checkpoint.magic, CHECKPOINT_MAGIC, sizeof(checkpoint.magic));
    checkpoint.version = CHECKPOINT_VERSION;
    checkpoint.catalogue_signature = signature;
    checkpoint.catalogue_object_count = static_cast<uint64_t>(catalogue_object_count);
    checkpoint.step_seconds = step_seconds;
    checkpoint.maximum_horizon_minutes = targets.back().horizon_minutes;
    checkpoint.screening_radius_km = screening_radius_km;
    CheckpointHeader loaded{};
    std::vector<std::string> resumed_runs;
    if (load_checkpoint(checkpoint_path, checkpoint, accumulator, loaded, resumed_runs)) {
        if (loaded.completed_step > total_step) {
            std::fprintf(stderr, "checkpoint extends beyond requested horizon\n");
            return 1;
        }
        accumulator.adopt_runs(std::move(resumed_runs));
        first_step = std::max(first_step, static_cast<int>(loaded.completed_step));
        std::fprintf(stderr, "[truth] resume step=%d runs=%llu\n", first_step,
                     static_cast<unsigned long long>(loaded.run_count));
    } else if (std::filesystem::exists(checkpoint_path)) {
        std::fprintf(stderr, "incompatible or damaged truth checkpoint: %s\n",
                     checkpoint_path.c_str());
        return 1;
    }
    if (!prior_shards.empty()) {
        std::fprintf(stderr, "[truth] prior_shards=%zu horizon=%.1f min\n",
                     prior_shards.size(), prefix_horizon);
    }

    for (const Target& target : targets) {
        if (target.horizon_step <= first_step) {
            screening::TruthFileHeader existing{};
            if (!read_truth_header(target.output_path, existing)
                || existing.catalogue_signature != signature
                || existing.horizon_minutes != target.horizon_minutes) {
                std::fprintf(stderr, "checkpoint passed missing target %.1f min\n",
                             target.horizon_minutes);
                return 1;
            }
        }
    }

    OracleLibrary oracle_library = open_oracle_library();
    if (!oracle_library) {
        std::fprintf(stderr, "cannot load the truth oracle library\n");
        return 1;
    }
    const auto run_oracle = reinterpret_cast<OracleGridStream>(
        find_oracle_symbol(oracle_library));
    if (!run_oracle) {
        std::fprintf(stderr, "truth oracle has no grid-stream entry point\n");
        close_oracle_library(oracle_library);
        return 1;
    }

    TruthSinkContext sink_context{&accumulator, &norad_ids};
    TilePropagator propagator(satrecs, epoch_offsets_minutes, step_seconds);
    const int object_count = static_cast<int>(satrecs.size());
    std::vector<float> position_buffers[2];
    for (auto& positions : position_buffers) {
        positions.resize(static_cast<size_t>(kTruthTimeTileSteps + 1) * object_count * 3);
    }

    ProgressReporter progress(
        std::filesystem::path(catalogue_path).stem().string(), first_step, total_step,
        step_seconds, accumulator);
    progress.set_completed_step(first_step);
    progress.print();
    auto last_checkpoint = std::chrono::steady_clock::now();
    int current_buffer = 0;
    Tile current = next_tile(first_step, total_step, targets);
    if (current.segment_count > 0) {
        progress.set_stage(1);
        auto started = std::chrono::steady_clock::now();
        propagator.propagate(current.first_step, current.segment_count + 1,
                             position_buffers[current_buffer]);
        progress.add_propagation_us(elapsed_microseconds(started));
    }

    while (current.segment_count > 0) {
        const int completed_step = current.first_step + current.segment_count;
        const Tile following = next_tile(completed_step, total_step, targets);
        const int following_buffer = 1 - current_buffer;
        std::future<uint64_t> propagation;
        if (following.segment_count > 0) {
            propagation = std::async(std::launch::async, [&propagator, &position_buffers,
                                                          following, following_buffer]() {
                auto started = std::chrono::steady_clock::now();
                propagator.propagate(following.first_step, following.segment_count + 1,
                                     position_buffers[following_buffer]);
                return elapsed_microseconds(started);
            });
        }

        progress.set_stage(2);
        auto oracle_started = std::chrono::steady_clock::now();
        screening::OracleGridStreamStats oracle_stats{};
        const int oracle_status = run_oracle(
            position_buffers[current_buffer].data(), object_count, current.segment_count + 1,
            screening_radius_km, receive_oracle_pairs, &sink_context, &oracle_stats);
        progress.add_oracle_us(elapsed_microseconds(oracle_started));
        progress.add_long_segments(oracle_stats.long_segment_count);
        progress.add_retries(oracle_stats.output_retry_count);
        if (following.segment_count > 0) {
            progress.add_propagation_us(propagation.get());
        }
        if (oracle_status != 0) {
            std::fprintf(stderr, "oracle failed at step %d\n", current.first_step);
            close_oracle_library(oracle_library);
            return 1;
        }
        progress.set_completed_step(completed_step);

        for (const Target& target : targets) {
            if (target.horizon_step != completed_step) continue;
            progress.set_stage(4);
            progress.merge_keys().store(0);
            if (!accumulator.snapshot(target.output_path, target.header,
                                      &progress.merge_keys())) {
                std::fprintf(stderr, "cannot finish truth output %s\n",
                             target.output_path.c_str());
                close_oracle_library(oracle_library);
                return 1;
            }
            std::fprintf(stderr, "[truth] snapshot horizon=%.1f path=%s\n",
                         target.horizon_minutes, target.output_path.c_str());
            std::fflush(stderr);
            if (completed_step < total_step) {
                checkpoint.completed_step = completed_step;
                checkpoint.run_count = accumulator.run_count();
                if (!save_checkpoint(checkpoint_path, checkpoint)) {
                    std::fprintf(stderr, "cannot write truth checkpoint\n");
                    close_oracle_library(oracle_library);
                    return 1;
                }
                last_checkpoint = std::chrono::steady_clock::now();
            }
        }

        const auto now = std::chrono::steady_clock::now();
        if (now - last_checkpoint >= checkpoint_interval() && completed_step < total_step) {
            progress.set_stage(3);
            if (!accumulator.flush_run()) {
                std::fprintf(stderr, "cannot flush truth checkpoint\n");
                close_oracle_library(oracle_library);
                return 1;
            }
            checkpoint.completed_step = completed_step;
            checkpoint.run_count = accumulator.run_count();
            if (!save_checkpoint(checkpoint_path, checkpoint)) {
                std::fprintf(stderr, "cannot write truth checkpoint\n");
                close_oracle_library(oracle_library);
                return 1;
            }
            last_checkpoint = now;
        }

        current = following;
        current_buffer = following_buffer;
    }

    close_oracle_library(oracle_library);
    progress.set_stage(5);
    for (const Target& target : targets) {
        screening::TruthFileHeader header{};
        if (!read_truth_header(target.output_path, header)
            || header.catalogue_signature != signature
            || header.catalogue_object_count != static_cast<uint64_t>(catalogue_object_count)
            || header.horizon_minutes != target.horizon_minutes
            || header.sampling_step_seconds != step_seconds
            || header.screening_radius_km != screening_radius_km) {
            std::fprintf(stderr, "invalid truth output %s\n", target.output_path.c_str());
            return 1;
        }
    }
    accumulator.remove_runs();
    std::remove(checkpoint_path.c_str());
    progress.set_completed_step(total_step);
    progress.print();
    progress.stop();
    std::printf("truth generated for %d targets\n", target_count);
    return 0;
}
