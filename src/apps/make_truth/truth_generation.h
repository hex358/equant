// ============================================================================
// Truth Generation Support
// ============================================================================

#pragma once

#include "../../screening/ingest/catalogue.h"
#include "../../screening/ingest/sgp4_adapter.h"
#include "truth_writer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace truth {

constexpr int kTruthTimeTileSteps = 8;
constexpr int kMaximumPropagationWorkers = 32;
struct CatalogueBuffer {
    char* bytes = nullptr;
};

// Loads a catalogue and appends the padding required by the shared format detector.
CatalogueBuffer read_catalogue_file(const char* path) {
    FILE* file = std::fopen(path, "rb");
    if (!file) return {};
    if (std::fseek(file, 0, SEEK_END) != 0) {
        std::fclose(file);
        return {};
    }
    const long file_size = std::ftell(file);
    if (file_size < 0 || std::fseek(file, 0, SEEK_SET) != 0) {
        std::fclose(file);
        return {};
    }
    char* bytes = static_cast<char*>(std::malloc(static_cast<size_t>(file_size) + 64));
    if (!bytes) {
        std::fclose(file);
        return {};
    }
    const size_t size = std::fread(bytes, 1, static_cast<size_t>(file_size), file);
    std::fclose(file);
    std::memset(bytes + size, 0, 64);
    return {bytes};
}

// Hashes the packed records so the verifier can reject truth from another catalogue.
uint64_t catalogue_signature(const PackedTleRecord* records, int object_count) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(records);
    const size_t byte_count = static_cast<size_t>(object_count) * sizeof(PackedTleRecord);
    uint64_t hash = 1469598103934665603ull;
    for (size_t index = 0; index < byte_count; ++index) {
        hash ^= bytes[index];
        hash *= 1099511628211ull;
    }
    return hash;
}

struct TruthSinkContext {
    truth::TruthAccumulator* accumulator = nullptr;
    const std::vector<uint32_t>* norad_ids = nullptr;
};

// Converts tile-local oracle indices to stable catalogue identifiers as pairs are emitted.
void receive_oracle_pairs(const int* pairs, int pair_count, void* opaque_context) {
    auto& context = *static_cast<TruthSinkContext*>(opaque_context);
    for (int pair_index = 0; pair_index < pair_count; ++pair_index) {
        const int local_a = pairs[pair_index * 2];
        const int local_b = pairs[pair_index * 2 + 1];
        if (local_a < 0 || local_b < 0
            || local_a >= static_cast<int>(context.norad_ids->size())
            || local_b >= static_cast<int>(context.norad_ids->size())) {
            continue;
        }
        context.accumulator->add_pair(
            (*context.norad_ids)[local_a], (*context.norad_ids)[local_b]);
    }
}

class TilePropagator {
public:
    TilePropagator(const std::vector<elsetrec>& initial_satrec,
                   const std::vector<double>& epoch_offsets_minutes,
                   double step_seconds)
        : initial_satrec_(initial_satrec), epoch_offsets_minutes_(epoch_offsets_minutes),
          step_seconds_(step_seconds), object_count_(static_cast<int>(initial_satrec.size())),
          worker_count_(std::clamp(static_cast<int>(std::thread::hardware_concurrency()),
                                   1, kMaximumPropagationWorkers)) {
        for (int worker_index = 0; worker_index < worker_count_; ++worker_index) {
            workers_.emplace_back([this, worker_index]() { worker_loop(worker_index); });
        }
    }

    ~TilePropagator() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_ready_.notify_all();
        for (std::thread& worker : workers_) worker.join();
    }

    void propagate(int first_step, int tile_step_count, std::vector<float>& positions) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            first_step_ = first_step;
            tile_step_count_ = tile_step_count;
            positions_ = &positions;
            remaining_workers_ = worker_count_;
            ++generation_;
        }
        work_ready_.notify_all();
        std::unique_lock<std::mutex> lock(mutex_);
        work_complete_.wait(lock, [this]() { return remaining_workers_ == 0; });
    }

private:
    void worker_loop(int worker_index) {
        uint64_t observed_generation = 0;
        for (;;) {
            int first_step = 0;
            int tile_step_count = 0;
            std::vector<float>* positions = nullptr;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_ready_.wait(lock, [this, observed_generation]() {
                    return stopping_ || generation_ != observed_generation;
                });
                if (stopping_) return;
                observed_generation = generation_;
                first_step = first_step_;
                tile_step_count = tile_step_count_;
                positions = positions_;
            }
            const int begin = static_cast<int>((static_cast<int64_t>(object_count_) * worker_index)
                                                / worker_count_);
            const int end = static_cast<int>((static_cast<int64_t>(object_count_)
                                              * (worker_index + 1)) / worker_count_);
            for (int object_index = begin; object_index < end; ++object_index) {
                elsetrec satrec = initial_satrec_[object_index];
                for (int tile_step = 0; tile_step < tile_step_count; ++tile_step) {
                    const double sample_minutes =
                        (first_step + tile_step) * step_seconds_ / 60.0;
                    double position_km[3]{};
                    double velocity_km_per_second[3]{};
                    float* output = positions->data()
                        + (static_cast<size_t>(tile_step) * object_count_ + object_index) * 3;
                    if (SGP4Funcs::sgp4(satrec,
                                        epoch_offsets_minutes_[object_index] + sample_minutes,
                                        position_km, velocity_km_per_second)
                        && satrec.error == 0) {
                        output[0] = static_cast<float>(position_km[0]);
                        output[1] = static_cast<float>(position_km[1]);
                        output[2] = static_cast<float>(position_km[2]);
                    } else {
                        output[0] = output[1] = output[2] = std::numeric_limits<float>::quiet_NaN();
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --remaining_workers_;
                if (remaining_workers_ == 0) work_complete_.notify_one();
            }
        }
    }

    const std::vector<elsetrec>& initial_satrec_;
    const std::vector<double>& epoch_offsets_minutes_;
    double step_seconds_ = 0.0;
    int object_count_ = 0;
    int worker_count_ = 0;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_complete_;
    uint64_t generation_ = 0;
    int first_step_ = 0;
    int tile_step_count_ = 0;
    int remaining_workers_ = 0;
    std::vector<float>* positions_ = nullptr;
    bool stopping_ = false;
};
}  // namespace truth
