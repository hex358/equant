// ============================================================================
// Truth File Writer
// ============================================================================

#pragma once

#include "../../screening/types/truth_format.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace truth {

inline constexpr std::size_t PAIR_RUN_LIMIT = 8u << 20;
inline constexpr std::size_t MERGE_BUFFER_RECORDS = 1u << 17;

class TruthAccumulator {
public:
    explicit TruthAccumulator(std::string work_path) : work_path_(std::move(work_path)) {
        pending_keys_.reserve(PAIR_RUN_LIMIT);
    }

    void add_prior_shard(std::string path) { prior_shard_paths_.push_back(std::move(path)); }
    void adopt_runs(std::vector<std::string> paths) {
        run_paths_ = std::move(paths);
        run_count_.store(run_paths_.size(), std::memory_order_relaxed);
    }

    void add_pair(uint32_t norad_a, uint32_t norad_b) {
        if (norad_a == norad_b || write_failed_) return;
        pending_keys_.push_back(screening::make_norad_pair_key(norad_a, norad_b));
        ++event_count_;
        if (pending_keys_.size() >= PAIR_RUN_LIMIT) flush_run();
    }

    bool flush_run() {
        if (pending_keys_.empty()) return !write_failed_;
        if (write_failed_) return false;
        const auto sort_start = std::chrono::steady_clock::now();
        std::sort(pending_keys_.begin(), pending_keys_.end());
        pending_keys_.erase(std::unique(pending_keys_.begin(), pending_keys_.end()),
                            pending_keys_.end());
        sort_microseconds_.fetch_add(elapsed_microseconds(sort_start), std::memory_order_relaxed);
        const auto write_start = std::chrono::steady_clock::now();
        const std::string path = run_path(run_paths_.size());
        FILE* file = std::fopen(path.c_str(), "wb");
        if (!file) return write_failed_ = true, false;
        std::setvbuf(file, nullptr, _IOFBF, 1u << 20);
        const std::size_t written = std::fwrite(
            pending_keys_.data(), sizeof(uint64_t), pending_keys_.size(), file);
        const int close_status = std::fclose(file);
        if (written != pending_keys_.size() || close_status != 0) {
            std::remove(path.c_str());
            return write_failed_ = true, false;
        }
        run_paths_.push_back(path);
        run_count_.store(run_paths_.size(), std::memory_order_relaxed);
        pending_keys_.clear();
        run_io_microseconds_.fetch_add(
            elapsed_microseconds(write_start), std::memory_order_relaxed);
        return true;
    }

    bool snapshot(const std::string& output_path,
                  const screening::TruthFileHeader& header,
                  std::atomic<uint64_t>* merge_keys = nullptr) {
        if (!flush_run()) return false;
        const auto merge_start = std::chrono::steady_clock::now();
        const std::string partial_path = output_path + ".partial";
        std::remove(partial_path.c_str());
        FILE* output = std::fopen(partial_path.c_str(), "wb+");
        if (!output) return false;
        std::setvbuf(output, nullptr, _IOFBF, 4u << 20);
        screening::TruthFileHeader output_header = header;
        output_header.pair_count = 0;
        if (std::fwrite(&output_header, sizeof(output_header), 1, output) != 1) {
            std::fclose(output);
            std::remove(partial_path.c_str());
            return false;
        }

        std::vector<MergeInput> inputs;
        for (const std::string& path : prior_shard_paths_) {
            inputs.emplace_back(path, true, true);
            if (!inputs.back().valid()) return fail_snapshot(output, partial_path, inputs);
        }
        for (const std::string& path : run_paths_) {
            inputs.emplace_back(path, false, false);
            if (!inputs.back().valid()) return fail_snapshot(output, partial_path, inputs);
        }

        struct Head { uint64_t key; std::size_t input; };
        struct Greater {
            bool operator()(const Head& left, const Head& right) const {
                return left.key > right.key;
            }
        };
        std::priority_queue<Head, std::vector<Head>, Greater> queue;
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            uint64_t key = 0;
            if (inputs[index].next(key)) queue.push({key, index});
            else if (inputs[index].failed()) return fail_snapshot(output, partial_path, inputs);
        }

        std::vector<screening::TruthPairRecord> output_buffer;
        output_buffer.reserve(MERGE_BUFFER_RECORDS);
        uint64_t pair_count = 0;
        uint64_t processed = 0;
        while (!queue.empty()) {
            const uint64_t key = queue.top().key;
            bool present_in_prior_shard = false;
            bool present_in_current_interval = false;
            while (!queue.empty() && queue.top().key == key) {
                const Head head = queue.top();
                queue.pop();
                present_in_prior_shard |= inputs[head.input].prior_shard();
                present_in_current_interval |= !inputs[head.input].prior_shard();
                ++processed;
                uint64_t next_key = 0;
                if (inputs[head.input].next(next_key)) queue.push({next_key, head.input});
                else if (inputs[head.input].failed()) {
                    return fail_snapshot(output, partial_path, inputs);
                }
            }
            if (present_in_current_interval && !present_in_prior_shard) {
                output_buffer.push_back({static_cast<uint32_t>(key >> 32),
                                         static_cast<uint32_t>(key)});
                ++pair_count;
                if (output_buffer.size() == MERGE_BUFFER_RECORDS) {
                    if (std::fwrite(output_buffer.data(), sizeof(output_buffer[0]),
                                    output_buffer.size(), output) != output_buffer.size()) {
                        return fail_snapshot(output, partial_path, inputs);
                    }
                    output_buffer.clear();
                }
            }
            if (merge_keys && (processed & ((1u << 20) - 1)) == 0) {
                merge_keys->store(processed, std::memory_order_relaxed);
            }
        }
        if (!output_buffer.empty()
            && std::fwrite(output_buffer.data(), sizeof(output_buffer[0]),
                           output_buffer.size(), output) != output_buffer.size()) {
            return fail_snapshot(output, partial_path, inputs);
        }
        if (merge_keys) merge_keys->store(processed, std::memory_order_relaxed);
        inputs.clear();

        output_header.pair_count = pair_count;
        if (std::fseek(output, 0, SEEK_SET) != 0
            || std::fwrite(&output_header, sizeof(output_header), 1, output) != 1
            || std::fflush(output) != 0) {
            return fail_snapshot(output, partial_path, inputs);
        }
        if (std::fclose(output) != 0) {
            std::remove(partial_path.c_str());
            return false;
        }
        if (!replace_file(partial_path, output_path)) {
            std::remove(partial_path.c_str());
            return false;
        }
        merge_microseconds_.fetch_add(
            elapsed_microseconds(merge_start), std::memory_order_relaxed);
        remove_runs();
        prior_shard_paths_.push_back(output_path);
        return true;
    }

    void remove_runs() {
        for (const std::string& path : run_paths_) std::remove(path.c_str());
        run_paths_.clear();
        run_count_.store(0, std::memory_order_relaxed);
    }

    std::string run_path(std::size_t index) const {
        return work_path_ + ".run" + std::to_string(index);
    }

    const std::vector<std::string>& run_paths() const { return run_paths_; }
    uint64_t event_count() const { return event_count_.load(std::memory_order_relaxed); }
    std::size_t run_count() const { return run_count_.load(std::memory_order_relaxed); }
    uint64_t sort_microseconds() const {
        return sort_microseconds_.load(std::memory_order_relaxed);
    }
    uint64_t run_io_microseconds() const {
        return run_io_microseconds_.load(std::memory_order_relaxed);
    }
    uint64_t merge_microseconds() const {
        return merge_microseconds_.load(std::memory_order_relaxed);
    }

private:
    class MergeInput {
    public:
        MergeInput(const std::string& path, bool truth_file, bool prior_shard)
            : truth_file_(truth_file), prior_shard_(prior_shard),
              buffer_(MERGE_BUFFER_RECORDS) {
            file_ = std::fopen(path.c_str(), "rb");
            if (!file_) return;
            std::setvbuf(file_, nullptr, _IOFBF, 1u << 20);
            if (truth_file_
                && std::fseek(file_, sizeof(screening::TruthFileHeader), SEEK_SET) != 0) {
                failed_ = true;
            }
        }

        MergeInput(MergeInput&& other) noexcept
            : file_(other.file_), truth_file_(other.truth_file_),
              prior_shard_(other.prior_shard_),
              buffer_(std::move(other.buffer_)), truth_buffer_(std::move(other.truth_buffer_)),
              position_(other.position_), size_(other.size_), failed_(other.failed_) {
            other.file_ = nullptr;
        }
        MergeInput& operator=(MergeInput&&) = delete;
        MergeInput(const MergeInput&) = delete;
        MergeInput& operator=(const MergeInput&) = delete;
        ~MergeInput() { if (file_) std::fclose(file_); }

        bool valid() const { return file_ && !failed_; }
        bool failed() const { return failed_; }
        bool prior_shard() const { return prior_shard_; }

        bool next(uint64_t& key) {
            if (position_ == size_ && !refill()) return false;
            if (truth_file_) {
                const screening::TruthPairRecord& pair = truth_buffer_[position_++];
                key = screening::make_norad_pair_key(pair.norad_a, pair.norad_b);
            } else {
                key = buffer_[position_++];
            }
            return true;
        }

    private:
        bool refill() {
            position_ = 0;
            if (truth_file_) {
                truth_buffer_.resize(MERGE_BUFFER_RECORDS);
                size_ = std::fread(truth_buffer_.data(), sizeof(truth_buffer_[0]),
                                   truth_buffer_.size(), file_);
            } else {
                size_ = std::fread(buffer_.data(), sizeof(buffer_[0]), buffer_.size(), file_);
            }
            if (size_ == 0 && std::ferror(file_)) failed_ = true;
            return size_ != 0;
        }

        FILE* file_ = nullptr;
        bool truth_file_ = false;
        bool prior_shard_ = false;
        std::vector<uint64_t> buffer_;
        std::vector<screening::TruthPairRecord> truth_buffer_;
        std::size_t position_ = 0;
        std::size_t size_ = 0;
        bool failed_ = false;
    };

    static bool fail_snapshot(FILE* output, const std::string& partial_path,
                              std::vector<MergeInput>& inputs) {
        inputs.clear();
        std::fclose(output);
        std::remove(partial_path.c_str());
        return false;
    }

    static bool replace_file(const std::string& source, const std::string& destination) {
#if defined(_WIN32)
        return MoveFileExA(source.c_str(), destination.c_str(),
                           MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        return std::rename(source.c_str(), destination.c_str()) == 0;
#endif
    }

    static uint64_t elapsed_microseconds(std::chrono::steady_clock::time_point start) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count());
    }

    std::string work_path_;
    std::vector<std::string> prior_shard_paths_;
    std::vector<uint64_t> pending_keys_;
    std::vector<std::string> run_paths_;
    std::atomic<uint64_t> event_count_{0};
    std::atomic<std::size_t> run_count_{0};
    std::atomic<uint64_t> sort_microseconds_{0};
    std::atomic<uint64_t> run_io_microseconds_{0};
    std::atomic<uint64_t> merge_microseconds_{0};
    bool write_failed_ = false;
};

class TruthRecordReader {
public:
    explicit TruthRecordReader(const std::string& path)
        : records_(MERGE_BUFFER_RECORDS) {
        file_ = std::fopen(path.c_str(), "rb");
        if (!file_ || std::fread(&header_, sizeof(header_), 1, file_) != 1
            || !screening::truth_header_is_valid(header_)) {
            failed_ = true;
        }
    }

    ~TruthRecordReader() { if (file_) std::fclose(file_); }
    const screening::TruthFileHeader& header() const { return header_; }
    bool valid() const { return file_ && !failed_; }
    bool failed() const { return failed_; }

    bool next(screening::TruthPairRecord& record) {
        if (position_ == size_) {
            position_ = 0;
            size_ = std::fread(records_.data(), sizeof(records_[0]), records_.size(), file_);
            if (size_ == 0) {
                if (std::ferror(file_)) failed_ = true;
                return false;
            }
        }
        record = records_[position_++];
        return true;
    }

private:
    FILE* file_ = nullptr;
    screening::TruthFileHeader header_{};
    std::vector<screening::TruthPairRecord> records_;
    std::size_t position_ = 0;
    std::size_t size_ = 0;
    bool failed_ = false;
};

inline bool write_truth_difference(const std::string& current_path,
                                   const std::string& previous_path,
                                   const std::string& output_path) {
    TruthRecordReader current(current_path);
    TruthRecordReader previous(previous_path);
    if (!current.valid() || !previous.valid()) return false;
    const auto& current_header = current.header();
    const auto& previous_header = previous.header();
    if (current_header.catalogue_signature != previous_header.catalogue_signature
        || current_header.catalogue_object_count != previous_header.catalogue_object_count
        || current_header.sampling_step_seconds != previous_header.sampling_step_seconds
        || current_header.screening_radius_km != previous_header.screening_radius_km
        || current_header.common_epoch_julian_date != previous_header.common_epoch_julian_date
        || current_header.horizon_minutes <= previous_header.horizon_minutes) {
        return false;
    }

    const std::string partial_path = output_path + ".partial";
    std::remove(partial_path.c_str());
    FILE* output = std::fopen(partial_path.c_str(), "wb+");
    if (!output) return false;
    std::setvbuf(output, nullptr, _IOFBF, 4u << 20);
    screening::TruthFileHeader output_header = current_header;
    output_header.pair_count = 0;
    if (std::fwrite(&output_header, sizeof(output_header), 1, output) != 1) {
        std::fclose(output);
        std::remove(partial_path.c_str());
        return false;
    }

    screening::TruthPairRecord current_pair{};
    screening::TruthPairRecord previous_pair{};
    bool have_current = current.next(current_pair);
    bool have_previous = previous.next(previous_pair);
    std::vector<screening::TruthPairRecord> buffer;
    buffer.reserve(MERGE_BUFFER_RECORDS);
    while (have_current) {
        const uint64_t current_key = screening::make_norad_pair_key(
            current_pair.norad_a, current_pair.norad_b);
        if (have_previous
            && screening::make_norad_pair_key(previous_pair.norad_a, previous_pair.norad_b)
                   < current_key) {
            std::fclose(output);
            std::remove(partial_path.c_str());
            return false;
        }
        const bool existed = have_previous
            && screening::make_norad_pair_key(previous_pair.norad_a, previous_pair.norad_b)
                   == current_key;
        if (existed) have_previous = previous.next(previous_pair);
        if (!existed) {
            buffer.push_back(current_pair);
            ++output_header.pair_count;
            if (buffer.size() == MERGE_BUFFER_RECORDS) {
                if (std::fwrite(buffer.data(), sizeof(buffer[0]), buffer.size(), output)
                    != buffer.size()) {
                    std::fclose(output);
                    std::remove(partial_path.c_str());
                    return false;
                }
                buffer.clear();
            }
        }
        have_current = current.next(current_pair);
    }
    if (have_previous) {
        std::fclose(output);
        std::remove(partial_path.c_str());
        return false;
    }
    const bool write_ok = (buffer.empty()
        || std::fwrite(buffer.data(), sizeof(buffer[0]), buffer.size(), output) == buffer.size())
        && !current.failed() && !previous.failed()
        && std::fseek(output, 0, SEEK_SET) == 0
        && std::fwrite(&output_header, sizeof(output_header), 1, output) == 1
        && std::fflush(output) == 0;
    const bool close_ok = std::fclose(output) == 0;
    if (!write_ok || !close_ok) {
        std::remove(partial_path.c_str());
        return false;
    }
#if defined(_WIN32)
    const bool replaced = MoveFileExA(partial_path.c_str(), output_path.c_str(),
                                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    const bool replaced = std::rename(partial_path.c_str(), output_path.c_str()) == 0;
#endif
    if (!replaced) std::remove(partial_path.c_str());
    return replaced;
}

}  // namespace truth
