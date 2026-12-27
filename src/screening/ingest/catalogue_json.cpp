// ============================================================================
// JSON Catalogue Ingestion
// ============================================================================

#include "catalogue.h"
#include "../../../third_party/simdjson/simdjson.h"
#include "../../../third_party/vallado/SGP4.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

// ISO-8601 and Fixed-Width Numeric Parsing Helpers
// ============================================================================

// Parses a fixed-width integer substring from a string_view buffer using
// std::from_chars without dynamic memory allocation.
static bool parse_fixed_width_integer(std::string_view text, size_t offset, size_t digit_count,
                                      int& output_value) {
    if (offset + digit_count > text.size()) return false;
    const auto parse_result = std::from_chars(text.data() + offset,
                                              text.data() + offset + digit_count,
                                              output_value);
    return parse_result.ec == std::errc()
        && parse_result.ptr == text.data() + offset + digit_count;
}

// Parses an ISO-8601 formatted date-time string into Julian date and fractional
// day components via SGP4 calendar routines.
// The string format is expected to be: YYYY-MM-DDTHH:MM:SS.sssZ
// Fixed offsets are used: Year(0,4), Month(5,2), Day(8,2), Hour(11,2), Minute(14,2), Seconds(17+)
static bool parse_iso8601_epoch_to_julian_date(std::string_view epoch_text,
                                               double& julian_date,
                                               double& julian_date_fraction) {
    if (epoch_text.size() < 19) return false;
    int year, month, day, hour, minute;
    if (!parse_fixed_width_integer(epoch_text, 0, 4, year)
        || !parse_fixed_width_integer(epoch_text, 5, 2, month)
        || !parse_fixed_width_integer(epoch_text, 8, 2, day)
        || !parse_fixed_width_integer(epoch_text, 11, 2, hour)
        || !parse_fixed_width_integer(epoch_text, 14, 2, minute)) return false;
    size_t seconds_end = 17;
    while (seconds_end < epoch_text.size()
           && (std::isdigit((unsigned char)epoch_text[seconds_end])
               || epoch_text[seconds_end] == '.')) ++seconds_end;
    double seconds = 0.0;
    const auto parse_result = std::from_chars(epoch_text.data() + 17,
                                              epoch_text.data() + seconds_end,
                                              seconds, std::chars_format::general);
    if (parse_result.ec != std::errc()) return false;
    SGP4Funcs::jday_SGP4(year, month, day, hour, minute, seconds,
                         julian_date, julian_date_fraction);
    return true;
}

// ============================================================================
// Parallel JSON Catalogue Ingestion
// ============================================================================

// Splits a serialized JSON catalogue into balanced chunks and parses the TLE records in
// parallel with simdjson. The input buffer is mutated in place.
void parse_json_catalogue(const char* serialized_catalogue, int object_limit,
                          std::vector<TleInput>& output_inputs) {
    char* mutable_catalogue = const_cast<char*>(serialized_catalogue);
    const size_t input_length = std::strlen(mutable_catalogue);

    // Blanks the catalogue's outer '[' and ']' so the remaining bytes parse as a stream of
    // individual JSON objects (below, chunked and read as NDJSON) rather than one JSON array.
    size_t first_bracket = 0;
    while (first_bracket < input_length && mutable_catalogue[first_bracket] != '[') first_bracket++;
    if (first_bracket < input_length) mutable_catalogue[first_bracket] = ' ';

    size_t last_bracket = input_length - 1;
    while (last_bracket > 0 && mutable_catalogue[last_bracket] != ']') last_bracket--;
    if (last_bracket > 0) mutable_catalogue[last_bracket] = ' ';

    // Capped at 32: each worker holds its own simdjson parser and output vector, so past that
    // the per-worker memory and the merge at the end cost more than the extra parallelism wins.
    int worker_count = std::clamp((int)std::thread::hardware_concurrency(), 1, 32);
    std::vector<size_t> chunk_boundaries;
    {
        chunk_boundaries.push_back(0);
        // Partitions the JSON payload into equal byte-sized chunks for parallel workers.
        for (int worker_index = 1; worker_index < worker_count; ++worker_index) {
            size_t candidate_split_offset = (input_length * worker_index) / worker_count;
            bool separator_found = false;
            // Sweeps forward from the nominal split point to the next object terminator, so no
            // JSON object straddles two workers.
            while (candidate_split_offset < input_length - 2) {
                if (mutable_catalogue[candidate_split_offset] == '}'
                    && mutable_catalogue[candidate_split_offset + 1] == ',') {
                    chunk_boundaries.push_back(candidate_split_offset + 2);
                    separator_found = true;
                    break;
                }
                candidate_split_offset++;
            }
            if (!separator_found) break;
        }
        chunk_boundaries.push_back(input_length);
    }

    // A short input may yield fewer chunk boundaries than workers requested.
    worker_count = (int)chunk_boundaries.size() - 1;

    std::vector<std::vector<TleInput>> thread_outputs(worker_count);
    std::vector<std::thread> workers;

    for (int worker_index = 0; worker_index < worker_count; ++worker_index) {
        workers.emplace_back([&, worker_index]() {
            const size_t chunk_start = chunk_boundaries[worker_index];
            const size_t chunk_end = chunk_boundaries[worker_index + 1];

            // Mutates JSON array delimiters to newlines to support NDJSON parsing streams.
            for (size_t byte_index = chunk_start; byte_index < chunk_end - 1; ++byte_index) {
                if (mutable_catalogue[byte_index] == '}' && mutable_catalogue[byte_index + 1] == ',') {
                    mutable_catalogue[byte_index + 1] = '\n';
                }
            }

            const size_t chunk_length = chunk_end - chunk_start;

            // An additional 100 bytes beyond SIMDJSON_PADDING, to cover the trailing whitespace
            // and the newline mutations made above near the chunk boundary, so simdjson's final
            // vector load cannot read past the end.
            simdjson::ondemand::parser parser(chunk_length + simdjson::SIMDJSON_PADDING + 100);
            simdjson::padded_string_view json_chunk(mutable_catalogue + chunk_start, chunk_length,
                                                    input_length + simdjson::SIMDJSON_PADDING - chunk_start);

            simdjson::ondemand::document_stream stream;
            auto parse_error = parser.iterate_many(json_chunk, chunk_length).get(stream);
            if (parse_error) {
                std::fprintf(stderr, "Thread %d simdjson error: %s\n", (int)worker_index, simdjson::error_message(parse_error));
                return;
            }

            // Sized for a 100,000-object catalogue split evenly across workers, plus 100 to
            // absorb an uneven chunk boundary. A larger catalogue simply grows the vector.
            thread_outputs[worker_index].reserve(100000 / worker_count + 100);

            for (auto json_document : stream) {
                simdjson::ondemand::object json_object;
                auto object_parse_error = json_document.get_object().get(json_object);
                if (object_parse_error) {
                    std::fprintf(stderr, "Thread %d doc err: %s\n", (int)worker_index, simdjson::error_message(object_parse_error));
                    continue;
                }

                TleInput input_record;
                input_record.is_valid = true;
                input_record.bstar_drag_term = 0.0;
                input_record.mean_motion_first_derivative_revolutions_per_day2 = 0.0;
                input_record.mean_motion_second_derivative_revolutions_per_day3 = 0.0;
                bool record_is_valid = true;
                // Fields arrive in arbitrary order; each key is compared directly against the
                // raw JSON string, bypassing explicit string instantiation overhead.
                for (auto field : json_object) {
                    simdjson::ondemand::raw_json_string key;
                    if (field.key().get(key)) continue;

                    if (key == "EPOCH") {
                        std::string_view epoch_text;
                        if (field.value().get_string().get(epoch_text)) {
                            record_is_valid = false;
                        } else if (!parse_iso8601_epoch_to_julian_date(
                                       epoch_text, input_record.epoch_julian_date,
                                       input_record.epoch_julian_fraction)) {
                            record_is_valid = false;
                        }
                    } else if (key == "NORAD_CAT_ID") {
                        int64_t parsed_value;
                        if (!field.value().get_int64().get(parsed_value)) {
                            input_record.norad_catalogue_id = static_cast<int>(parsed_value);
                        }
                    // These six mean-element fields define the orbit geometry passed to SGP4.
                    // Missing required fields leave the record invalid at initialization rather
                    // than being replaced by catalogue-independent defaults.
                    } else if (key == "MEAN_MOTION") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.mean_motion_revolutions_per_day = parsed_value;
                        }
                    } else if (key == "ECCENTRICITY") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.eccentricity = parsed_value;
                        }
                    } else if (key == "INCLINATION") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.inclination_degrees = parsed_value;
                        }
                    } else if (key == "RA_OF_ASC_NODE") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.raan_degrees = parsed_value;
                        }
                    } else if (key == "ARG_OF_PERICENTER") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.argument_of_perigee_degrees = parsed_value;
                        }
                    } else if (key == "MEAN_ANOMALY") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.mean_anomaly_degrees = parsed_value;
                        }
                    // OMM drag and mean-motion derivative fields are optional. Their zero
                    // initialization above matches an absent perturbation term.
                    } else if (key == "BSTAR") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.bstar_drag_term = parsed_value;
                        }
                    } else if (key == "MEAN_MOTION_DOT") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.mean_motion_first_derivative_revolutions_per_day2 = parsed_value;
                        }
                    } else if (key == "MEAN_MOTION_DDOT") {
                        double parsed_value;
                        if (!field.value().get_double().get(parsed_value)) {
                            input_record.mean_motion_second_derivative_revolutions_per_day3 = parsed_value;
                        }
                    }
                }
                input_record.is_valid = record_is_valid;
                thread_outputs[worker_index].push_back(input_record);
            }
        });
    }

    for (auto& worker : workers) worker.join();

    {
        // Concatenates the per-worker outputs in worker order, truncating at object_limit.
        size_t output_record_count = 0;
        for (const auto& worker_output : thread_outputs) output_record_count += worker_output.size();
        if (object_limit > 0 && output_record_count > (size_t)object_limit) {
            output_record_count = object_limit;
        }
        output_inputs.reserve(output_record_count);

        for (const auto& worker_output : thread_outputs) {
            for (const auto& input_record : worker_output) {
                if (output_inputs.size() < output_record_count) output_inputs.push_back(input_record);
            }
        }
    }
}

// ============================================================================
