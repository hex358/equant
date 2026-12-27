// ============================================================================
// Oracle Streaming API
// ============================================================================

#pragma once

#include <cstdint>

namespace screening {

using OraclePairSink = void (*)(const int*, int, void*);

struct OracleGridStreamStats {
    uint64_t emitted_pair_count;
    uint64_t long_segment_count;
    uint64_t output_retry_count;
};

using OracleGridStream = int (*)(const float*, int, int, float, OraclePairSink, void*,
                                 OracleGridStreamStats*);

inline constexpr char ORACLE_GRID_STREAM_SYMBOL[] = "run_gpu_oracle_grid_stream";

}  // namespace screening
