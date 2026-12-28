#include "metrics/stream_stats.h"
#include "image/decoded_frame.h"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>

namespace yolo::live {
StreamStats::StreamStats() : start_(nowMs()) {}

void StreamStats::Histogram::add(double value) {
    if (!std::isfinite(value) || value < 0) return;
    ++count_;
    sum_ += value;
    maximum_ = std::max(maximum_, value);
    latency_.add(value);
}

nlohmann::json StreamStats::Histogram::json() const {
    auto result = latency_.timing();
    result["mean_ms"] = count_ ? sum_ / count_ : 0;
    result["max_ms"] = maximum_;
    result["overflow_bin_ms"] = limit_ms + 1; // 保留旧工具使用的末桶标记。
    return result;
}

nlohmann::json StreamStats::summary(uint64_t pending_dropped, uint64_t shutdown_discarded) const {
    return {{"status", status}, {"error", error}, {"submitted", submitted}, {"encoded", encoded},
            {"keyframes", keys}, {"pool_dropped", no_buffer}, {"pending_dropped", pending_dropped},
            {"shutdown_discarded", shutdown_discarded}, {"sent_bytes", sent}, {"send_errors", errors},
            {"encoded_fps", encoded * 1000 / std::max(1.0, nowMs() - start_)},
            {"pool_capacity", 3}, {"queue_capacity", 1}, {"conversion", conversion.json()},
            {"encoding", encoding.json()}, {"capture_to_encoded", latency.json()}};
}
} // namespace yolo::live
