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
    ++bins_[std::min<size_t>(4096, size_t(std::ceil(value)))];
}

nlohmann::json StreamStats::Histogram::json() const {
    auto percentile = [&](double p) {
        uint64_t n = 0;
        for (size_t i = 0; i < bins_.size(); ++i) {
            n += bins_[i];
            if (count_ && n >= std::ceil(count_ * p)) return i;
        }
        return size_t(0);
    };
    return {{"count", count_}, {"mean_ms", count_ ? sum_ / count_ : 0}, {"max_ms", maximum_},
            {"p50_ms", percentile(.5)}, {"p95_ms", percentile(.95)}, {"p99_ms", percentile(.99)},
            {"quantile_resolution_ms", 1}, {"overflow_bin_ms", 4096}};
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
