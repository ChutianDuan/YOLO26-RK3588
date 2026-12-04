#pragma once

#include <array>
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace yolo::live {
// StreamOutput 在原有 mutex 下更新计数和读取快照。
struct StreamStats {
    StreamStats();
    nlohmann::json summary(uint64_t pending_dropped, uint64_t shutdown_discarded) const;

    std::string status = "starting", error;
    uint64_t submitted = 0, no_buffer = 0, encoded = 0, keys = 0, sent = 0, errors = 0;

    class Histogram {
    public:
        void add(double value);
        nlohmann::json json() const;

    private:
        std::array<uint64_t, 4097> bins_{};
        uint64_t count_ = 0;
        double sum_ = 0, maximum_ = 0;
    };
    Histogram conversion, encoding, latency;

private:
    double start_;
};
} // namespace yolo::live
