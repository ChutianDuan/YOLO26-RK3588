#pragma once

#include <cstddef>
#include <cstdint>
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace yolo::live {
struct CameraSourceStats {
    uint64_t corrupt = 0, pool_dropped = 0, gaps = 0, timestamp_dropped = 0;

    static nlohmann::json metadata(const std::string& device, double fps, size_t size_image,
                                   uint32_t colorspace, uint32_t quantization, uint32_t ycbcr_enc);
    nlohmann::json counters(uint64_t dequeued, double first_ts, double last_ts) const;
};

struct ReplaySourceStats {
    uint64_t bytes = 0;

    nlohmann::json counters(uint64_t count, double first_ts, double last_ts) const;
};
} // namespace yolo::live
