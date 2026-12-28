#pragma once

#include <stdexcept>

namespace yolo::live {
// 两路共享 Core 2 的 OSNet 派发节拍。特征按源时间分批的长度由 ReID 独立定义。
inline constexpr unsigned default_osnet_interval_ms = 100;
inline constexpr unsigned max_osnet_queue_depth = 8;
inline constexpr unsigned default_osnet_queue_depth = max_osnet_queue_depth;

inline unsigned checkedOsnetIntervalMs(unsigned value) {
    if (value < 20 || value > 500)
        throw std::invalid_argument("--osnet-interval-ms must be an integer between 20 and 500");
    return value;
}

inline unsigned checkedOsnetQueueDepth(unsigned value) {
    if (value < 1 || value > max_osnet_queue_depth)
        throw std::invalid_argument("--osnet-queue-depth must be an integer between 1 and 8");
    return value;
}
}  // namespace yolo::live
