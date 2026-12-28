#include "metrics/source_stats.h"
#include <cmath>
#include <nlohmann/json.hpp>

namespace yolo::live {
using Json = nlohmann::json;

Json CameraSourceStats::metadata(const std::string& device, double fps, size_t size_image,
                                 uint32_t colorspace, uint32_t quantization, uint32_t ycbcr_enc) {
    return {{"source", "v4l2"}, {"device", device}, {"width", 800}, {"height", 600},
            {"pixel_format", "MJPG"}, {"negotiated_fps", fps}, {"color_range", "BT601_full"},
            {"buffers", 4}, {"size_image", size_image}, {"capture_io", "dmabuf"}, {"packet_pool_buffers", 8},
            {"v4l2_colorspace", colorspace}, {"v4l2_quantization", quantization}, {"v4l2_ycbcr_enc", ycbcr_enc}};
}

bool CameraSourceStats::observeTimestamp(uint64_t dequeued, double timestamp_ms, double arrival_ms) {
    if (!std::isfinite(timestamp_ms) || timestamp_ms < 0 || timestamp_ms > arrival_ms ||
        (last_position_ && timestamp_ms <= last_ms_)) {
        ++timestamp_dropped;
        return false;
    }
    // 以相同的首末合法时间戳为界。区间内的坏包和驱动缺序仍占用源帧周期。
    // 被拒的重复序号不占额外周期。后继帧的缺序已经由 gaps 统计。
    const uint64_t position = dequeued - sequence_dropped + gaps;
    if (!first_position_) {
        first_position_ = position;
        first_ms_ = timestamp_ms;
    }
    last_position_ = position;
    last_ms_ = timestamp_ms;
    return true;
}

Json CameraSourceStats::counters(uint64_t dequeued) const {
    return {{"dequeued", dequeued}, {"corrupt_dropped", corrupt}, {"packet_pool_dropped", pool_dropped},
            {"timestamp_dropped", timestamp_dropped}, {"sequence_dropped", sequence_dropped},
            {"driver_sequence_gaps", gaps},
            {"compressed_copy_bytes", 0}, {"observed_source_fps", last_ms_ > first_ms_
                ? (last_position_ - first_position_) * 1000.0 / (last_ms_ - first_ms_) : 0}};
}

Json ReplaySourceStats::counters(uint64_t count, double first_ts, double last_ts) const {
    return {{"dequeued", count}, {"compressed_copy_bytes", bytes},
            {"observed_source_fps", count > 1 && last_ts > first_ts
                ? (count - 1) * 1000 / (last_ts - first_ts) : 0}};
}
} // namespace yolo::live
