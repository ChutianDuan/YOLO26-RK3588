#include "metrics/source_stats.h"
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

Json CameraSourceStats::counters(uint64_t dequeued, double first_ts, double last_ts) const {
    return {{"dequeued", dequeued}, {"corrupt_dropped", corrupt}, {"packet_pool_dropped", pool_dropped},
            {"timestamp_dropped", timestamp_dropped}, {"driver_sequence_gaps", gaps},
            {"compressed_copy_bytes", 0}, {"observed_source_fps", last_ts > first_ts
                ? (dequeued - 1 + gaps) * 1000.0 / (last_ts - first_ts) : 0}};
}

Json ReplaySourceStats::counters(uint64_t count, double first_ts, double last_ts) const {
    return {{"dequeued", count}, {"compressed_copy_bytes", bytes},
            {"observed_source_fps", count > 1 && last_ts > first_ts
                ? (count - 1) * 1000 / (last_ts - first_ts) : 0}};
}
} // namespace yolo::live
