#pragma once

#include "image/image_processing.h"
#include "video/frame_stabilizer.h"
#include <cstdint>
#include <ctime>
#include <stdexcept>
#include <string>

namespace yolo::live {

inline double nowMs() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) throw std::runtime_error("CLOCK_MONOTONIC failed");
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// sequence 标识源帧。timestamp_ms 使用本机单调时钟，用于关联、预测和延迟统计。
// raw_timestamp_ms 保留原驱动或回放时间，不能直接与本机完成时间相减。
struct Stamp {
    int64_t sequence = 0;
    double timestamp_ms = 0, raw_timestamp_ms = 0;
    uint32_t flags = 0;
    std::string clock = "host_monotonic";
    uint64_t frame_id = 0, dispatch = 0;
    double arrival_ms = 0;
    uint64_t pair_id = 0;
    double paired_ms = 0, pair_skew_ms = 0;
    // 不限速回放可提前读到未来的媒体帧，延迟从实际到达时间算起。
    double latencyOrigin(bool unpaced) const { return unpaced ? arrival_ms : timestamp_ms; }
};

struct DecodedFrame {
    // image.owner 保留本帧的 Surface 租约。image.dma 只保证底层分配存活。
    // 下游读取像素时需继续持有 owner，以免 MPP 提前复用这块 Surface。
    Nv12FrameView image;
    Stamp stamp;
    double decode_ms = 0;
    StabilizationInfo stabilization;
};

}  // namespace yolo::live
