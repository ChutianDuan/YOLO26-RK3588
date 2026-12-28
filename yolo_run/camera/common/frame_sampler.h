#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace yolo::live {

// 在源时间轴上每个采样周期只选第一帧。错过的周期不补发，采样时刻
// 始终相对首帧计算，避免按上次提交时刻重新计时造成长期降频。
class FrameSampler {
public:
    enum class Timing { Source, FixedRate };
    static constexpr const char* source_policy = "source_time_bins_jitter_v2";

    explicit FrameSampler(double fps, Timing timing = Timing::Source) : fps_(fps) {
        if (!std::isfinite(fps) || fps < 0 || fps > 1000)
            throw std::invalid_argument("sampling rate must be between 0 and 1000 FPS");
        // 固定媒体时间只补偿微秒截断。相机同频取样时，交替早到 0.1 ms
        // 即可让相邻帧落入同一槽。将全部边界一致前移，最多 0.5 ms 且
        // 不超过周期的 2%，同槽仍只取一帧，不累积时钟误差。
        if (fps && timing == Timing::Source) tolerance_ms_ = std::min(0.5, 20.0 / fps);
    }

    bool select(double timestamp_ms) {
        if (!fps_) return true; // 检测不限频
        if (!std::isfinite(timestamp_ms) || timestamp_ms < 0)
            throw std::invalid_argument("sampling timestamp must be finite and nonnegative");
        if (start_ms_ < 0) start_ms_ = timestamp_ms;
        const double bin = std::floor((timestamp_ms - start_ms_ + tolerance_ms_) * (fps_ / 1000));
        if (bin <= last_bin_) return false;
        last_bin_ = bin;
        return true;
    }

private:
    double fps_, tolerance_ms_ = 0.001, start_ms_ = -1, last_bin_ = -1;
};
}  // namespace yolo::live
