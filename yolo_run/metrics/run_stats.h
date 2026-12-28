#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <sys/resource.h>
#include "model/inference_types.h"
#include "metrics/latency_histogram.h"
#include <optional>

namespace yolo {
using Clock = std::chrono::steady_clock;
inline double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
// OpenCV 用 double 返回容器声明或估算的帧数。未知值不参与 EOF 一致性检查。
inline uint64_t advertisedFrameCount(double value) {
    if (!std::isfinite(value) || value < 1 || value >= 0x1p53 || value != std::floor(value)) return 0;
    return static_cast<uint64_t>(value);
}
struct TimingAggregate {
    uint64_t count = 0;
    double total_ms = 0, max_ms = 0;
    // 图片、YUYV、纯检测等场景无需分配未运行阶段的直方图。
    std::optional<MillisecondHistogram<1000, 10>> latency;
    void add(double value) {
        if (!std::isfinite(value) || value < 0) return;
        if (!latency) latency.emplace();
        latency->add(value);
        ++count;
        total_ms += value;
        max_ms = std::max(max_ms, value);
    }
    nlohmann::json timing() const {
        auto data = latency ? latency->timing() : nlohmann::json{{"count", 0}};
        data["mean_ms"] = mean();
        data["max_ms"] = max_ms;
        return data;
    }
    double mean() const { return count ? total_ms / count : 0; }
};
struct RunStats {
    uint64_t frames = 0, inference_count = 0;
    uint64_t async_submissions = 0, async_corrections = 0, discarded_results = 0;
    uint64_t skipped_detections = 0, forced_detections = 0;
    size_t max_pending = 0, history_peak = 0, pending_at_end = 0;
    int min_stride = 1, max_stride = 1, final_stride = 1;
    double source_fps = 0, elapsed_ms = 0, cpu_percent = 0, peak_rss_mb = 0;
    TimingAggregate decode, preprocess, infer, postprocess, flow, tracker, queue_wait, detector;
    int flow_width = 0, flow_height = 0;
    TimingAggregate flow_prepare, flow_motion, flow_compensation;
    std::array<TimingAggregate, 6> flow_object;
    uint64_t advertised_frames = 0;
    bool frameCountMismatch() const { return advertised_frames && advertised_frames != frames; }
    void add(const InferResult& r) {
        ++inference_count;
        preprocess.add(r.preprocess_ms); infer.add(r.infer_ms);
        postprocess.add(r.postprocess_ms); queue_wait.add(r.queue_wait_ms);
    }
};
struct UsageTimer {
    Clock::time_point start = Clock::now();
    rusage initial{};
    UsageTimer() { getrusage(RUSAGE_SELF, &initial); }
    void finish(RunStats& stats) const {
        rusage end{};
        getrusage(RUSAGE_SELF, &end);
        auto seconds = [](const rusage& r) {
            return r.ru_utime.tv_sec + r.ru_utime.tv_usec / 1e6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec / 1e6;
        };
        stats.elapsed_ms = elapsedMs(start);
        stats.cpu_percent = stats.elapsed_ms > 0 ? (seconds(end) - seconds(initial)) * 100000 / stats.elapsed_ms : 0;
        stats.peak_rss_mb = end.ru_maxrss / 1024.0;
    }
};
}  // namespace yolo
