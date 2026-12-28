#pragma once

#include "metrics/stream_stats.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <sys/resource.h>

namespace yolo {
struct AppConfig;
struct InferResult;
struct StabilizationInfo;
struct TrackedDetection;
struct TrackerSnapshot;

namespace live {
struct LiveOptions;
struct Stamp;
class StreamOutput;

class LiveStats {
public:
    struct QueueStats {
        uint64_t packet_dropped, inference_dropped, output_dropped;
        uint64_t packet_cancelled, inference_cancelled, output_cancelled;
        size_t result_peak, json_peak;
    };

    LiveStats();
    static nlohmann::json metadata(nlohmann::json source, const AppConfig& config,
                                   const LiveOptions& options, int workers,
                                   size_t snapshot_history, size_t json_queue_capacity);

    double captured(double arrival_ms, const LiveOptions& options);
    bool captureDeadlineReached(double now_ms, bool live_camera) const;
    void captureTimedOut() { capture_timed_out_ = true; }
    void decoded(double decode_ms);
    void decodePoolDropped() { ++decode_pool_dropped_; }
    void stabilized(const StabilizationInfo& info);
    void detectionRateSkipped() { ++detect_rate_skipped_; }
    void inferred(const InferResult& result, double capture_to_result_ms);
    void lateResult() { ++late_results_; }
    void corrected() { ++accepted_; }

    static nlohmann::json lateDetectionEvent(const Stamp& stamp, double completed_ms);
    static nlohmann::json detectionEvent(const Stamp& stamp, const InferResult& result,
                                         double completed_ms, int worker,
                                         const StabilizationInfo& stabilization);
    static nlohmann::json trackRow(const TrackedDetection& track, const TrackerSnapshot& snapshot,
                                  double timestamp_ms);
    nlohmann::json frameEvent(const Stamp& stamp, const StabilizationInfo& stabilization,
                              const TrackerSnapshot* snapshot, const nlohmann::json& tracks,
                              double output_time, bool stream_submitted, bool unpaced);
    uint64_t outputQueued() { return ++output_count_; }
    nlohmann::json resourceEvent(const StreamOutput* stream);

    // 线程 join 与输出清理完成后，按原来的位置结束计时，再读取最终队列和源计数。
    void finishTiming();
    nlohmann::json summary(const LiveOptions& options, const QueueStats& queues,
                           nlohmann::json source, const StreamOutput* stream) const;
    static void applyStop(nlohmann::json& summary, const std::string& error, bool signal, bool preview_closed);

private:
    class Distribution {
    public:
        void add(double ms);
        nlohmann::json json() const;
    private:
        mutable std::mutex mutex_;
        StreamStats::Histogram latency_;
    };

    struct Resources {
        size_t first_fd = 0, last_fd = 0, max_fd = 0;
        double first_rss = 0, last_rss = 0, max_rss = 0, max_temp = 0;
        uint64_t samples = 0;
        nlohmann::json sample();
        nlohmann::json json() const;
    };

    Distribution decode_ms_, preprocess_ms_, infer_ms_, postprocess_ms_, result_age_ms_;
    Distribution output_latency_ms_, correction_age_ms_, prediction_ms_;
    Distribution stabilize_ms_, gray_ms_, motion_ms_;
    Resources resources_;
    rusage usage_start_{};
    double start_ms_ = 0, elapsed_ms_ = 0, cpu_percent_ = 0;

    // 采集、防抖、输出状态由对应阶段写入，主线程在 join 后汇总。
    double capture_origin_ = 0, capture_last_ = 0;
    // 采集线程从首帧到达时刻推算终点，输出主循环只读，未设窗口时为 0。
    std::atomic<double> capture_end_ms_{0};
    bool capture_timed_out_ = false;
    uint64_t window_inputs_ = 0;
    uint64_t stabilization_frames_ = 0, stabilization_valid_ = 0;
    uint64_t stabilization_clamped_ = 0, stabilization_reset_ = 0;
    uint64_t output_count_ = 0, empty_snapshot_frames_ = 0;
    double first_output_ts_ = 0, last_output_ts_ = 0;

    std::atomic<uint64_t> decoded_{0}, decode_pool_dropped_{0}, inference_count_{0};
    std::atomic<uint64_t> late_results_{0}, accepted_{0}, detect_rate_skipped_{0};
};
} // namespace live
} // namespace yolo
