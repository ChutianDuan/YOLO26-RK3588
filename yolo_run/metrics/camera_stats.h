#pragma once

#include "metrics/run_stats.h"
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace yolo {
struct AppConfig;
struct CameraCounters;
struct CameraFormat;
struct ResizeGeometry;

class CameraStats {
public:
    static nlohmann::json metadata(const AppConfig& config, const std::string& device,
                                   const std::string& mode, const CameraFormat& format,
                                   const ResizeGeometry& geometry);
    void captureWait(double ms) { capture_wait_.add(ms); }
    void inferred(const InferResult& result) { run_.add(result); ++run_.frames; }
    nlohmann::json frameEvent(const AppConfig& config, const InferResult& result,
                             int64_t sequence, double timestamp, bool driver_timestamp, double latency);
    void snapshot(double ms, uint64_t bytes) { snapshot_timing_.add(ms); snapshot_bytes_ = bytes; }
    nlohmann::json resourceEvent();
    void finishTiming() { timer_.finish(run_); }
    nlohmann::json summary(const CameraFormat& format, const CameraCounters& before,
                           const CameraCounters& after, bool stopping, const std::string& error,
                           bool capture_error = false, const std::string& shutdown_error = {}) const;

    uint64_t frames() const { return run_.frames; }
    double runningFps() const { return run_.frames * 1000.0 / elapsedMs(timer_.start); }
    double processingFps() const {
        const double seconds = run_.elapsed_ms / 1000;
        return seconds > 0 ? run_.frames / seconds : 0;
    }

private:
    struct Resources {
        uint64_t samples = 0;
        size_t first_fd = 0, last_fd = 0, min_fd = 0, max_fd = 0;
        double first_rss = 0, last_rss = 0, max_rss = 0, max_temp = 0;
        nlohmann::json sample();
        nlohmann::json summary() const;
    };

    RunStats run_;
    UsageTimer timer_;
    Resources resources_;
    TimingAggregate capture_wait_, end_to_end_, snapshot_timing_;
    uint64_t snapshot_bytes_ = 0;
};
} // namespace yolo
