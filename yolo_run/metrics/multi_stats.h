#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>
#include <nlohmann/json.hpp>

namespace yolo {
struct AppConfig;
struct InferResult;
struct TrackerSnapshot;
struct TrackPrediction;
}

namespace yolo::multi {
using Json = nlohmann::json;
using Steady = std::chrono::steady_clock;
inline double nowMs() {
    return std::chrono::duration<double, std::milli>(Steady::now().time_since_epoch()).count();
}
// Bounded 1-ms histogram. Samples >=4096 ms share an explicitly reported overflow bin.
class Distribution {
public:
    void add(double ms) {
        if (!std::isfinite(ms) || ms < 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        ++bins_[std::min<size_t>(4096, size_t(std::ceil(ms)))]; ++count_;
        sum_ += ms; maximum_ = std::max(maximum_, ms);
    }
    Json json() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto quantile = [&](double p) {
            uint64_t n = 0;
            for (size_t i = 0; i < bins_.size(); ++i) {
                n += bins_[i]; if (n >= std::ceil(count_ * p)) return double(i);
            }
            return 0.0;
        };
        return {{"count", count_}, {"mean_ms", count_ ? sum_ / count_ : 0}, {"max_ms", maximum_},
            {"p50_ms", count_ ? quantile(.5) : 0}, {"p95_ms", count_ ? quantile(.95) : 0},
            {"p99_ms", count_ ? quantile(.99) : 0}, {"quantile_resolution_ms", 1}, {"overflow_bin_ms", 4096}};
    }
private:
    mutable std::mutex mutex_;
    std::array<uint64_t, 4097> bins_{};
    uint64_t count_ = 0;
    double sum_ = 0, maximum_ = 0;
};
inline double cpuSeconds() {
    rusage r{}; getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_utime.tv_usec / 1e6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec / 1e6;
}
inline Json readNumber(const std::filesystem::path& path, double divisor = 1) {
    double v = 0; std::ifstream in(path);
    if (!(in >> v)) return nullptr;
    return v / divisor;
}
class ResourceSampler {
public:
    Json sample() {
        const double time = nowMs(), cpu = cpuSeconds();
        Json row{{"monotonic_ms", time}, {"cpu_percent", nullptr}, {"rss_mb", nullptr},
                 {"pss_mb", nullptr}, {"fd_count", nullptr}, {"npu_load_percent", nullptr},
                 {"temperature_c", Json::object()}, {"cpu_frequency_khz", Json::object()}};
        if (last_ms_ && time - last_ms_ > 1) row["cpu_percent"] = (cpu - last_cpu_) * 100000 / (time - last_ms_);
        last_ms_ = time; last_cpu_ = cpu;
        uint64_t size = 0, resident = 0;
        if (std::ifstream("/proc/self/statm") >> size >> resident)
            row["rss_mb"] = resident * double(sysconf(_SC_PAGESIZE)) / 1048576;
        std::string line;
        std::ifstream rollup("/proc/self/smaps_rollup");
        while (std::getline(rollup, line)) if (line.rfind("Pss:", 0) == 0)
            row["pss_mb"] = std::stod(line.substr(4)) / 1024;
        std::error_code ec;
        size_t fds = 0;
        for (const auto& e : std::filesystem::directory_iterator("/proc/self/fd", ec)) { (void)e; ++fds; }
        if (!ec) row["fd_count"] = fds;
        std::ifstream load("/sys/kernel/debug/rknpu/load");
        if (std::getline(load, line)) {
            int a = 0, b = 0, c = 0;
            if (std::sscanf(line.c_str(), "NPU load: Core0: %d%%, Core1: %d%%, Core2: %d%%", &a, &b, &c) == 3)
                row["npu_load_percent"] = {a, b, c};
        }
        for (const auto& e : std::filesystem::directory_iterator("/sys/class/thermal", ec)) {
            if (e.path().filename().string().rfind("thermal_zone", 0)) continue;
            std::string name; std::ifstream(e.path() / "type") >> name;
            if (!name.empty()) row["temperature_c"][name] = readNumber(e.path() / "temp", 1000);
        }
        for (const auto& e : std::filesystem::directory_iterator("/sys/devices/system/cpu/cpufreq", ec))
            row["cpu_frequency_khz"][e.path().filename().string()] = readNumber(e.path() / "scaling_cur_freq");
        row["npu_frequency_hz"] = readNumber("/sys/class/devfreq/fdab0000.npu/cur_freq");
        return row;
    }
private:
    double last_ms_ = 0, last_cpu_ = 0;
};

struct Options;

struct ChannelInfo {
    size_t id;
    const std::filesystem::path& path;
    int width, height;
    double fps, expected_frames;
};

struct QueueStats {
    uint64_t dispatched, replaced, cancelled;
    bool pending, busy, eof;
};

struct ChannelStatus {
    const std::atomic<bool>& source_done;
    const std::string& source_error;
    const std::string& output_error;
    const std::string& record_error;
};

struct ChannelStats {
    // 单阶段计数仍由原线程更新。event_peak 和错误字符串在 Channel 的锁下读取。
    std::atomic<uint64_t> grabbed{0}, decoded{0}, late_dropped{0}, pool_dropped{0}, inferred{0}, accepted{0};
    std::atomic<uint64_t> output_frames{0}, recorded{0}, repeated{0}, event_dropped{0}, stale_results{0}, output_skipped{0};
    std::atomic<uint64_t> rate_skipped{0}, prediction_frames{0}, correction_frames{0}, predicted_boxes{0}, lost_boxes{0};
    std::array<std::atomic<uint64_t>, 3> cores{};
    Distribution decode_ms, queue_ms, preprocess_ms, infer_ms, postprocess_ms, result_ms, output_ms, age_ms, record_ms;
    Distribution tracking_ms, detection_age_ms;
    size_t event_peak = 0;

    Json summary(const ChannelInfo& channel, const QueueStats& queue, const ChannelStatus& status, double seconds) const;
    Json outputEnd(size_t channel) const;
};

struct FrameTiming {
    int64_t sequence;
    double media_ms, due_ms, published_ms;
};

struct FrameOutput {
    int64_t tick;
    double timestamp_ms, emitted_ms, tracking_ms;
    bool duplicate, corrected, record_active;
    size_t predicted, lost;
};

Json runMetadata(const AppConfig& config, const Options& options, size_t channels,
                 const std::array<int, 3>& masks, bool preview, double start, size_t pool_size,
                 size_t event_capacity, size_t history_capacity, double recording_lag_limit_ms,
                 size_t upload_capacity);
Json channelMetadata(Json metadata, const ChannelInfo& channel);
Json detectionEvent(const AppConfig& config, const ChannelInfo& channel, const FrameTiming& frame,
                    const InferResult& result, double began, double prepared, double completed,
                    size_t worker, int mask, bool accepted);
Json trackRows(const AppConfig& config, size_t channel, const std::vector<TrackPrediction>& predictions);
Json frameEvent(const ChannelInfo& channel, const FrameTiming& frame, const FrameOutput& output,
                const TrackerSnapshot* snapshot, Json tracks);
Json resourceEvent(Json sample, double elapsed_ms, std::vector<Json> channels);

class RunSummary {
public:
    RunSummary(const AppConfig& config, const Options& options, const std::string& stop_reason,
               const std::string& fatal_error, double elapsed, double cpu_start);
    void addChannel(const Json& channel, uint64_t inferred, bool output_failed, bool record_failed);
    Json finish(bool fatal, bool eof, double elapsed);

private:
    Json value_;
    uint64_t inferred_ = 0;
};
} // namespace yolo::multi
