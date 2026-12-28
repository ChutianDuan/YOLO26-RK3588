#pragma once

#include "npu/dual_scheduler.h"
#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace yolo {
class YoloEngine;
namespace reid { class OsnetEngine; }
}

namespace yolo::live {

struct DetectionResult {
    DecodedFrame frame;
    InferResult result;
    double detected_ms;
    int core;
    double queued_ms = 0, dispatched_ms = 0;
};

struct OsnetResult {
    reid::Observation observation;
    std::optional<reid::Embedding> embedding;
    double queue_ms;
    double inference_ms;
    double completed_ms;
};

using DualFrameScheduler = DualScheduler<DecodedFrame, DetectionResult>;

class DualNpu {
public:
    struct CoreStats { std::atomic<uint64_t> detections{0}, osnet_runs{0}; };
    struct Callbacks {
        std::function<void(int, const Stamp&)> on_detection;
        std::function<void(OsnetResult)> on_osnet;
        std::function<void(const std::string&)> on_error;
    };

    DualNpu(const AppConfig& config, const std::filesystem::path& osnet_model, bool shared, bool enable_reid,
            unsigned osnet_interval_ms = default_osnet_interval_ms,
            unsigned osnet_queue_depth = default_osnet_queue_depth);
    ~DualNpu();
    DualNpu(const DualNpu&) = delete;
    DualNpu& operator=(const DualNpu&) = delete;

    DualFrameScheduler& scheduler() { return scheduler_; }
    // 回调在 Worker 线程执行，调用方状态要保活到 join() 返回。
    void start(Callbacks callbacks);
    bool running() const { return workers_left_ != 0; }
    const auto& counters() const { return counters_; }
    void join();

private:
    void runWorker(int core, const Callbacks& callbacks);

    const bool reid_enabled_;
    const int core_count_;
    DualFrameScheduler scheduler_;
    std::array<std::unique_ptr<YoloEngine>, 3> engines_;
    std::array<std::unique_ptr<ImagePreprocessor>, 3> preprocessors_;
    std::unique_ptr<reid::OsnetEngine> osnet_;
    std::atomic<int> workers_left_{0};
    std::array<CoreStats, 3> counters_;
    std::vector<std::thread> workers_;
};

}  // namespace yolo::live
