#include "camera/single/live_pipeline.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace std::chrono_literals;
using namespace yolo::live;
using Json = nlohmann::json;
namespace fs = std::filesystem;

template<class Ready> void waitFor(Ready ready, const char* reason) {
    const auto deadline = std::chrono::steady_clock::now() + 4s;
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error(reason);
        std::this_thread::sleep_for(1ms);
    }
}

// 只交付真实回放的前两帧。下一次采集等待输出上限触发停止，通知两个
// 已领取任务的 Worker 继续。这样可以稳定复现截止与按序提交的竞态。
class TwoFrames final : public FrameSource {
public:
    explicit TwoFrames(const char* manifest) : source_(replaySource(manifest, false)) {}
    Json info() const override { return source_->info(); }
    Json counters() const override { return source_->counters(); }
    void stop() override {
        if (fail_stop) throw CaptureIoError("MJPEG stop: VIDIOC_STREAMOFF: injected failure");
    }
    std::optional<EncodedFrame> next(const std::atomic<bool>& stop) override {
        if (sent_ < 2) {
            auto packet = source_->next(stop);
            if (!packet) throw std::runtime_error("need at least two real JPEG frames");
            ++sent_;
            return packet;
        }
        waiting = true;
        waitFor([&] { return stop.load(); }, "output limit did not stop capture");
        stopped = true;
        return {};
    }
    std::atomic<bool> waiting{false}, stopped{false};
    bool fail_stop = false;
private:
    std::unique_ptr<FrameSource> source_;
    int sent_ = 0;
};

void check(const char* manifest, const fs::path& path, bool inject_error, bool fail_stop) {
    const auto config = yolo::loadAppConfig(YOLO_STOP_CONFIG);
    TwoFrames source(manifest);
    source.fail_stop = fail_stop;
    LiveOptions options;
    options.output = path.string();
    options.masks = {1, 2};
    options.preview = options.stabilize = false;
    options.ordered = options.unpaced = true;
    options.queue_policy = "fifo";
    options.max_frames = 1;
    std::atomic<unsigned> started{0};
    LiveCallbacks callbacks;
    callbacks.before_output = [&] {
        waitFor([&] { return started == 2 && source.waiting; }, "capture or workers missed stop barrier");
    };
    callbacks.before_infer = [&](int worker) {
        ++started;
        waitFor([&] { return source.stopped.load(); }, "capture did not reach stop barrier");
        const auto id = yolo::trace::currentFrame();
        if (inject_error && (id ? id == 1 : worker == 0))
            throw std::runtime_error("injected failure during ordered drain");
    };
    const auto summary = runLive(source, config, options, nullptr, callbacks);
    if (summary.contains("shutdown_error") != fail_stop)
        throw std::runtime_error("incorrect shutdown error accounting: " + summary.dump());
    if (inject_error) {
        if (summary.at("status") != "error" || summary.at("error") != "injected failure during ordered drain")
            throw std::runtime_error("failed to cancel ordered drain: " + summary.dump());
        return;
    }
    if (fail_stop && (summary.at("error_kind") != "capture_shutdown" ||
                      summary.at("retryable_capture_error") != false || summary.at("error") != summary.at("shutdown_error")))
        throw std::runtime_error("shutdown failure must not restart completed capture: " + summary.dump());
    if (summary.at("status") != (fail_stop ? "error" : "completed") || summary.at("frame_count") != 1 ||
        summary.at("inference_count") != 2 || summary.at("accepted_results") != 2)
        throw std::runtime_error("lost a dispatched inference: " + summary.dump());
    std::ifstream events(path);
    unsigned detections = 0;
    bool saved_summary = false;
    for (std::string line; std::getline(events, line); ) {
        const auto row = Json::parse(line);
        if (row.at("type") == "summary") saved_summary = row == summary;
        if (row.at("type") == "detection" && row.at("frame_id") != ++detections)
            throw std::runtime_error("detections not submitted in source order");
    }
    if (detections != 2 || !saved_summary) throw std::runtime_error("missing ordered detection event or summary");
}
}  // namespace

int main() {
    const auto* manifest = std::getenv("YOLO_TEST_MJPEG");
    if (!manifest || !*manifest) {
        std::cout << "set YOLO_TEST_MJPEG to a replay manifest with at least two 800x600 frames\n";
        return 77;
    }
    char directory[] = "/tmp/replay-ordered-stop-XXXXXX";
    if (!mkdtemp(directory)) return 1;
    const auto output = fs::path(directory) / "events.jsonl";
    try {
        for (const bool fail_stop : {false, true}) {
            for (const bool fault : {false, true}) {
                check(manifest, output, fault, fail_stop);
                fs::remove(output);
            }
        }
        fs::remove(directory);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << " (output " << output << ")\n";
        return 1;
    }
}
