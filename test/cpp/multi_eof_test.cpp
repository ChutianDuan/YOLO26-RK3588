#include "metrics/multi_stats.h"
#include "metrics/run_stats.h"
#include "video/h264_source.h"
#include "video/multi_video.h"

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace yolo::multi;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void cancelledBeforeOpen() {
    volatile sig_atomic_t signal = 1;
    const auto folder = std::filesystem::temp_directory_path() / ("multi-cancel-" + std::to_string(getpid()));
    const auto missing = folder / "missing.mp4";
    bool interrupted = false;
    try { H264Source unused(missing, &signal); }
    catch (const StartupCancelled&) { interrupted = true; }
    require(interrupted, "cancelled MPP source tried to open a file");
    yolo::AppConfig config;
    config.model_path = "not-opened.rknn";
    config.class_names.resize(config.num_classes, "unused");
    Options options;
    options.preview = "off";
    options.inputs = {missing, missing};
    options.output_dir = folder;
    const auto result = run(config, options, &signal);
    require(result.at("status") == "stopped" && result.at("stop_reason") == "signal" &&
            result.at("startup_cancelled") && result.at("channels").empty() &&
            result.at("inference_count") == 0 && result.at("elapsed_ms") == 0,
            "an interrupted startup reported a measurement");
    {
        std::ifstream summary(folder / "summary.json");
        require(Json::parse(summary) == result && !std::filesystem::exists(folder / "metadata.json"),
                "a startup cancellation needs only its summary");
    }
    bool protected_output = false;
    try { run(config, options, &signal); }
    catch (const std::runtime_error&) { protected_output = true; }
    require(protected_output, "cancellation overwrote an existing output directory");
    std::filesystem::remove(folder / "summary.json");
    std::filesystem::remove(folder);
}

Json channel(uint64_t grabbed, double advertised, bool natural_eof) {
    auto stats = std::make_unique<ChannelStats>();
    stats->grabbed = grabbed;
    // 推理和输出可以丢帧或重复，视频完整性只能按 grab 数判断。
    stats->decoded = grabbed - 1;
    stats->output_frames = grabbed + 1;
    const auto expected = yolo::advertisedFrameCount(advertised);
    if (natural_eof) stats->reachedEof(expected);
    const std::atomic<bool> done{true};
    return stats->summary({0, "input.avi", 128, 96, 25, double(expected)}, {}, {done, "", "", ""}, 1);
}

Json combine(const Json& first, const Json& second, bool eof = true, bool output_error = false) {
    RunSummary summary({}, {}, eof ? "eof" : "duration", "", 1000, cpuSeconds());
    summary.addChannel(first, 1, output_error, false);
    summary.addChannel(second, 1, false, false);
    return summary.finish(false, eof, 1000);
}
}  // namespace

int main() {
    try {
        cancelledBeforeOpen();
        Options options;
        require(!options.beyondWindow(1209, 30.106991789), "unbounded video stopped early");
        options.duration_seconds = .5;
        require(!options.beyondWindow(0, 1) && options.beyondWindow(1, 1), "prefetched frame counted");
        require(!options.beyondWindow(14, 30) && options.beyondWindow(15, 30), "incorrect right boundary");
        require(!options.beyondWindow(15, 30.106991789) && options.beyondWindow(16, 30.106991789),
                "incorrect fractional rate rounding");
        Distribution latency;
        require(latency.json().at("p99_ms").is_null(), "no timings must not imply zero latency");
        latency.add(1.2);
        latency.add(4095.01);
        const auto overflow = latency.json();
        require(overflow.at("p50_ms") == 2 && overflow.at("p99_ms").is_null() &&
                overflow.at("overflow") == 1 && overflow.at("overflow_bin_ms") == 4096,
                "unbounded latency reported as a 4096 ms result");
        const auto good = channel(4, 4, true);
        const auto unknown = channel(4, 0, true);
        const auto stopped = channel(3, 4, false);
        require(!good.at("frame_count_mismatch") && !unknown.at("frame_count_mismatch") &&
                !stopped.at("frame_count_mismatch"), "misreported incomplete input");
        require(combine(good, unknown).at("status") == "completed" &&
                combine(stopped, good, false).at("status") == "stopped", "wrong end status");
        for (const auto frames : {2, 3, 5}) {
            const auto mismatch = channel(frames, 4, true);
            const auto partial = combine(good, mismatch);
            require(mismatch.at("frame_count_mismatch") && partial.at("status") == "partial" &&
                    partial.at("stop_reason") == "frame_count_mismatch",
                    "incomplete channel reported as a completed run");
            require(combine(good, mismatch, true, true).at("status") == "failed",
                    "frame-count warning concealed an output failure");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
