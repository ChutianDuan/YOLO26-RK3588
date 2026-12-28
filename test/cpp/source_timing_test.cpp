#include "camera/single/live_pipeline.h"
#include "camera/common/v4l2_sequence.h"
#include "camera/common/live_media.h"
#include <mpp_task.h>
#include "metrics/live_stats.h"
#include "metrics/source_stats.h"
#include "metrics/stream_stats.h"
#include <array>
#include <iostream>
#include <utility>
#include <limits>
#include <stdexcept>

namespace {
using namespace yolo::live;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void sourceSequence() {
    V4l2Sequence sequence;
    require(sequence.advance(UINT32_MAX - 1) == 1 && sequence.advance(UINT32_MAX) == 1 &&
            sequence.advance(0) == 1 && sequence.value() == 4294967296LL, "lost valid V4L2 wrap");
    require(!sequence.advance(0) && !sequence.advance(UINT32_MAX) && !sequence.advance(0x80000000U) &&
            sequence.value() == 4294967296LL, "invalid sequence moved watermark");
    require(sequence.advance(3) == 3 && sequence.value() == 4294967299LL,
            "invalid gap after V4L2 sequence recovery");
    CameraSourceStats source;
    source.observeTimestamp(1, 0, 1);
    source.sequence_dropped = 1;
    source.gaps = 1;
    source.observeTimestamp(3, 80, 81);
    require(source.counters(3).at("observed_source_fps") == 25 &&
            source.counters(3).at("sequence_dropped") == 1, "duplicate drove up source FPS");
}

void sourceClock() {
    CameraSourceStats source;
    // 开头一个坏包和两次驱动缺序。只有一个时间戳时还不能估算帧率。
    source.corrupt = 1;
    source.gaps = 2;
    require(source.observeTimestamp(2, 1000, 1010), "valid initial timestamp rejected");
    require(source.counters(2).at("observed_source_fps") == 0, "single sample produced a rate");
    // 异常跳到未来、重复、倒退都不能移动时间水位。
    require(!source.observeTimestamp(3, 3600000, 1040) &&
            !source.observeTimestamp(4, 1000, 1080) &&
            !source.observeTimestamp(5, 999, 1120), "bad timestamp entered capture clock");
    ++source.corrupt; // 中间坏包占一个周期，另有一次驱动缺序。
    ++source.gaps;
    require(source.observeTimestamp(7, 1240, 1240), "valid timestamp after clock jump rejected");
    ++source.corrupt;
    source.gaps += 5;
    require(!source.observeTimestamp(9, std::numeric_limits<double>::infinity(), 1500),
            "nonfinite timestamp advanced clock");
    const auto summary = source.counters(9);
    require(summary.at("observed_source_fps") == 25 && summary.at("dequeued") == 9 &&
            summary.at("driver_sequence_gaps") == 8 && summary.at("timestamp_dropped") == 4 &&
            summary.at("corrupt_dropped") == 3, "edge drops or gaps distorted source FPS");
}

void captureWindow() {
    LiveOptions options;
    options.warmup_seconds = 1;
    options.benchmark_seconds = 2;
    options.detect_fps = 12.5;
    options.masks = {1, 1, 1};
    const auto header = LiveStats::metadata({{"source", "paced_replay"}}, yolo::AppConfig{}, options, 3, 1, 1);
    require(header.at("warmup_seconds") == 1 && header.at("benchmark_seconds") == 2 &&
            header.at("detect_fps") == 12.5, "standalone JSONL lost the measurement window");
    require(header.at("detect_rate_policy") == "source_time_bins_jitter_v2",
            "capture sampling policy must distinguish jitter tolerance from legacy timing");
    require(header.at("core_masks") == nlohmann::json::array({1, 1, 1}),
            "explicit worker masks are missing from metadata");
    LiveStats stats;
    require(!stats.captureDeadlineReached(50000, false), "deadline armed before first packet");
    stats.captured(1000, options);
    stats.captured(2000, options);
    stats.captured(3999, options);
    require(!stats.captureDeadlineReached(4999, false) && stats.captureDeadlineReached(5000, false) &&
            !stats.captureDeadlineReached(7499, true) && stats.captureDeadlineReached(7500, true),
            "deadline moved with the last packet or cut off V4L2 error handling");
    stats.captureTimedOut();
    const auto interrupted = stats.summary(options, {}, {}, nullptr);
    require(interrupted.at("status") == "partial" && interrupted.at("stop_reason") == "capture_deadline" &&
            interrupted.at("capture_origin_ms") == 1000 && interrupted.at("capture_last_ms") == 3999 &&
            interrupted.at("window_inputs") == 2, "timeout fabricated the last packet or a full window");

    LiveStats complete;
    complete.captured(1000, options);
    complete.captured(2000, options);
    require(complete.captured(4001, options) == 3.001, "normal boundary arrival was lost");
    const auto full = complete.summary(options, {}, {}, nullptr);
    require(full.at("status") == "completed" && full.at("capture_last_ms") == 4001 &&
            full.at("window_inputs") == 1, "boundary packet counted inside half-open window");
    require(full.at("core_masks") == header.at("core_masks"), "worker masks differ from metadata");

    options.benchmark_seconds = 0;
    options.masks.clear();
    LiveStats unbounded;
    unbounded.captured(1000, options);
    require(!unbounded.captureDeadlineReached(1e12, false), "unbounded capture now times out");
    require(unbounded.summary(options, {}, {}, nullptr).at("core_masks") == nlohmann::json::array(),
            "npu_mode default must not claim a mask override");
}

void outputStop() {
    LiveOptions options;
    options.preview = true;
    options.benchmark_seconds = 0;
    LiveStats stats;
    stats.captured(1000, options);
    stats.outputQueued();
    const auto base = stats.summary(options, {}, {}, nullptr);
    auto completed = base;
    LiveStats::applyStop(completed, "", false, false);
    require(completed == base && completed.at("status") == "completed", "normal EOF was interrupted");
    auto closed = base;
    LiveStats::applyStop(closed, "", false, true);
    require(closed.at("status") == "interrupted" && closed.at("stop_reason") == "preview_closed" &&
            closed.at("frame_count") == 1, "early preview close was counted as complete");
    auto signalled = base;
    LiveStats::applyStop(signalled, "", true, true);
    require(signalled.at("status") == "interrupted" && signalled.at("stop_reason") == "signal",
            "preview hid signal stop");
    for (auto summary : {base, closed}) {
        LiveStats::applyStop(summary, "camera disconnected", true, true);
        require(summary.at("status") == "error" && summary.at("error") == "camera disconnected" &&
                summary.at("stop_reason") == "error", "operator stop hid capture or final writer error");
    }
}

void latencyBounds() {
    LiveStats live;
    StreamStats stream;
    auto compare = [&] {
        const auto decoded = live.summary({}, {}, {}, nullptr).at("timing").at("decode");
        require(decoded == stream.summary(0, 0).at("encoding"), "live and streaming histograms disagree");
        return decoded;
    };
    auto add = [&](double value) {
        live.decoded(value);
        stream.encoding.add(value);
    };
    const auto empty = compare();
    require(empty.at("count") == 0 && empty.at("p50_ms").is_null() && empty.at("p95_ms").is_null() &&
            empty.at("p99_ms").is_null() && empty.at("overflow") == 0, "empty timings invented a percentile");
    add(0);
    require(compare().at("p99_ms") == 0, "a measured zero was lost");
    add(1.01);
    add(4095);
    const auto valid = compare();
    require(valid.at("p50_ms") == 2 && valid.at("p99_ms") == 4095 &&
            valid.at("quantile_resolution_ms") == 1 && valid.at("limit_ms") == 4095 &&
            valid.at("overflow_bin_ms") == 4096 && valid.at("overflow") == 0, "valid timing rounded incorrectly");
    add(5000);
    const auto tail = compare();
    require(tail.at("count") == 4 && tail.at("p50_ms") == 2 &&
            tail.at("p95_ms").is_null() && tail.at("p99_ms").is_null() &&
            tail.at("overflow") == 1 && tail.at("max_ms") == 5000 &&
            tail.at("mean_ms") == (0. + 1.01 + 4095 + 5000) / 4, "overflow distorted timing statistics");
}
}  // namespace

int main() {
    try {
        for (auto [timeout, count] : std::array<std::pair<int, size_t>, 3>{{
                 {MPP_POLL_MAX + 1, 3}, {0, 3}, {1000, 0}}}) {
            try {
                MjpegDecoder decoder(timeout, count);
                throw std::runtime_error("bad decoder parameters passed validation");
            } catch (const std::invalid_argument&) {
                // 必须在分配 DMA-BUF 或调用硬件 API 前失败。
            }
        }
        sourceSequence();
        sourceClock();
        captureWindow();
        outputStop();
        latencyBounds();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
