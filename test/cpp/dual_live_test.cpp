#include "metrics/dual_live_stats.h"
#include "npu/dual_scheduler.h"
#include "model/yolo_postprocess.h"
#include "tracking/byte_tracker.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace yolo;
using namespace yolo::reid;
using Scheduler = yolo::live::DualScheduler<int, int>;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void testFramePairing() {
    using live::EncodedFrame;
    using live::FramePairer;
    auto put = [](FramePairer& pairer, int camera, double time, double arrival) {
        EncodedFrame frame{};
        frame.stamp.timestamp_ms = time;
        frame.stamp.arrival_ms = arrival;
        pairer.put(camera, std::move(frame));
    };
    auto expect = [](FramePairer& pairer, double now, uint64_t id, double left, double right) {
        auto pair = pairer.take(now);
        require(pair && (*pair)[0].stamp.timestamp_ms == left && (*pair)[1].stamp.timestamp_ms == right &&
                (*pair)[0].stamp.pair_id == id && (*pair)[1].stamp.pair_id == id,
                "expected nearest pair with original timestamps and shared ID");
        require(!pairer.take(now), "a frame was paired twice");
    };

    FramePairer nearest(10);
    put(nearest, 0, 100, 100);
    put(nearest, 1, 108, 108);
    require(!nearest.take(108), "paired before checking the newer candidate");
    put(nearest, 0, 110, 110);
    expect(nearest, 110, 1, 110, 108);
    put(nearest, 1, 140, 140);
    put(nearest, 0, 145, 145);
    put(nearest, 1, 150, 150);
    expect(nearest, 150, 2, 145, 140); // 等距时保留较早的候选。
    put(nearest, 0, 160, 160);
    require(!nearest.take(199), "flushed before the wait deadline");
    expect(nearest, 200, 3, 160, 150); // 容差边界允许匹配。
    put(nearest, 1, 230, 230);
    put(nearest, 0, 225, 279);
    require(!nearest.take(279), "flushed before either arrival reached the wait deadline");
    expect(nearest, 280, 4, 225, 230); // 较早到达的一路决定等待上限。
    require(nearest.stats().dropped[0] == 1 && nearest.stats().max_skew_ms == 10, "incorrect sync statistics");

    FramePairer drift(10);
    for (int i = 0; i < 16; ++i) {
        const double left = 1000 + i * 60, right = left + i;
        put(drift, 1, right, right);
        put(drift, 0, left, right);
        if (i <= 10) expect(drift, right + 50, i + 1, left, right);
        else {
            require(!drift.take(right), "out-of-tolerance pair admitted as drift grew");
            require(!drift.take(right + 50), "expired unmatched frame was reused");
        }
    }
    require(drift.stats().matched == 11 && drift.stats().dropped == std::array<uint64_t, 2>{5, 5},
            "drift drops were not counted for both cameras");

    FramePairer eof(10);
    put(eof, 1, 500, 500);
    put(eof, 1, 510, 510);
    put(eof, 1, 520, 520);
    require(eof.stats().dropped[1] == 1, "sync queue exceeded its bound");
    put(eof, 0, 521, 521);
    require(!eof.take(521), "paired before waiting for the closer candidate or EOF");
    eof.finish(1);
    expect(eof, 521, 1, 521, 520);
    put(eof, 0, 550, 550);
    require(!eof.take(550) && eof.stats().dropped == std::array<uint64_t, 2>{1, 2},
            "EOF failed to release unmatched frames");
}

Observation observation(int camera, int id, double timestamp) {
    return {camera, id, 7, 6, timestamp, 2, {0, 0.8F, 0, 0, 32, 64}};
}

Feature feature(int camera, int id, double timestamp, size_t dimension = 0) {
    Embedding embedding{};
    embedding[dimension] = 1;
    return {observation(camera, id, timestamp), embedding, 0, 0};
}

void testScheduler() {
    Scheduler scheduler(true, true);
    scheduler.putFrame(0, 90, 10);
    scheduler.putFrame(0, 100, 10);
    scheduler.putFrame(1, 200, 10);
    auto frame = [&](int core, double now) {
        const auto job = scheduler.tryTake(core, now);
        require(job && std::holds_alternative<Scheduler::DetectionJob>(*job), "expected detection job");
        return std::get<Scheduler::DetectionJob>(*job);
    };
    const auto a = frame(0, 20);
    const auto b = frame(1, 20);
    require(a.camera == 0 && a.frame == 100 && b.camera == 1 && b.frame == 200, "latest frame or fairness");
    scheduler.putFrame(0, 101, 22);
    const auto c = frame(2, 25);
    require(c.camera == 0 && c.order == a.order + 1, "second outstanding detection");
    scheduler.putFrame(0, 102, 26);
    require(!scheduler.tryTake(2, 30), "third outstanding detection escaped bound");
    scheduler.complete(0, c.order, 101);
    auto result = std::async(std::launch::async, [&] { return scheduler.takeResult(0); });
    const bool waits_for_first = result.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout;
    scheduler.complete(0, a.order, 100);
    require(waits_for_first && result.get() == 100, "out-of-order tracker correction");
    scheduler.finishResult(0);
    require(scheduler.takeResult(0) == 101, "second correction missing");
    scheduler.finishResult(0);
    scheduler.complete(1, b.order, 200);
    require(scheduler.takeResult(1) == 200, "other channel result missing");
    scheduler.finishResult(1);

    for (int id = 1; id <= 9; ++id) scheduler.putCrop({observation(0, id, 30), {}, 34});
    require(scheduler.stats(0).replaced == 1 && scheduler.stats(0).crop_replaced == 1, "queue bound accounting");
    const auto aged_yolo = frame(2, 60);
    require(aged_yolo.frame == 102, "old YOLO work must take priority");
    const auto crop = scheduler.tryTake(2, 61);
    require(crop && std::get<Scheduler::Crop>(*crop).observation.local_id == 2, "oldest crop not evicted");
    require(!scheduler.tryTake(2, 62), "OSNet dispatched before its time slot");
    scheduler.finishCrop();
    require(!scheduler.wantsCrop(0, 2, 500) && scheduler.wantsCrop(0, 2, 1030), "per-track sample interval");
    require(!scheduler.tryTake(2, 531) && scheduler.stats(0).crop_expired == 7, "stale crops not dropped");
    scheduler.cancel();
    require(!scheduler.take(0) && !scheduler.takeResult(0), "cancellation failed to release waiters");

    Scheduler dedicated(false, true);
    dedicated.putFrame(1, 31, 0);
    require(!dedicated.tryTake(0, 1) && !dedicated.tryTake(2, 1), "dedicated cores stole a detection");
    const auto job = dedicated.tryTake(1, 1);
    require(job && std::get<Scheduler::DetectionJob>(*job).frame == 31, "dedicated core assignment");
    dedicated.finishInput(0);
    dedicated.finishInput(1);
    dedicated.finishCrops();
    require(!dedicated.take(2), "normal ReID EOF did not drain");
}

void testStatsWindow() {
    live::DualLiveOptions options;
    options.warmup_seconds = 1;
    options.benchmark_seconds = 1;
    live::DualLiveStats stats(1000, options.warmup_seconds, options.benchmark_seconds);
    auto observe = [&](int camera, double timestamp_ms) {
        live::DetectionResult detection{};
        detection.frame.stamp.timestamp_ms = timestamp_ms;
        detection.frame.stamp.pair_id = 7;
        detection.detected_ms = timestamp_ms + 100;
        stats.captured(camera, timestamp_ms);
        stats.inferred(camera, detection.frame.stamp);
        stats.corrected(camera, detection);
        return stats.detectionEvent(camera, detection, {}, {}, detection.detected_ms, detection.detected_ms);
    };
    for (int camera = 0; camera < 2; ++camera) {
        require(observe(camera, 1999).at("counted") == false, "warmup frame was counted");
        for (int frame = 0; frame < 30; ++frame) {
            const auto event = observe(camera, 2000 + frame * 33);
            require(event.at("counted") == true && event.at("detections").empty() && event.at("pair_id") == 7,
                    "window must count and identify completed zero-target frames");
        }
        require(observe(camera, stats.endMs()).at("counted") == false, "window end must be exclusive");
    }
    const live::FramePairer::Stats pairing{{2, 3}, 30, 9.5};
    const auto summary = stats.summary(options, "duration", "", 0, {}, pairing);
    require(summary.at("thresholds_passed") == true, "valid dual-camera benchmark did not pass");
    require(summary.at("frame_sync").at("matched_pairs") == 30 && summary.at("frame_sync").at("max_skew_ms") == 9.5 &&
            summary.at("channels").at(0).at("sync_dropped") == 2 &&
            summary.at("channels").at(1).at("sync_dropped") == 3, "summary lost pair statistics");
    for (const auto& channel : summary.at("channels")) {
        require(channel.at("valid_source_frames") == 30 && channel.at("inferred") == 30 &&
                channel.at("corrected") == 30 && channel.at("detection_fps") == 30.0 &&
                channel.at("capture_to_detection_ms").at("p99") == 100,
                "summary must include window frames completed during drain");
    }
}

void testTrackAndCrop() {
    ByteTracker tracker;
    const std::vector<Detection> detections{{0, 0.2F, 90, 90, 110, 125}, {0, 0.9F, 8, 9, 39, 72}};
    std::vector<DetectionMatch> matches;
    tracker.updateAt(detections, 0, 1000, &matches);
    require(matches.size() == 1 && matches[0].detection_index == 1, "tracker did not return original detection index");
    const int id = matches[0].track_id;
    tracker.updateAt({{0, 0.4F, 9, 9, 40, 72}}, 1, 1033, &matches);
    require(matches.size() == 1 && matches[0].track_id == id && matches[0].detection_index == 0, "low-score match index");
    tracker.updateAt({}, 2, 1066, &matches);
    require(matches.empty(), "prediction reported a real detection index");

    const auto crop = cropRegion(detections[1], 128, 128);
    require(crop == cv::Rect(8, 9, 31, 63), "original detection crop geometry");
    cv::Mat bgr(128, 128, CV_8UC3, cv::Scalar(30, 40, 50));
    bgr(crop).setTo(cv::Scalar(11, 22, 33));
    cv::Mat resized, rgb;
    prepareCrop(bgr, crop, resized, rgb);
    require(rgb.cols == 128 && rgb.rows == 256 && rgb.isContinuous(), "invalid OSNet crop shape");
    require(rgb.at<cv::Vec3b>(255, 127) == cv::Vec3b(33, 22, 11), "incorrect crop pixels or channel order");
    auto clipped = detections[1];
    clipped.visible_fraction = 0.49F;
    require(cropRegion(clipped, 128, 128).empty(), "clipped crop accepted");
}

void testAssociation() {
    Embedding invalid{};
    require(!normalize(invalid), "zero embedding accepted");
    invalid[0] = std::numeric_limits<float>::infinity();
    require(!normalize(invalid), "non-finite embedding accepted");
    invalid[0] = 4;
    require(normalize(invalid) && invalid[0] == 1, "incorrect L2 normalization");
    Associator associator;
    associator.observe(0, 1, 1010);
    associator.observe(1, 1, 1020);
    associator.observe(1, 2, 1030);
    auto batch = associator.apply({feature(0, 1, 1010), feature(1, 1, 1020), feature(1, 2, 1030, 22)}, 1100);
    require(batch.size() == 3 && batch[0].global_id == batch[1].global_id && batch[2].global_id != batch[1].global_id,
        "overlap, different person or one-to-one assignment");
    const auto original = batch[0].global_id;
    associator.observe(1, 8, 1110);
    batch = associator.apply({feature(1, 8, 1110)}, 1200);
    require(batch.size() == 1 && batch[0].global_id != original && associator.globalId(1, 1, 1200) == original,
        "a second live track obtained a global ID already occupied in its camera");
    associator.observe(0, 1, 1600);
    // Seen at 1600 does not refresh the appearance measured at 1010.
    // Keep the negative control and exercise a real recent crop separately.
    auto stale = associator;
    stale.observe(1, 3, 4510);
    require(stale.apply({feature(1, 3, 4510)}, 4600).at(0).global_id != original,
        "stale appearance matched via fresh detection timestamp");
    require(associator.apply({feature(0, 1, 1600)}, 1700).at(0).global_id == original,
        "recent sample lost a valid binding");
    associator.observe(1, 3, 4510);
    batch = associator.apply({feature(1, 3, 4510)}, 4600);
    require(batch.size() == 1 && batch[0].global_id == original, "short handoff was not recovered");
    associator.observe(0, 4, 7600);
    batch = associator.apply({feature(0, 4, 7600)}, 7700);
    require(batch.size() == 1 && batch[0].global_id != original, "stale handoff was merged");
    require(associator.apply({feature(0, 1, 1200)}, 7700).empty(), "late feature resurrected a stale track");
}

// Full two-stage ordering followed by per-class thresholds matches the original decoder.
void testPostprocess() {
    constexpr size_t anchors = 8400;
    constexpr int classes = 80;
    AppConfig config;
    config.num_classes = classes;
    config.class_conf_thresholds.assign(classes, -1);
    config.class_conf_thresholds[0] = 0.2F;
    config.class_conf_thresholds[3] = 0.73F;
    TensorInput input;
    input.image_width = 10000;
    input.image_height = 600;
    std::vector<float> scores(anchors * classes), boxes(anchors * 4);
    std::minstd_rand generator(41);
    for (auto& score : scores) score = (generator() % 101) / 100.F;
    for (size_t i = 0; i < scores.size(); i += 11) scores[i] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < scores.size(); i += 17) scores[i] = 1.01F;
    for (size_t i = 0; i < anchors; ++i) {
        boxes[i] = float(i);
        boxes[i + anchors] = -10;
        boxes[i + anchors * 2] = float(i + 10);
        boxes[i + anchors * 3] = 30;
    }
    std::vector<size_t> order(anchors);
    std::vector<float> maxima(anchors, -1);
    std::iota(order.begin(), order.end(), 0);
    auto valid = [](float score) { return std::isfinite(score) && score >= 0 && score <= 1 ? score : -1.F; };
    for (size_t i = 0; i < anchors; ++i)
        for (int cls = 0; cls < classes; ++cls) maxima[i] = std::max(maxima[i], valid(scores[cls * anchors + i]));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return maxima[a] > maxima[b]; });
    struct Entry { int cls; size_t anchor; float score; };
    std::vector<Entry> expected;
    for (size_t i = 0; i < 300; ++i)
        for (int cls = 0; cls < classes; ++cls) expected.push_back({cls, order[i], valid(scores[cls * anchors + order[i]])});
    std::stable_sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    expected.resize(300);
    expected.erase(std::remove_if(expected.begin(), expected.end(), [&](auto row) {
        const auto threshold = config.class_conf_thresholds[row.cls];
        return row.score < (threshold >= 0 ? threshold : config.conf_threshold);
    }), expected.end());
    YoloPostprocessScratch scratch;
    const auto actual = decodeYolo26(boxes.data(), scores.data(), anchors, input, config, &scratch);
    require(actual.size() == expected.size(), "optimized Top-K changed detection count");
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto& d = actual[i];
        const auto& e = expected[i];
        require(d.class_id == e.cls && d.score == e.score && d.x1 == float(e.anchor) && d.x2 == float(e.anchor + 10) &&
            d.y1 == 0 && d.y2 == 30 && d.visible_fraction == 0.75F, "optimized Top-K changed the contents or ordering");
    }
    std::fill(scores.begin(), scores.end(), 0.01F);
    require(decodeYolo26(boxes.data(), scores.data(), anchors, input, config, &scratch).empty(), "scratch retained stale detections");
}
}  // namespace

int main() {
    try {
        testFramePairing();
        testScheduler();
        testStatsWindow();
        testTrackAndCrop();
        testAssociation();
        testPostprocess();
        std::cout << "dual-camera CPU checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
