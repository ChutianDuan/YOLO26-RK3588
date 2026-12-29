#include "camera/dual/frame_pairer.h"
#include "metrics/dual_live_stats.h"

#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <pthread.h>
#include <stdexcept>
#include <utility>

namespace {
using namespace yolo::live;
using Scheduler = DualScheduler<int, int>;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

EncodedFrame packet(double time, uint64_t id) {
    EncodedFrame p;
    p.stamp.timestamp_ms = time;
    p.stamp.arrival_ms = time + 0.2;
    p.stamp.frame_id = id;
    return p;
}

void pairing() {
    FramePairer sync(10);
    sync.put(0, packet(0, 1));
    sync.put(1, packet(9, 1));
    require(!sync.take(10), "matched before checking the next candidate");
    sync.put(0, packet(10, 2));
    const auto first = sync.take(11);
    require(first && first->at(0).stamp.frame_id == 2 && first->at(1).stamp.frame_id == 1 &&
            first->at(0).stamp.pair_id == 1 && first->at(1).stamp.pair_id == 1 &&
            first->at(0).stamp.paired_ms == 11 && first->at(1).stamp.pair_skew_ms == 1 &&
            sync.stats().superseded[0] == 1, "incorrect nearest pair or timing metadata");
    sync.put(0, packet(30, 3));
    sync.put(1, packet(40, 2));
    require(!sync.take(80.1), "ended before the 50 ms wait limit");
    const auto boundary = sync.take(80.3);
    require(boundary && boundary->at(0).stamp.pair_id == 2 && !sync.take(81),
            "lost or reused an exact-tolerance pair");
    sync.put(0, packet(100, 4));
    sync.put(1, packet(111, 3));
    require(!sync.take(112) && !sync.take(163) && sync.stats().outside_tolerance[0] == 1 &&
            sync.stats().timeout[1] == 1, "drift exceeded tolerance or retained an expired packet");
    for (unsigned i = 0; i < 3; ++i) sync.put(0, packet(200 + i, 5 + i));
    require(sync.waiting(0) == FramePairer::queue_depth && sync.stats().overflow[0] == 1,
            "synchronizer retained more packets than allowed");
    sync.finish(1);
    require(!sync.take(207) && !sync.waiting(0) && sync.stats().unpaired_eof[0] == 2,
            "EOF did not release unpaired frames");
    const auto skew = sync.stats().skew.summary();
    require(skew.at("count") == 2 && skew.at("p50") == 1.0 && skew.at("p99") == 10.0,
            "skew histogram counts rejected candidates");

    FramePairer tie(10);
    tie.put(1, packet(140, 1));
    tie.put(0, packet(145, 1));
    tie.put(1, packet(150, 2));
    const auto earlier = tie.take(151);
    require(earlier && earlier->at(1).stamp.timestamp_ms == 140 && tie.waiting(1) == 1,
            "equal gaps did not retain the earlier candidate");
    auto late = packet(146, 2);
    late.stamp.arrival_ms = 199;
    tie.put(0, std::move(late));
    require(!tie.take(200) && tie.take(201) && !tie.take(202),
            "earlier arrival must bound the pair wait even if its source timestamp is later");

    FramePairer drift(10);
    for (int i = 0; i < 16; ++i) {
        const double left = 1000 + i * 60, right = left + i;
        drift.put(1, packet(right, i));
        drift.put(0, packet(left, i));
        const auto pair = drift.take(right + 51);
        require(bool(pair) == (i <= 10) && (!pair || (pair->at(0).stamp.timestamp_ms == left &&
                pair->at(1).stamp.timestamp_ms == right)) && !drift.take(right + 51),
                "drift changed source times or reused an expired frame");
    }
    require(drift.stats().matched == 11 && drift.stats().max_skew_ms == 10 &&
            drift.stats().dropped == std::array<uint64_t, 2>{5, 5}, "drift drop accounting");
    FramePairer eof(10);
    eof.put(1, packet(520, 1));
    eof.put(0, packet(521, 1));
    require(!eof.take(522), "premature match before EOF");
    eof.finish(1);
    require(eof.take(522) && !eof.take(523), "EOF did not flush the last eligible pair");

    FramePairer cancelled(0);
    cancelled.put(1, packet(1, 1));
    cancelled.cancel();
    require(!cancelled.waiting(1), "cancellation retained a packet");
}

void queues() {
    std::shared_ptr<int> survivor;
    {
        yolo::ReusableSlot<int> slot;
        slot.initialize(86);
        auto first = slot.tryAcquire();
        auto peer = first;
        first.reset();
        require(!slot.tryAcquire() && *peer == 86, "reused a slot while a consumer retained it");
        auto release = std::async(std::launch::async, [p = std::move(peer)]() mutable {
            *p = 87;
            p.reset();
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            survivor = slot.tryAcquire();
        } while (!survivor && std::chrono::steady_clock::now() < deadline);
        require(survivor && *survivor == 87, "last release did not publish writes");
        release.get();
    }
    require(*survivor == 87, "pool destruction invalidated an outstanding lease");

    LatestSlot<std::shared_ptr<int>> latest;
    std::weak_ptr<int> old;
    {
        auto first = std::make_shared<int>(1);
        old = first;
        latest.put(std::move(first));
    }
    latest.put(std::make_shared<int>(2));
    require(old.expired() && latest.size() == 1 && latest.dropped() == 1, "replaced frame lease leaked");
    latest.finish();
    require(**latest.take() == 2 && !latest.take(), "EOF dropped the pending latest frame");

    Scheduler shared(true, true);
    shared.putFrame(0, 10, 0);
    shared.putFrame(0, 11, 1);
    shared.putFrame(1, 21, 1);
    auto take = [&](int core, double now) {
        auto job = shared.tryTake(core, now);
        require(job && std::holds_alternative<Scheduler::DetectionJob>(*job), "missing detection");
        return std::get<Scheduler::DetectionJob>(*job);
    };
    const auto a = take(0, 2);
    const auto b = take(1, 2);
    require(a.frame == 11 && b.frame == 21 && shared.snapshot(0).stats.replaced == 1,
            "stale frame admitted or channel starved");
    shared.putFrame(0, 12, 3);
    const auto c = take(2, 4);
    require(c.camera == 0 && c.order == a.order + 1, "shared worker changed dispatch order");
    shared.putFrame(0, 13, 5);
    require(!shared.tryTake(0, 6) && shared.snapshot(0).outstanding == 2,
            "exceeded outstanding detection credit");
    shared.complete(0, c.order, c.frame);
    auto first = std::async(std::launch::async, [&] { return shared.takeResult(0); });
    shared.complete(1, b.order, b.frame);
    require(shared.takeResult(1) == 21, "late result blocked the other tracker");
    shared.finishResult(1);
    const bool waited = first.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout;
    shared.complete(0, a.order, a.frame);
    if (first.wait_for(std::chrono::seconds(1)) != std::future_status::ready) shared.cancel();
    require(waited && first.get() == 11, "out-of-order correction or missing tracker wakeup");
    shared.finishResult(0);
    require(shared.takeResult(0) == 12, "correction skipped a sequence");
    shared.finishResult(0);
    for (int i = 1; i <= 9; ++i) {
        yolo::reid::Observation obs{0, i, 10, 10, 10.0, 0, {}};
        shared.putCrop({obs, {}, 12});
    }
    require(shared.snapshot(0).crops == 8 && shared.stats(0).crop_replaced == 1,
            "OSNet queue did not evict oldest crop");
    require(take(2, 39).frame == 13, "aged YOLO lost priority to OSNet");
    const auto crop = shared.tryTake(2, 40);
    require(crop && std::get<Scheduler::Crop>(*crop).observation.local_id == 2,
            "evicted crop was dispatched");
    shared.finishCrop();
    require(!shared.tryTake(2, 41) && !shared.tryTake(2, 511) && shared.stats(0).crop_expired == 7,
            "rate limit or stale-crop cleanup failed");
    auto consumer = std::async(std::launch::async, [&] { return shared.takeResult(1); });
    shared.cancel();
    require(consumer.wait_for(std::chrono::seconds(1)) == std::future_status::ready && !consumer.get(),
            "cancellation failed to unblock correction");
    require(!shared.take(0) && !shared.takeResult(0), "cancelled work was still accessible");

    Scheduler dedicated(false, false);
    dedicated.putFrame(1, 123, 1);
    require(!dedicated.wantsCrop(1, 1, 1) && !dedicated.tryTake(0, 2) && !dedicated.tryTake(2, 2) &&
            dedicated.tryTake(1, 2), "dedicated schedule or disabled ReID misrouted a job");
}

// 两个名额占满后再到的末帧必须等校正归还名额，且不能依赖下一帧来唤醒。
void drainAtCapacity() {
    for (bool shared : {false, true}) {
        Scheduler scheduler(shared, true);
        for (int i = 0; i < 2; ++i) {
            scheduler.putFrame(0, i, 0);
            require(scheduler.tryTake(0, 1).has_value(), "failed to occupy a detection slot");
        }
        scheduler.putFrame(0, 2, 2);
        scheduler.finishInput(0);
        scheduler.finishInput(1);
        auto worker = std::async(std::launch::async, [&] { return scheduler.take(0); });
        scheduler.complete(0, 0, 0);
        require(scheduler.takeResult(0) == 0, "missing first result");
        const bool full = worker.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout;
        scheduler.finishResult(0);
        if (worker.wait_for(std::chrono::seconds(1)) != std::future_status::ready) scheduler.cancel();
        const auto last = worker.get();
        require(full && last && std::get<Scheduler::DetectionJob>(*last).frame == 2,
                "credit release failed to dispatch the final frame");
        scheduler.complete(0, 2, 2);
        scheduler.complete(0, 1, 1);
        for (int i : {1, 2}) {
            require(scheduler.takeResult(0) == i, "wrapped result slot lost ordering");
            scheduler.finishResult(0);
        }
        scheduler.finishCrops();
        require(!scheduler.takeResult(0) && !scheduler.take(0) && !scheduler.take(2), "EOF did not drain");
    }
}

void osnetDispatch() {
    auto crop = [](int camera, int local) -> Scheduler::Crop {
        return {{camera, local, 1, 1, 1000., 0, {}}, {}, 1000.};
    };
    auto checkInterval = [&](Scheduler& scheduler, unsigned interval) {
        scheduler.putCrop(crop(0, 7));
        scheduler.putCrop(crop(1, 8));
        require(!scheduler.tryTake(0, 1000), "OSNet ran outside Core 2");
        const auto first = scheduler.tryTake(2, 1000);
        require(first && std::get<Scheduler::Crop>(*first).observation.camera_id == 0,
                "first crop was delayed");
        scheduler.finishCrop();
        require(!scheduler.tryTake(2, 1000. + interval - .01), "per-camera throttling bypassed the shared interval");
        const auto second = scheduler.tryTake(2, 1000. + interval);
        require(second && std::get<Scheduler::Crop>(*second).observation.camera_id == 1,
                "crop missed its dispatch deadline or expired at the inclusive TTL");
        scheduler.finishCrop();
        require(!scheduler.wantsCrop(0, 7, 1999) && scheduler.wantsCrop(0, 7, 2000),
                "OSNet dispatch interval changed the per-person sampling period");
    };
    Scheduler original(true, true);
    checkInterval(original, 100);
    for (const unsigned interval : {20U, 47U, 100U, 500U}) {
        for (const bool shared : {false, true}) {
            Scheduler scheduler(shared, true, interval);
            checkInterval(scheduler, interval);
        }
    }
    for (const unsigned invalid : {0U, 19U, 501U, std::numeric_limits<unsigned>::max()}) {
        bool rejected = false;
        try { Scheduler scheduler(true, true, invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "invalid native OSNet interval accepted");
    }
    Scheduler priority(true, true, 20);
    priority.putCrop(crop(0, 7));
    priority.putFrame(0, 42, 967);
    const auto job = priority.tryTake(2, 1000);
    require(job && std::get<Scheduler::DetectionJob>(*job).frame == 42, "33 ms YOLO priority changed");
    require(!priority.tryTake(2, 1500.01) && priority.stats(0).crop_expired == 1, "crop TTL changed");

    DualLiveOptions options;
    require(options.osnet_interval_ms == 100 && options.osnet_queue_depth == 8, "legacy OSNet default changed");
    options.osnet_interval_ms = 47;
    options.osnet_queue_depth = 3;
    DualLiveStats stats(1000, 0, 1);
    const auto meta = stats.metadata(yolo::AppConfig{}, options, {});
    const auto summary = stats.summary(options, "eof", "", 0, {}, {});
    require(meta.at("osnet_interval_ms") == 47 && summary.at("osnet_interval_ms") == 47 &&
            meta.at("osnet_queue_depth") == 3 && summary.at("osnet_queue_depth") == 3 &&
            meta.at("association_batch_ms") == 100 && summary.at("association_batch_ms") == 100 &&
            meta.at("association_max_wait_ms") == 500,
            "dispatch policy was omitted or changed the association window");
}

void osnetQueue() {
    auto crop = [](int camera, int local, double source, double queued) -> Scheduler::Crop {
        return {{camera, local, 1, 1, source, 0, {}}, {}, queued};
    };
    for (unsigned depth = 1; depth <= 8; ++depth) {
        Scheduler scheduler(true, true, 20, depth);
        scheduler.putCrop(crop(1, 1, 1000, 1000));
        for (int id = 1; id <= static_cast<int>(depth) + 1; ++id)
            scheduler.putCrop(crop(0, id, 1000, 1000));
        const auto left = scheduler.snapshot(0);
        const auto right = scheduler.snapshot(1);
        require(left.crop_capacity == depth && left.crops == depth && left.stats.crop_replaced == 1 &&
                right.crop_capacity == depth && right.crops == 1 && right.stats.crop_replaced == 0,
                "OSNet queue depth must apply independently per camera");
        const auto first = scheduler.tryTake(2, 1000);
        require(first && std::get<Scheduler::Crop>(*first).observation.local_id == 2,
                "RGB queue depth changed FIFO eviction");
        scheduler.finishCrop();
        const auto second = scheduler.tryTake(2, 1020);
        require(second && std::get<Scheduler::Crop>(*second).observation.camera_id == 1,
                "RGB queue depth changed round-robin scheduling");
        scheduler.finishCrop();
    }
    for (unsigned depth : {0U, 9U, std::numeric_limits<unsigned>::max()}) {
        bool rejected = false;
        try { Scheduler scheduler(true, true, 100, depth); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "invalid OSNet queue depth accepted");
    }
    Scheduler disabled(true, false, 100, 4);
    require(disabled.snapshot(0).crop_capacity == 0, "disabled ReID advertised active RGB slots");

    Scheduler scheduler(true, true, 100, 1);
    auto old = crop(0, 7, 1000, 1050);
    old.pending = std::make_shared<yolo::reid::PendingCrops>();
    std::weak_ptr<const yolo::reid::PendingCrops> token = old.pending;
    scheduler.putCrop(std::move(old));
    require(!scheduler.wantsCrop(0, 7, 1450, 1500) && !token.expired(),
            "duplicate suppression released a valid crop at the inclusive TTL");
    require(scheduler.wantsCrop(0, 7, 1450, 1500.01) && token.expired(),
            "expired crop blocked a fresh observation or held the previous batch open");
    scheduler.putCrop(crop(0, 7, 1450, 1510));
    scheduler.putCrop(crop(0, 7, 1900, 1951));
    scheduler.putCrop(crop(0, 8, 2350, 2401));
    const auto fresh = scheduler.tryTake(2, 2401);
    require(fresh && std::get<Scheduler::Crop>(*fresh).observation.local_id == 8 &&
            scheduler.stats(0).crop_expired == 3 && scheduler.stats(0).crop_replaced == 0,
            "expired full queue blocked a new sample or counted expiry as eviction");
    scheduler.finishCrop();
}

void accounting() {
    yolo::MillisecondHistogram<100, 10> distribution;
    require(distribution.summary().at("p95").is_null(), "empty histogram invented a measurement");
    distribution.add(1.01);
    distribution.add(118);
    distribution.add(std::numeric_limits<double>::quiet_NaN());
    const auto tail = distribution.summary();
    require(tail.at("p50") == 1.1 && tail.at("p95").is_null() && tail.at("overflow") == 1,
            "overflow disguised as a latency bound");

    DualLiveOptions options;
    options.warmup_seconds = 1;
    options.benchmark_seconds = 1;
    options.preview = true;
    DualLiveStats stats(1000, 1, 1);
    require(!stats.captureDeadlineReached(2999, true) && stats.captureDeadlineReached(3000, true) &&
            !stats.captureDeadlineReached(3000, false) && !stats.captureDeadlineReached(6499, false) &&
            stats.captureDeadlineReached(6500, false),
            "camera cutoff preempted V4L2 timeouts or changed the replay cutoff");
    const DualLiveStats untimed(1000, 0, 0);
    require(!untimed.captureDeadlineReached(1e12, true) && !untimed.captureDeadlineReached(1e12, false),
            "untimed input was interrupted by a capture deadline");
    for (int id = 0; id < 2; ++id) {
        for (int index = -1; index <= 30; ++index) {
            DetectionResult d{};
            auto& stamp = d.frame.stamp;
            stamp.timestamp_ms = 2000 + index * 1000.0 / 30;
            stamp.pair_id = index + 2;
            stamp.pair_skew_ms = 1.2;
            d.detected_ms = stamp.timestamp_ms + 111;
            d.result.infer_ms = 35.02;
            stats.captured(id, stamp.timestamp_ms);
            stats.previewed(id, stamp.timestamp_ms, index % 2 == 0);
            stats.inferred(id, stamp);
            stats.corrected(id, d, 0.77);
            const auto event = stats.detectionEvent(id, d, {}, {}, d.detected_ms, d.detected_ms + 0.77);
            require(event.at("counted") == (index >= 0 && index < 30) && event.at("detections").empty() &&
                    event.at("pair_id") == stamp.pair_id && event.at("pair_skew_ms") == 1.2,
                    "zero-detection event window or timing changed");
        }
    }
    const auto expire = [&](size_t n) {
        for (int i = 0; i < 100000; ++i) stats.cropBatchExpired(0, n);
    };
    auto producer = std::async(std::launch::async, expire, 2);
    expire(1);
    producer.get();
    const FramePairer::Stats pairing{{2, 3}, 30, 9.5};
    const auto full = stats.summary(options, "duration", "", 0, {}, pairing);
    require(full.at("frame_sync").at("matched_pairs") == 30 && full.at("frame_sync").at("max_skew_ms") == 9.5 &&
            full.at("channels").at(0).at("sync_dropped") == 2 &&
            full.at("channels").at(1).at("sync_dropped") == 3, "summary lost pair statistics");
    require(full.at("channels").at(0).at("crop_before_resize_expired") == 300000 &&
            full.at("channels").at(1).at("crop_before_resize_expired") == 0,
            "concurrent tracker and crop expiry counts disagreed");
    require(full.at("thresholds_passed") && full.at("full_window"),
            "valid completed window failed");
    for (const auto& channel : full.at("channels")) {
        require(channel.at("valid_source_frames") == 30 && channel.at("inferred") == 30 &&
                channel.at("corrected") == 30 && channel.at("capture_fps") == 30.0 && channel.at("detection_fps") == 30.0 &&
                channel.at("prediction_fps") == 15.0 && channel.at("output_fps") == 30.0 &&
                channel.at("detection_drop_rate") == 0.0 && channel.at("preview_frames") == 32 &&
                channel.at("stage_ms").at("rknn").at("p99") == 35.1 &&
                channel.at("capture_to_detection_ms").at("p99") == 111,
                "warmup, drain or projection distorted FPS");
    }
    // 计时窗结束后，采集边界仍可能报告断流。不能以 duration 掩盖可重试错误。
    const auto failed = stats.summary(options, "duration", "camera disconnected", 0, {}, {}, true);
    require(failed.at("retryable_capture_error") && failed.at("error_kind") == "capture_io" &&
            failed.at("stop_reason") == "error" && !failed.at("full_window") &&
            !failed.at("thresholds_passed"), "capture failure classified as valid benchmark");
    options.replay = true;
    require(!stats.summary(options, "error", "bad packet", 0, {}, {}, true).at("retryable_capture_error"),
            "replay failure classified as reconnectable");
    DualLiveStats short_run(1000, 0, 60);
    for (int frame = 0; frame < 3; ++frame) {
        Stamp stamp{};
        stamp.timestamp_ms = 1000 + frame * 100;
        short_run.captured(0, stamp.timestamp_ms);
        if (frame < 2) short_run.inferred(0, stamp);
    }
    const auto partial = short_run.summary(options, "eof", "", 0, {}, {});
    require(!partial.at("full_window") && !partial.at("thresholds_passed") &&
            partial.at("channels").at(0).at("capture_fps") == 10.0 &&
            std::abs(partial.at("channels").at(0).at("detection_drop_rate").get<double>() - 1.0 / 3) < 1e-6,
            "partial window used full benchmark denominator");
    pthread_setname_np(pthread_self(), "dual-test");
    const auto threads = DualLiveStats::threadSample();
    require(!threads.empty() && threads.front().at("name") == "dual-test" &&
            threads.front().at("cpu_ms").get<double>() >= 0, "thread CPU sample missing");
}

void replayWindows() {
    DualLiveOptions options;
    options.replay = true;
    options.benchmark_seconds = 1;
    std::array<DualLiveStats::ChannelSummary, 2> inputs{};
    for (auto& input : inputs) input.replay_fps = 10;
    // 同一段 10 FPS 录像的末帧在 900 ms，快排空时主循环观测到 EOF，
    // 慢排空时观测到 duration。两者覆盖的源时间必须相同。
    DualLiveStats exact(0, 0, 1);
    for (int i = 0; i < 10; ++i) {
        exact.captured(0, i * 100);
        exact.captured(1, i * 100 + 5);
    }
    const auto fast = exact.summary(options, "eof", "", 0, inputs, {});
    const auto slow = exact.summary(options, "duration", "", 0, inputs, {});
    require(fast == slow && fast.at("full_window") && fast.at("stop_reason") == "duration",
            "drain time changed a complete replay window");
    for (const auto* reason : {"signal", "preview"}) {
        const auto stopped = exact.summary(options, reason, "", 0, inputs, {});
        require(!stopped.at("full_window") && stopped.at("stop_reason") == reason,
                "operator stop promoted to a complete replay");
    }
    const auto failed = exact.summary(options, "duration", "capture error", 0, inputs, {});
    require(!failed.at("full_window") && failed.at("stop_reason") == "error",
            "error promoted to a complete replay");
    {
        DualLiveStats partial(0, 0, 1);
        for (int i = 0; i < 10; ++i) {
            partial.captured(0, i * 100);
            if (i < 9) partial.captured(1, i * 100);
        }
        inputs[0].replay_eof = false;
        const auto report = partial.summary(options, "duration", "", 0, inputs, {});
        require(!report.at("full_window") && report.at("stop_reason") == "eof" &&
                report.at("channels").at(0).at("replay_covers_window") &&
                !report.at("channels").at(1).at("replay_covers_window"),
                "longer input or drain covered up a missing last frame");
        inputs[0].replay_eof = true;
    }
    {
        DualLiveStats gap(0, 0, 1);
        for (double t : {0., 100., 700., 800.}) gap.captured(0, t);
        for (double t : {0., 100., 800.}) gap.captured(1, t);
        inputs[0].replay_fps = 0;
        const auto report = gap.summary(options, "duration", "", 0, inputs, {});
        for (const auto& channel : report.at("channels"))
            require(!channel.at("replay_covers_window"), "gap enlarged final frame duration");
        inputs[0].replay_fps = 10;
    }
    {
        DualLiveStats shifted(0, 0, 1), warmed(0, 2, 10);
        for (int i = 0; i < 120; ++i) {
            shifted.captured(0, i * 100);
            warmed.captured(0, i * 100);
            if (i >= 5) {
                shifted.captured(1, i * 100);
                warmed.captured(1, i * 100);
            }
        }
        require(!shifted.summary(options, "duration", "", 0, inputs, {}).at("full_window"),
                "late second source silently shifted the common window");
        options.warmup_seconds = 2;
        options.benchmark_seconds = 10;
        const auto report = warmed.summary(options, "eof", "", 0, inputs, {});
        require(report.at("full_window") && report.at("channels").at(1).at("valid_source_frames") == 100,
                "offset confined to warmup invalidated a complete replay");
    }
    {
        DualLiveStats rounded(0, 0, 1), unlimited(0, 0, 0);
        options.warmup_seconds = 0; options.benchmark_seconds = 1;
        for (int id = 0; id < 2; ++id) {
            inputs[id].replay_fps = 30;
            for (int i = 0; i < 30; ++i) {
                const auto stamp = double(i * 1000000 / 30) / 1000;
                rounded.captured(id, stamp);
                unlimited.captured(id, stamp);
            }
        }
        require(rounded.summary(options, "eof", "", 0, inputs, {}).at("full_window"),
                "microsecond timestamp truncation rejected the final frame");
        options.benchmark_seconds = 0;
        const auto report = unlimited.summary(options, "eof", "", 0, inputs, {});
        require(!report.at("full_window") && report.at("stop_reason") == "eof",
                "unlimited replay was reported as a timed benchmark");
    }
}
}  // namespace

int main() {
    try {
        pairing();
        queues();
        drainAtCapacity();
        osnetDispatch();
        osnetQueue();
        accounting();
        replayWindows();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
