#include "video/multi_video.h"
#include "video/fair_scheduler.h"
#include "camera/common/frame_sampler.h"
#include "metrics/multi_stats.h"
#include "metrics/run_stats.h"
#include "video/mjpeg_recorder.h"
#include "video/h264_source.h"
#include "image/dma_buffer.h"
#include "image/image_processing.h"
#include "image/reusable_slot.h"
#include "model/yolo_engine.h"
#include "tracking/byte_tracker.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <memory>
#include <thread>
#include "image/preview_window.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <rknn_api.h>

namespace yolo::multi {
namespace {
constexpr size_t pool_size = 6, event_capacity = 64, history_capacity = 64;
constexpr double recording_lag_limit_ms = 250;
constexpr auto decode_timing_policy = "post_start_reads_including_drops_v1";

void writeReport(const std::filesystem::path& path, const Json& report) {
    try {
        std::ofstream file(path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << report.dump(2) << '\n';
        // Small reports may still be entirely buffered. A destructor cannot report ENOSPC.
        file.close();
    } catch (const std::ios_base::failure& error) {
        throw std::runtime_error("cannot write " + path.filename().string() + ": " + error.what());
    }
}

struct Frame {
    // Exactly one input path is active. Copying a Frame retains its pixel lease.
    std::shared_ptr<const cv::Mat> image;
    Nv12FrameView nv12;
    int64_t sequence = 0;
    double media_ms = 0, due_ms = 0, published_ms = 0;
    FrameTiming timing() const { return {sequence, media_ms, due_ms, published_ms}; }
};
// The detector never maps pixels for CPU reads. Only preview and MJPEG need a writable BGR view.
void renderNv12(const Nv12FrameView& image, std::shared_ptr<DmaBuffer>& display) {
    nv12SourceRegion(image);
    const int stride = (image.width + 15) & ~15;
    if (!display) display = std::make_shared<DmaBuffer>(size_t(stride) * image.height * 3);
    if (!display->healthy || display->size != size_t(stride) * image.height * 3)
        throw std::runtime_error("invalid multi-video display buffer");
    auto source = wrapbuffer_handle(image.dma->handle, image.width, image.height, RK_FORMAT_YCbCr_420_SP,
                                    image.width_stride, image.height_stride);
    auto dest = wrapbuffer_handle(display->handle, image.width, image.height, RK_FORMAT_BGR_888, stride, image.height);
    dest.color_space_mode = image.full_range ? IM_YUV_TO_RGB_BT601_FULL : IM_YUV_TO_RGB_BT601_LIMIT;
    const auto checked = imcheck(source, dest, {}, {}, 0);
    if (checked != IM_STATUS_SUCCESS && checked != IM_STATUS_NOERROR)
        throw std::runtime_error(std::string("multi-video display layout: ") + imStrError(checked));
    im_opt_t options{};
    options.core = IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1;
    const auto status = improcess(source, dest, {}, {}, {}, {}, -1, nullptr, &options, IM_SYNC);
    if (status != IM_STATUS_SUCCESS && status != IM_STATUS_NOERROR) {
        std::cerr << "fatal: multi-video display RGA completion uncertain: " << imStrError(status) << '\n';
        std::terminate();
    }
}

using Scheduler = FairScheduler<Frame>;
struct Channel {
    size_t id;
    std::filesystem::path path, directory;
    cv::VideoCapture capture;
    // Members holding published frames are destroyed before the decoder and its MPP group.
    std::unique_ptr<H264Source> h264;
    std::unique_ptr<MjpegRecorder> recording;
    cv::Size size;
    double fps = 0, expected_frames = 0, period = 0;
    std::array<ReusableSlot<cv::Mat>, pool_size> pool;
    std::atomic<bool> source_done{false}, output_done{false}, output_failed{false}, record_failed{false};
    // Only resolved source slots may be emitted: published, or explicitly skipped by the decoder.
    std::atomic<int64_t> ready_through{-1};
    ChannelStats stats;
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::optional<Frame> latest;
    std::optional<Frame> initial;
    ByteTracker tracker; // Serialized by the scheduler's one-in-flight rule AND mutex.
    std::deque<TrackerSnapshot> history;
    std::deque<Json> events;
    int64_t watermark = -1;
    cv::Mat preview;
    std::string source_error, output_error, record_error;

    Channel(size_t number, const std::filesystem::path& file, const Options& options,
            const volatile sig_atomic_t* signal) : id(number), path(file) {
        StartupCancelled::check(signal);
        if (!std::filesystem::is_regular_file(file)) throw std::runtime_error("input must be a local regular file: " + file.string());
        if (options.decoder == "mpp") {
            h264 = std::make_unique<H264Source>(file, signal);
            fps = h264->fps();
            expected_frames = advertisedFrameCount(h264->expectedFrames());
            period = 1000 / fps;
            size = h264->size();
            auto first = h264->firstFrame(signal);
            if (!first) throw std::runtime_error("video has no readable H.264 frames: " + file.string());
            latest.emplace();
            latest->nv12 = std::move(*first);
            return;
        }
        if (!capture.open(file.string(), cv::CAP_FFMPEG, {cv::CAP_PROP_N_THREADS, options.decode_threads,
                cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 1000, cv::CAP_PROP_READ_TIMEOUT_MSEC, 1000}))
            throw std::runtime_error("cannot open video: " + file.string());
        StartupCancelled::check(signal);
        fps = capture.get(cv::CAP_PROP_FPS);
        expected_frames = advertisedFrameCount(capture.get(cv::CAP_PROP_FRAME_COUNT));
        if (!std::isfinite(fps) || fps <= 0 || fps > 240) throw std::runtime_error("video FPS must be in (0,240]");
        period = 1000 / fps;
        pool[0].initialize();
        auto first = pool[0].tryAcquire();
        if (!capture.read(*first) || first->empty() || first->type() != CV_8UC3)
            throw std::runtime_error("video has no readable BGR frames: " + file.string());
        StartupCancelled::check(signal);
        size = first->size();
        latest.emplace();
        latest->image = std::move(first);
        if (size.width < 2 || size.height < 2 || size.width > 8192 || size.height > 8192)
            throw std::runtime_error("unsupported decoded video dimensions");
        for (size_t i = 1; i < pool.size(); ++i) {
            StartupCancelled::check(signal);
            pool[i].initialize(size, CV_8UC3);
        }
    }
    ChannelInfo info() const {
        return {id, path, size.width, size.height, fps, expected_frames, h264 ? h264->rotationSlots() : 0};
    }
    Json summary(const Scheduler::Stats& scheduler, double seconds) const {
        std::lock_guard<std::mutex> lock(mutex);
        return stats.summary(info(), {scheduler.dispatched, scheduler.replaced, scheduler.cancelled,
                                      scheduler.pending, scheduler.busy, scheduler.eof},
                             {source_done, source_error, output_error, record_error}, seconds);
    }
    std::shared_ptr<cv::Mat> acquire() {
        for (auto& slot : pool) if (auto image = slot.tryAcquire()) return image;
        return {};
    }
    void event(Json row) {
        std::lock_guard<std::mutex> lock(mutex);
        if (output_failed || events.size() == event_capacity) {
            ++stats.event_dropped;
            if (!output_failed) { output_error = "JSONL event queue full (64)"; output_failed = true; }
            changed.notify_all(); return;
        }
        events.push_back(std::move(row)); stats.event_peak = std::max(stats.event_peak, events.size()); changed.notify_all();
    }
    void recordFailure(const std::string& error) {
        std::lock_guard<std::mutex> lock(mutex);
        record_failed = true;
        if (record_error.empty()) record_error = error;
        else if (record_error != error) record_error += "; " + error;
    }
    void finishRecording() {
        if (!recording) return;
        try { recording->finish(); }
        catch (const std::exception& e) { recordFailure(e.what()); }
        recording.reset();
    }
};
void drawTracks(cv::Mat& canvas, const std::vector<TrackedDetection>& tracks, size_t channel, const AppConfig& config) {
    for (const auto& t : tracks) {
        const auto& d = t.detection;
        const cv::Scalar color(40 + (d.class_id * 67) % 180, 200, 60 + (d.class_id * 29) % 180);
        cv::rectangle(canvas, {cvRound(d.x1), cvRound(d.y1)}, {cvRound(d.x2), cvRound(d.y2)}, color, 2);
        const std::string label = config.class_names.at(d.class_id) + " " + std::to_string(channel) + ":" + std::to_string(t.track_id);
        cv::putText(canvas, label, {std::max(0, cvRound(d.x1)), std::max(18, cvRound(d.y1) - 4)},
                    cv::FONT_HERSHEY_SIMPLEX, .5, color, 1, cv::LINE_AA);
    }
}
} // namespace

Json run(const AppConfig& config, const Options& options, const volatile sig_atomic_t* signal_stop, const Callbacks& callbacks) {
    validateConfig(config);
    if (options.inputs.empty() || options.inputs.size() > 4 || options.output_dir.empty()) throw std::runtime_error("requires 1..4 videos and new output directory");
    if (!std::isfinite(options.duration_seconds) || options.duration_seconds < 0) throw std::runtime_error("invalid duration");
    if (!std::isfinite(options.detect_fps) || options.detect_fps < 0 || options.detect_fps > 240)
        throw std::runtime_error("--detect-fps must be in [0,240]");
    if (!std::isfinite(options.track_max_age_ms) || options.track_max_age_ms < 1 || options.track_max_age_ms > 1000)
        throw std::runtime_error("--track-max-age-ms must be in [1,1000]");
    if (options.decoder != "opencv" && options.decoder != "mpp")
        throw std::runtime_error("--decoder must be opencv or mpp");
    if (options.decode_threads < 1 || options.decode_threads > 2 || (options.decoder == "mpp" && options.decode_threads != 1))
        throw std::runtime_error("invalid OpenCV decoder thread count");
    if (options.preview != "auto" && options.preview != "on" && options.preview != "off") throw std::runtime_error("invalid preview mode");
    const bool display = PreviewWindow::hasDisplay();
    if (options.preview == "on" && !display) throw std::runtime_error("preview needs a graphical session; use --preview off");
    const bool preview = options.preview == "on" || (options.preview == "auto" && display);
    PreviewWindow window("RK3588 four video");
    if (std::filesystem::exists(options.output_dir)) throw std::runtime_error("output directory must be new: " + options.output_dir.string());
    cv::setNumThreads(config.opencv_threads);
    std::vector<std::unique_ptr<Channel>> channels;
    size_t upload_capacity = 0;
    bool output_created = false;
    auto createOutput = [&] {
        if (!options.output_dir.parent_path().empty()) std::filesystem::create_directories(options.output_dir.parent_path());
        if (!std::filesystem::create_directory(options.output_dir)) throw std::runtime_error("cannot exclusively create output directory");
        output_created = true;
    };
    std::array<std::unique_ptr<YoloEngine>, 3> engines;
    std::array<std::unique_ptr<ImagePreprocessor>, 3> processors;
    constexpr std::array<int, 3> masks{RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
    try {
        for (size_t i = 0; i < options.inputs.size(); ++i) {
            StartupCancelled::check(signal_stop);
            channels.push_back(std::make_unique<Channel>(i, std::filesystem::absolute(options.inputs[i]), options, signal_stop));
            if (preview) channels.back()->preview = cv::Mat::zeros(360, 640, CV_8UC3);
            const auto size = channels.back()->size;
            if (options.record && (size.width % 2 || size.height % 2))
                throw std::runtime_error("MJPG recording requires even decoded dimensions; use --record off");
            if (!channels.back()->h264)
                upload_capacity = std::max(upload_capacity, size_t((size.width + 15) & ~15) * size.height * 3);
        }
        createOutput();
        for (size_t i = 0; i < engines.size(); ++i) {
            StartupCancelled::check(signal_stop);
            engines[i] = std::make_unique<YoloEngine>(config, masks[i]);
            StartupCancelled::check(signal_stop);
            processors[i] = std::make_unique<ImagePreprocessor>(config, engines[i]->inputMemoryLayout());
            if (upload_capacity) processors[i]->reserveBgrSourceCapacity(upload_capacity);
        }
        for (auto& c : channels) {
            StartupCancelled::check(signal_stop);
            c->directory = options.output_dir / ("stream_" + std::to_string(c->id));
            std::filesystem::create_directory(c->directory);
            // Encoder construction belongs to startup, outside the shared playback epoch.
            if (options.record) {
                try { c->recording = std::make_unique<MjpegRecorder>(c->directory / "annotated.avi", c->fps, c->size); }
                catch (const std::exception& e) { c->recordFailure(e.what()); }
            }
        }
        StartupCancelled::check(signal_stop);
    } catch (const StartupCancelled&) {
        // No shared epoch or measured channels exist yet. Close any partially opened
        // outputs and keep a real I/O failure visible even if cancellation follows.
        std::string error;
        for (auto& c : channels) {
            c->finishRecording();
            if (c->record_failed && error.empty()) error = "channel " + std::to_string(c->id) + ": " + c->record_error;
        }
        if (!output_created) createOutput();
        RunSummary interrupted(config, options, "signal", error, 0, cpuSeconds());
        auto summary = interrupted.finish(!error.empty(), false, 0);
        summary["startup_cancelled"] = true;
        writeReport(options.output_dir / "summary.json", summary);
        return summary;
    }
    Scheduler scheduler(channels.size());
    std::atomic<bool> stop{false}, abort_output{false};
    std::mutex wait_mutex, failure_mutex;
    std::condition_variable wake;
    std::string fatal_error, stop_reason = "eof";
    auto requestStop = [&](bool drain_output = false) {
        {
            std::lock_guard<std::mutex> lock(wait_mutex);
            if (!drain_output) abort_output = true;
            stop = true;
        }
        scheduler.cancel(); wake.notify_all();
        for (auto& c : channels) c->changed.notify_all();
    };
    auto fail = [&](const std::string& error) {
        { std::lock_guard<std::mutex> lock(failure_mutex); if (fatal_error.empty()) fatal_error = error; }
        requestStop();
    };
    auto waitUntil = [&](double deadline) {
        std::unique_lock<std::mutex> lock(wait_mutex);
        wake.wait_until(lock, Steady::time_point(std::chrono::duration_cast<Steady::duration>(
            std::chrono::duration<double, std::milli>(deadline))), [&] { return stop.load(); });
    };
    // One shared epoch, established only after all contexts and buffers are ready.
    const double start = nowMs(), cpu_start = cpuSeconds();
    for (auto& c : channels) {
        c->latest->due_ms = c->latest->published_ms = start;
        c->initial = c->latest;
    }
    std::vector<std::thread> decoders, outputs, workers;
    auto join = [&] {
        for (auto& t : decoders) if (t.joinable()) t.join();
        for (auto& t : workers) if (t.joinable()) t.join();
        for (auto& c : channels) c->changed.notify_all();
        for (auto& t : outputs) if (t.joinable()) t.join();
    };
    std::ofstream resource_file(options.output_dir / "resources.jsonl");
    resource_file.exceptions(std::ios::badbit | std::ios::failbit);
    ResourceSampler sampler;
    const size_t decode_slots = options.decoder == "mpp" ? H264Source::decode_capacity : pool_size;
    auto metadata = runMetadata(config, options, channels.size(), masks, preview, start, decode_slots,
                                event_capacity, history_capacity, recording_lag_limit_ms, upload_capacity);
    metadata["decode_timing_policy"] = decode_timing_policy;
    writeReport(options.output_dir / "metadata.json", metadata);
    try {
        for (size_t w = 0; w < engines.size(); ++w) workers.emplace_back([&, w] {
            while (auto task = scheduler.take()) {
                auto& c = *channels[task->channel];
                try {
                    auto frame = std::move(task->value);
                    const double began = nowMs();
                    c.stats.queue_ms.add(began - frame.published_ms);
                    auto tensor = frame.image ? processors[w]->prepare(*frame.image)
                                              : processors[w]->prepareNv12(frame.nv12);
                    const double prepared = nowMs() - began;
                    // IM_SYNC finished the read. An output thread may still own the same NV12.
                    frame.image.reset();
                    frame.nv12 = {};
                    if (callbacks.before_infer) callbacks.before_infer(w, c.id, frame.sequence);
                    auto result = engines[w]->infer(tensor, frame.sequence);
                    const double completed = nowMs();
                    ++c.stats.inferred; ++c.stats.cores[w];
                    c.stats.preprocess_ms.add(prepared); c.stats.infer_ms.add(result.infer_ms);
                    c.stats.postprocess_ms.add(result.postprocess_ms); c.stats.result_ms.add(completed - frame.due_ms);
                    bool accepted = false;
                    {
                        std::lock_guard<std::mutex> lock(c.mutex);
                        if (frame.sequence > c.watermark) {
                            c.history.push_back(c.tracker.updateAt(result.detections, frame.sequence, frame.media_ms));
                            if (c.history.size() > history_capacity) c.history.pop_front();
                            c.watermark = frame.sequence; ++c.stats.accepted; accepted = true;
                        } else ++c.stats.stale_results;
                    }
                    c.event(detectionEvent(config, c.info(), frame.timing(), result, began, prepared, completed,
                                           w, masks[w], accepted));
                    // tensor's lease is destroyed before this worker can reuse its RGB target.
                } catch (const std::exception& e) { fail("worker " + std::to_string(w) + ": " + e.what()); }
                scheduler.complete(c.id); c.changed.notify_all();
            }
        });
        if (signal_stop && *signal_stop) { stop_reason = "signal"; requestStop(); }
        for (auto& owner : channels) {
            Channel& c = *owner;
            decoders.emplace_back([&, ptr = &c] {
                auto& channel = *ptr;
                int64_t index = 0;
                int64_t submitted = -1;
                live::FrameSampler detect_rate(options.detect_fps, live::FrameSampler::Timing::FixedRate);
                try {
                    while (!stop) {
                        if (options.beyondWindow(index, channel.fps)) {
                            // 末帧仍可在 NPU 执行，直到主线程到达共同截止时刻。
                            std::unique_lock<std::mutex> lock(wait_mutex);
                            wake.wait(lock, [&] { return stop.load(); });
                            break;
                        }
                        if (callbacks.before_decode) callbacks.before_decode(channel.id, index);
                        if (stop) break;
                        const double began = nowMs();
                        std::optional<Nv12FrameView> nv12;
                        if (index && channel.h264) nv12 = channel.h264->next(stop);
                        if (index && (channel.h264 ? !nv12 : !channel.capture.grab())) {
                            if (!stop) channel.stats.reachedEof(channel.expected_frames);
                            break;
                        }
                        ++channel.stats.grabbed;
                        const double due = start + index * channel.period;
                        Frame frame;
                        bool dropped = false;
                        if (nowMs() > due + channel.period) { ++channel.stats.late_dropped; dropped = true; }
                        else if (!index) frame = *channel.latest;
                        else if (nv12) frame.nv12 = std::move(*nv12);
                        else if (auto writable = channel.acquire()) {
                            if (!channel.capture.retrieve(*writable) || writable->size() != channel.size || writable->type() != CV_8UC3)
                                throw std::runtime_error("decode failed or frame dimensions/type changed");
                            frame.image = std::move(writable);
                        } else { ++channel.stats.pool_dropped; dropped = true; }
                        // The first frame was predecoded at startup. Include real reads even
                        // when a late frame or a busy pool prevents publication.
                        if (index) channel.stats.decode_ms.add(nowMs() - began);
                        if (dropped) {
                            channel.ready_through = index++;
                            channel.changed.notify_one();
                            continue;
                        }
                        ++channel.stats.decoded;
                        waitUntil(due);
                        if (abort_output) break;
                        frame.sequence = index;
                        frame.media_ms = index * channel.period;
                        frame.due_ms = due;
                        frame.published_ms = nowMs();
                        {
                            std::lock_guard<std::mutex> lock(channel.mutex);
                            channel.latest = frame;
                            channel.ready_through = index;
                        }
                        channel.changed.notify_one();
                        if (stop) break; // A duration cutoff still owes the confirmed image to the writer.
                        const bool last = channel.expected_frames > 0 && index + 1 == channel.expected_frames;
                        // 每路按媒体时间分桶。不能按上次提交时间重置周期，
                        // 否则 30.107 FPS 的输入限到 30 时会误降到约 15 FPS。
                        if (detect_rate.select(frame.media_ms) || last) {
                            submitted = index;
                            scheduler.put(channel.id, std::move(frame));
                        } else ++channel.stats.rate_skipped;
                        ++index;
                    }
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(channel.mutex); channel.source_error = e.what();
                }
                // Drain the last actually published image even for unknown frame counts
                // or when the decoder dropped an overdue tail. No extra image history.
                if (!stop) {
                    std::lock_guard<std::mutex> lock(channel.mutex);
                    if (channel.stats.decoded && channel.latest && channel.latest->sequence > submitted) {
                        scheduler.put(channel.id, *channel.latest); --channel.stats.rate_skipped;
                    }
                }
                channel.capture.release(); channel.source_done = true;
                scheduler.finish(channel.id); channel.changed.notify_all();
            });
        }
        for (auto& owner : channels) {
            Channel& c = *owner;
            outputs.emplace_back([&, ptr = &c] {
                auto& channel = *ptr;
                try {
                    std::ofstream jsonl(channel.directory / "results.jsonl");
                    jsonl.exceptions(std::ios::badbit | std::ios::failbit);
                    jsonl << channelMetadata(metadata, channel.info()).dump() << '\n'; jsonl.flush();
                    int64_t tick = 0, last_drawn = -1;
                    int64_t last_correction = -1;
                    std::optional<Frame> displayed;
                    { std::lock_guard<std::mutex> lock(channel.mutex); displayed = std::move(channel.initial); channel.initial.reset(); }
                    std::shared_ptr<DmaBuffer> display;
                    cv::Mat drawing, resized;
                    while (true) {
                        if (callbacks.before_write) callbacks.before_write(channel.id);
                        if (channel.output_failed) throw std::runtime_error("JSONL output failed or queue overflowed");
                        std::deque<Json> events;
                        {
                            std::lock_guard<std::mutex> lock(channel.mutex); events.swap(channel.events);
                        }
                        for (const auto& row : events) jsonl << row.dump() << '\n';
                        jsonl.flush();
                        const bool drained = channel.source_done && scheduler.finished(channel.id);
                        const int64_t ready = channel.ready_through;
                        if (drained && (abort_output || tick > ready)) {
                            // complete() follows event publication, so a final queue check is required.
                            std::lock_guard<std::mutex> lock(channel.mutex);
                            if (channel.events.empty()) break;
                            continue;
                        }
                        // A slow EOF probe cannot prove another display slot exists. Wait for
                        // publication or an explicit drop, never for detection/association.
                        if (abort_output || tick > ready || nowMs() < start + tick * channel.period) {
                            std::unique_lock<std::mutex> lock(channel.mutex);
                            if (channel.events.empty() && channel.ready_through == ready)
                                channel.changed.wait_for(lock, std::chrono::milliseconds(2));
                            continue;
                        }
                        // Repeat the previously drawn image for missed output ticks. Never attach a
                        // newer source image to an older tick. On the current tick take the latest image.
                        const int64_t current_tick = int64_t(std::floor((nowMs() - start) / channel.period));
                        if ((!options.record || channel.record_failed) && current_tick > tick) {
                            const int64_t advance = std::min(current_tick, ready);
                            if (advance > tick) { channel.stats.output_skipped += advance - tick; tick = advance; }
                        }
                        std::optional<Frame> frame;
                        std::optional<TrackerSnapshot> snapshot;
                        {
                            std::lock_guard<std::mutex> lock(channel.mutex);
                            if (channel.latest && channel.latest->sequence <= tick) frame = channel.latest;
                        }
                        // A missed tick can occur between two decoder publications. Reuse the last
                        // drawing and its original source identity rather than inventing a source frame.
                        if (frame) displayed = frame;
                        else frame = displayed;
                        if (!frame) throw std::runtime_error("no initial output frame");
                        {
                            std::lock_guard<std::mutex> lock(channel.mutex);
                            for (auto it = channel.history.rbegin(); it != channel.history.rend(); ++it)
                                if (it->timestamp_ms <= frame->media_ms) { snapshot = *it; break; }
                        }
                        const double before_tracking = nowMs();
                        const auto predictions = snapshot ? snapshot->predictDetailedAt(frame->media_ms, options.track_max_age_ms,
                            channel.size.width, channel.size.height) : std::vector<TrackPrediction>{};
                        const double tracking_time = nowMs() - before_tracking;
                        channel.stats.tracking_ms.add(tracking_time);
                        std::vector<TrackedDetection> tracks;
                        size_t predicted_count = 0, lost_count = 0;
                        for (const auto& p : predictions) {
                            tracks.push_back(p.track);
                            if (p.detection_age_ms > 1e-6) ++predicted_count;
                            if (p.lost) ++lost_count;
                        }
                        const bool corrected = snapshot && snapshot->source_sequence > last_correction;
                        if (corrected) { last_correction = snapshot->source_sequence; ++channel.stats.correction_frames; }
                        const bool duplicate = frame->sequence == last_drawn;
                        if (duplicate) ++channel.stats.repeated;
                        else {
                            if (predicted_count) ++channel.stats.prediction_frames;
                            channel.stats.predicted_boxes += predicted_count; channel.stats.lost_boxes += lost_count;
                            for (const auto& p : predictions) channel.stats.detection_age_ms.add(p.detection_age_ms);
                        }
                        if (snapshot) channel.stats.age_ms.add(frame->media_ms - snapshot->timestamp_ms);
                        std::optional<CpuAccess> pixels;
                        if (preview || (options.record && !channel.record_failed)) {
                            if (frame->image) frame->image->copyTo(drawing);
                            else {
                                renderNv12(frame->nv12, display);
                                pixels.emplace(display, DMA_BUF_SYNC_RW);
                                drawing = cv::Mat(channel.size, CV_8UC3, display->data,
                                                  size_t((channel.size.width + 15) & ~15) * 3);
                            }
                            drawTracks(drawing, tracks, channel.id, config);
                        }
                        if (preview) {
                            const double scale = std::min(640.0 / drawing.cols, 360.0 / drawing.rows);
                            cv::resize(drawing, resized, {std::max(1, int(std::round(drawing.cols * scale))),
                                                        std::max(1, int(std::round(drawing.rows * scale)))});
                            std::lock_guard<std::mutex> lock(channel.mutex);
                            channel.preview.setTo(cv::Scalar(0,0,0));
                            resized.copyTo(channel.preview(cv::Rect((640-resized.cols)/2, (360-resized.rows)/2, resized.cols, resized.rows)));
                            const std::string age = snapshot ? "result age " + std::to_string(int(frame->media_ms - snapshot->timestamp_ms)) + "ms" : "waiting for detection";
                            cv::putText(channel.preview, age, {8, 345}, cv::FONT_HERSHEY_SIMPLEX, .5, {0,255,255}, 1);
                        }
                        if (options.record && !channel.record_failed) {
                            if (nowMs() - (start + tick * channel.period) > recording_lag_limit_ms) {
                                channel.recordFailure("recording more than 250 ms behind playback");
                            } else {
                                try {
                                    const double before_record = nowMs();
                                    channel.recording->write(drawing, tick); ++channel.stats.recorded;
                                    channel.stats.record_ms.add(nowMs() - before_record);
                                    if (nowMs() - (start + tick * channel.period) > recording_lag_limit_ms) {
                                        channel.recordFailure("recording write exceeded 250 ms lag limit");
                                    }
                                } catch (const std::exception& e) { channel.recordFailure(e.what()); }
                            }
                            if (channel.record_failed) channel.finishRecording();
                        }
                        if (pixels) pixels->finish();
                        auto values = trackRows(config, channel.id, predictions);
                        const double emitted = nowMs(); channel.stats.output_ms.add(emitted - frame->due_ms);
                        const FrameOutput output{tick, tick * channel.period, emitted, tracking_time, duplicate,
                                                 corrected, options.record && !channel.record_failed,
                                                 predicted_count, lost_count};
                        const auto row = frameEvent(channel.info(), frame->timing(), output,
                                                    snapshot ? &*snapshot : nullptr, std::move(values));
                        jsonl << row.dump() << '\n'; jsonl.flush();
                        last_drawn = frame->sequence; ++channel.stats.output_frames; ++tick;
                    }
                    channel.finishRecording();
                    jsonl << channel.stats.outputEnd(channel.id).dump() << '\n';
                    jsonl.close();
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lock(channel.mutex);
                    if (channel.output_error.empty()) channel.output_error = e.what();
                    channel.output_failed = true; channel.events.clear();
                }
                channel.finishRecording(); // Also seal the AVI if JSONL, tracking or preview failed.
                channel.output_done = true;
            });
        }
        if (preview && !stop) window.open();
        double sampled = 0, shown = 0;
        cv::Mat mosaic;
        if (preview) mosaic.create(720, 1280, CV_8UC3);
        while (true) {
            const double time = nowMs();
            if (signal_stop && *signal_stop && !abort_output) {
                stop_reason = "signal"; requestStop();
            } else if (!stop && options.duration_seconds && time - start >= options.duration_seconds * 1000) {
                // Stop accepting work. Only the already confirmed slots in [0,T) may drain;
                // a later signal or worker error still cancels that drain immediately.
                stop_reason = "duration"; requestStop(true);
            }
            if (time - sampled >= 1000) {
                auto sample = sampler.sample();
                const auto dispatch_stats = scheduler.stats();
                std::vector<Json> channel_summaries;
                channel_summaries.reserve(channels.size());
                for (size_t i = 0; i < channels.size(); ++i)
                    channel_summaries.push_back(channels[i]->summary(dispatch_stats[i], (time - start) / 1000));
                const auto row = resourceEvent(std::move(sample), time - start, std::move(channel_summaries));
                resource_file << row.dump() << '\n'; resource_file.flush(); sampled = time;
            }
            if (preview && !stop && time - shown >= 1000.0 / 30) {
                mosaic.setTo(cv::Scalar(0,0,0));
                for (size_t i = 0; i < channels.size(); ++i) {
                    auto& channel = *channels[i];
                    const cv::Rect rect(int(i % 2) * 640, int(i / 2) * 360, 640, 360);
                    std::lock_guard<std::mutex> lock(channel.mutex);
                    channel.preview.copyTo(mosaic(rect));
                    const double seconds = (time - start) / 1000;
                    const std::string label = "CH" + std::to_string(i) + " out " +
                        std::to_string(int(channel.stats.output_frames / std::max(.001, seconds))) + " det " +
                        std::to_string(int(channel.stats.inferred / std::max(.001, seconds))) +
                        (channel.source_done ? " EOF" : "") + (channel.output_failed || channel.record_failed || !channel.source_error.empty() ? " ERROR" : "");
                    cv::putText(mosaic, label, {rect.x + 8, rect.y + 24}, cv::FONT_HERSHEY_SIMPLEX, .55, {0,255,255}, 1);
                }
                window.show(mosaic);
                if (window.closeRequested()) {
                    stop_reason = "preview_closed"; requestStop();
                }
                shown = time;
            }
            bool done = true;
            for (auto& c : channels) if (!c->output_done) done = false;
            if (done) break;
            std::unique_lock<std::mutex> lock(wait_mutex);
            wake.wait_for(lock, std::chrono::milliseconds(5));
        }
        resource_file.close();
    } catch (const std::exception& e) { fail(e.what()); }
    requestStop(); join();
    const double elapsed = nowMs() - start;
    RunSummary run_summary(config, options, stop_reason, fatal_error, elapsed, cpu_start);
    const auto dispatch_stats = scheduler.stats();
    for (size_t i = 0; i < channels.size(); ++i) {
        const auto& c = *channels[i];
        auto summary = c.summary(dispatch_stats[i], elapsed / 1000);
        bool output_failed = c.output_failed;
        try { writeReport(c.directory / "summary.json", summary); }
        catch (const std::exception& e) {
            auto& message = summary.at("output_error").get_ref<std::string&>();
            if (!message.empty()) message += "; ";
            message += e.what();
            output_failed = true;
        }
        run_summary.addChannel(summary, c.stats.inferred, output_failed, c.record_failed);
    }
    auto summary = run_summary.finish(!fatal_error.empty(), stop_reason == "eof", elapsed);
    summary["decode_timing_policy"] = decode_timing_policy;
    writeReport(options.output_dir / "summary.json", summary);
    return summary;
}
} // namespace yolo::multi
