#include "camera/dual/dual_live.h"
#include "camera/common/live_media.h"
#include "camera/dual/frame_pairer.h"
#include "camera/common/web_frames.h"
#include "metrics/dual_live_stats.h"
#include "npu/dual_npu.h"
#include "metrics/sampler.h"
#include "tracking/byte_tracker.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include "image/preview_window.h"
#include <opencv2/imgproc.hpp>
#include <pthread.h>
#include <thread>

namespace yolo::live {
namespace {
using Json = nlohmann::json;
struct CropBatch {
    DecodedFrame frame;
    std::vector<reid::Observation> observations;
    reid::CropLease pending;
};

struct CameraState {
    LatestSlot<EncodedFrame> packets;
    LatestSlot<DecodedFrame> previews;
    LatestSlot<CropBatch> crop_frames;
    std::mutex snapshot_mutex;
    std::deque<TrackerSnapshot> snapshots;
};

void threadName(const std::string& name) {
    pthread_setname_np(pthread_self(), name.c_str());
}

double firstReplayTimestamp(const std::filesystem::path& manifest) {
    std::ifstream file(manifest);
    std::string line;
    if (!std::getline(file, line)) throw std::runtime_error("empty replay manifest: " + manifest.string());
    const auto meta = Json::parse(line);
    if (meta.value("type", "") != "mjpeg_fixture" || meta.at("width") != 800 || meta.at("height") != 600)
        throw std::runtime_error("expected 800x600 MJPEG replay: " + manifest.string());
    if (!std::getline(file, line))
        throw std::runtime_error("replay manifest has no frames: " + manifest.string());
    const double timestamp = Json::parse(line).at("timestamp_ms");
    if (!std::isfinite(timestamp) || timestamp < 0) throw std::runtime_error("invalid replay clock origin");
    return timestamp;
}
}  // namespace

nlohmann::json runDualLive(const AppConfig& config, const DualLiveOptions& options,
                           const volatile sig_atomic_t* signal_stop) {
    FramePairer pairer(options.sync_tolerance_ms);
    WebFrameRate web_rate(options.web_fps);
    checkedOsnetIntervalMs(options.osnet_interval_ms);
    checkedOsnetQueueDepth(options.osnet_queue_depth);
    if (options.preview && !PreviewWindow::hasDisplay())
        throw std::runtime_error("preview needs a graphical session; use --preview off for headless runs");
    const double replay_origin = options.replay
        ? std::min(firstReplayTimestamp(options.inputs[0]), firstReplayTimestamp(options.inputs[1])) : 0;
    const auto& directory = options.output_dir;
    if (!std::filesystem::create_directory(directory)) throw std::runtime_error("output directory must be new");
    std::ofstream events(directory / "events.jsonl");
    trace::Sampler sampler(directory);
    if (!events || !sampler.good()) throw std::runtime_error("cannot write dual-camera output");
    std::optional<WebFrameRing> web;
    std::ofstream pairs;
    if (options.web_fps) {
        web.emplace(directory / "frames");
        pairs.open(directory / "frames/pairs.jsonl");
        if (!pairs) throw std::runtime_error("cannot write web pair index");
    }
    LatestSlot<FramePairer::Pair> web_frames;
    std::atomic<uint64_t> web_pairs{0};
    uint64_t window_web_pairs = 0;

    DualNpu npu(config, options.osnet_model, options.shared, options.reid,
                options.osnet_interval_ms, options.osnet_queue_depth);
    auto& scheduler = npu.scheduler();
    std::array<std::unique_ptr<MjpegDecoder>, 2> decoders;
    for (auto& decoder : decoders) decoder = std::make_unique<MjpegDecoder>(config.inference_timeout_ms, 12);
    std::array<std::unique_ptr<FrameSource>, 2> sources;
    const auto additional_slots = FramePairer::queue_depth + (web ? WebFrameRing::extra_packet_slots : 0);
    double replay_start = 0;
    if (options.replay) {
        replay_start = nowMs() + 100;
        const ReplayClock clock{replay_start, replay_origin};
        for (int i = 0; i < 2; ++i)
            sources[i] = replaySource(options.inputs[i], true, clock, additional_slots);
    } else {
        for (int i = 0; i < 2; ++i) sources[i] = cameraSource(options.inputs[i], additional_slots);
    }

    std::array<CameraState, 2> cameras;
    std::array<bool, 2> replay_eof{};
    std::mutex pairing_mutex;
    LatestSlot<Json> log(trace::PacketQueue, nullptr, 256);
    std::atomic<bool> capture_stop{false}, aborted{false};
    std::atomic<int> correction_left{2}, crop_workers_left{options.reid ? 2 : 0};
    std::mutex error_mutex;
    std::string error;
    bool capture_error = false;
    std::mutex association_mutex;
    reid::Associator associator;
    reid::FeatureBatches feature_batches(replay_start);

    DualLiveStats stats(options.replay ? replay_start : nowMs(), options.warmup_seconds,
                        options.benchmark_seconds);
    const double end = stats.endMs();
    auto cancel = [&] { // 关闭camera 中保存的数据
        if (aborted.exchange(true)) return;
        capture_stop = true;
        scheduler.cancel();
        {
            std::lock_guard<std::mutex> lock(pairing_mutex);
            pairer.cancel();
        }
        web_frames.close();
        for (auto& camera : cameras) {
            camera.packets.close();
            camera.previews.close();
            camera.crop_frames.close();
        }
    };
    auto fail = [&](const std::string& text, bool io_error = false) {
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (error.empty()) {
                error = text;
                capture_error = io_error;
            }
        }
        cancel();
    };

    auto submitEmbedding = [&](OsnetResult result) {
        const auto& obs = result.observation;
        const bool expired = result.completed_ms - obs.timestamp_ms > reid::max_sample_age_ms;
        stats.osnetFinished(result, expired);
        if (!result.embedding || expired) return;
        std::lock_guard<std::mutex> lock(association_mutex);
        if (!feature_batches.submit({obs, std::move(*result.embedding), result.queue_ms,
                                     result.inference_ms, result.completed_ms})) {
            stats.lateEmbedding(obs.camera_id);
        }
    };

    auto logAssociations = [&](double now, bool flush) {
        std::vector<reid::Association> updates;
        {
            std::lock_guard<std::mutex> lock(association_mutex);
            while (auto batch = feature_batches.take(now, flush)) {
                if (batch->features.empty()) continue;
                auto matches = associator.apply(std::move(batch->features), batch->end_ms);
                for (auto& match : matches) updates.push_back(std::move(match));
            }
            // 保留仍可能参与未结算批次的轨迹观测。
            associator.expire(now - reid::max_sample_age_ms - reid::batch_ms);
        }
        // 获取锁和处理批次都可能等待，结算时间不能早于本批最后一个特征完成。
        if (!updates.empty()) {
            const double settled_ms = nowMs();
            for (const auto& update : updates) log.put(stats.associationEvent(update, settled_ms));
        }
    };

    // 采集线程和主循环共用这把锁，按配对顺序移交压缩包租约。
    auto publishPairs = [&] {
        while (auto pair = pairer.take(nowMs())) {
            if (web) {
                // 索引覆盖所有配对，包括限频或推理过载时未产生图片、检测的帧。
                log.put(WebFrameRing::describe(*pair));
                if (web_rate.select((*pair)[0].stamp.timestamp_ms)) web_frames.put(*pair);
            }
            for (size_t id = 0; id < cameras.size(); ++id)
                cameras[id].packets.put(std::move((*pair)[id]));
        }
    };
    auto exportWeb = [&] {
        try {
            threadName("dual-web");
            WebFrameRing::Images images;
            while (auto pair = web_frames.take()) {
                const auto record = WebFrameRing::describe(*pair);
                const auto timestamp_ms = (*pair)[0].stamp.timestamp_ms;
                for (size_t id = 0; id < images.size(); ++id) {
                    (*pair)[id].withCpuRead([&](const unsigned char* data, size_t size) {
                        images[id].assign(data, data + size);
                    });
                }
                // 归还两路压缩池租约后才做文件 I/O，不把 DMA 指针交给浏览器或磁盘线程。
                pair.reset();
                web->publish(record, images);
                ++web_pairs;
                if (timestamp_ms >= stats.beginMs() && timestamp_ms < end) ++window_web_pairs;
            }
        } catch (const std::exception& e) { fail(std::string("web frames: ") + e.what()); }
    };
    auto capture = [&](int id) {
        try {
            threadName("dual-capture" + std::to_string(id));
            while (!capture_stop) {
                // 从 V4L2 摄像头或回放源取该路的下一个 MJPEG 压缩包。
                auto packet = sources[id]->next(capture_stop);
                if (!packet && options.replay && !capture_stop) replay_eof[id] = true;
                if (!packet || capture_stop || packet->stamp.timestamp_ms >= end) break;
                stats.captured(id, packet->stamp.timestamp_ms);
                std::lock_guard<std::mutex> lock(pairing_mutex);
                if (aborted) return;
                pairer.put(id, std::move(*packet));
                publishPairs();
            }
            std::lock_guard<std::mutex> lock(pairing_mutex);
            if (aborted) return;
            pairer.finish(id);
            publishPairs();
            if (pairer.finished()) {
                for (auto& camera : cameras) camera.packets.finish();
                web_frames.finish();
            }
        } catch (const CaptureIoError& e) { fail("capture " + std::to_string(id) + ": " + e.what(), true); }
        catch (const std::exception& e) { fail("capture " + std::to_string(id) + ": " + e.what()); }
    };

    auto decode = [&](int id) {
        auto& camera = cameras[id];
        try {
            threadName("dual-decode" + std::to_string(id));
            while (auto packet = camera.packets.take()) {
                auto frame = decoders[id]->decode(*packet);
                stats.decoded(id, frame.has_value());
                if (!frame) continue;
                if (options.preview) camera.previews.put(*frame);
                scheduler.putFrame(id, std::move(*frame), nowMs());
            }
        } catch (const std::exception& e) { fail("decode " + std::to_string(id) + ": " + e.what()); }
        camera.previews.finish();
        scheduler.finishInput(id);
    };

    auto track = [&](int id) {
        auto& camera = cameras[id];
        try {
            threadName("dual-track" + std::to_string(id));
            ByteTracker tracker;
            std::vector<DetectionMatch> matches;
            while (auto completed = scheduler.takeResult(id)) {
                auto& frame = completed->frame;
                const auto& stamp = frame.stamp;
                const auto& detections = completed->result.detections;
                const double track_begin = nowMs();
                auto snapshot = tracker.updateAt(detections, stamp.sequence, stamp.timestamp_ms, &matches);
                const double track_end = nowMs();
                if (options.preview) {
                    std::lock_guard<std::mutex> lock(camera.snapshot_mutex);
                    camera.snapshots.push_back(std::move(snapshot));
                    if (camera.snapshots.size() > 8) camera.snapshots.pop_front();
                }
                stats.corrected(id, *completed, track_end - track_begin);
                std::vector<std::optional<int>> local_ids(detections.size());
                std::vector<std::optional<uint64_t>> global_ids(detections.size());
                std::vector<reid::Observation> candidates;
                for (const auto& match : matches) {
                    const auto& detection = detections[match.detection_index];
                    local_ids[match.detection_index] = match.track_id;
                    if (options.reid && candidates.size() < 4 &&
                        !reid::cropRegion(detection, frame.image.width, frame.image.height).empty() &&
                        scheduler.wantsCrop(id, match.track_id, stamp.timestamp_ms, nowMs())) {
                        candidates.push_back({id, match.track_id, stamp.frame_id, stamp.sequence,
                            stamp.timestamp_ms, match.detection_index, detection});
                    }
                }
                reid::CropLease pending;
                if (options.reid) {
                    // 即使此帧没有行人也要推进本路时间。候选标记与轨迹状态在同一把锁下提交。
                    std::lock_guard<std::mutex> lock(association_mutex);
                    pending = feature_batches.advance(id, stamp.timestamp_ms, !candidates.empty());
                    for (const auto& match : matches) {
                        const auto& detection = detections[match.detection_index];
                        if (detection.class_id != 0) continue;
                        associator.observe(id, match.track_id, stamp.timestamp_ms);
                        global_ids[match.detection_index] = associator.globalId(id, match.track_id, stamp.timestamp_ms);
                    }
                }
                // 裁剪队列保留同一原图的租约。校正完成后就可归还检测名额。
                if (pending) camera.crop_frames.put({frame, std::move(candidates), std::move(pending)});
                else if (!candidates.empty()) stats.cropBatchExpired(id, candidates.size());
                scheduler.finishResult(id);
                log.put(stats.detectionEvent(id, *completed, local_ids, global_ids, track_begin, track_end));
            }
        } catch (const std::exception& e) { fail("tracker " + std::to_string(id) + ": " + e.what()); }
        camera.crop_frames.finish();
        --correction_left;
    };

    auto prepareCrops = [&](int id) {
        auto& camera = cameras[id];
        try {
            threadName("dual-crop" + std::to_string(id));
            Renderer renderer;
            cv::Mat resized;
            // 保持每路固定十槽。FIFO 可缩短，写入与在途推理各自仍需一个槽。
            std::array<ReusableSlot<cv::Mat>, max_osnet_queue_depth + 2> pool;
            for (auto& slot : pool) slot.initialize(256, 128, CV_8UC3);
            while (auto batch = camera.crop_frames.take()) {
                if (nowMs() - batch->frame.stamp.timestamp_ms > reid::max_sample_age_ms) {
                    stats.cropBatchExpired(id, batch->observations.size());
                    continue;
                }
                const auto bgr = renderer.convert(batch->frame);
                const double crop_begin = nowMs();
                for (const auto& observation : batch->observations) {
                    if (!scheduler.wantsCrop(id, observation.local_id, observation.timestamp_ms, nowMs())) continue;
                    std::shared_ptr<cv::Mat> rgb;
                    for (auto& slot : pool) {
                        rgb = slot.tryAcquire();
                        if (rgb) break;
                    }
                    if (!rgb) {
                        stats.cropPoolExhausted(id);
                        continue;
                    }
                    const auto region = reid::cropRegion(observation.detection, bgr.cols, bgr.rows);
                    reid::prepareCrop(bgr, region, resized, *rgb);
                    scheduler.putCrop({observation, std::move(rgb), nowMs(), batch->pending});
                }
                renderer.finish();
                stats.cropsPrepared(id, nowMs() - crop_begin);
            }
        } catch (const std::exception& e) { fail("crop " + std::to_string(id) + ": " + e.what()); }
        if (--crop_workers_left == 0) scheduler.finishCrops();
    };

    auto samplePipeline = [&] {
        std::array<DualLiveStats::QueueSample, 2> samples{};
        {
            std::lock_guard<std::mutex> lock(pairing_mutex);
            for (int id = 0; id < 2; ++id) {
                samples[id].sync_waiting = pairer.waiting(id);
                samples[id].sync_dropped = pairer.stats().dropped[id];
            }
        }
        for (int id = 0; id < 2; ++id) {
            samples[id].packet_waiting = cameras[id].packets.size();
            samples[id].scheduler = scheduler.snapshot(id);
        }
        log.put({{"type", "resources"}, {"pipeline", stats.pipelineSample(samples, npu, web_pairs)}});
    };
    threadName("dual-main");
    events << stats.metadata(config, options, {sources[0]->info(), sources[1]->info()}).dump() << std::endl;
    if (!events) throw std::runtime_error("cannot write dual-camera metadata");
    std::vector<std::thread> threads;
    threads.reserve(9);
    std::thread writer;
    PreviewWindow preview("RK3588 dual camera");
    std::string reason = "eof";
    try {
        writer = std::thread([&] {
            try {
                threadName("dual-events");
                while (auto row = log.take()) {
                    const auto& type = row->at("type");
                    if (type == "resources") {
                        auto& pipeline = row->at("pipeline");
                        pipeline["threads"] = DualLiveStats::threadSample();
                        sampler.sample(&pipeline);
                        if (!sampler.good()) throw std::runtime_error("resource sample write failed");
                    } else if (type == "pair") {
                        pairs << row->dump() << std::endl;
                        if (!pairs) throw std::runtime_error("web pair index write failed");
                    } else {
                        events << row->dump() << std::endl;
                        if (!events) throw std::runtime_error("event log write failed");
                    }
                }
                events.close();
                if (web) pairs.close();
                if (!events || (web && !pairs)) throw std::runtime_error("dual-camera log close failed");
            } catch (const std::exception& e) { fail(e.what()); }
        });
        if (web) threads.emplace_back(exportWeb);
        for (int id = 0; id < 2; ++id) {
            threads.emplace_back(capture, id);
            threads.emplace_back(decode, id);
            threads.emplace_back(track, id);
            if (options.reid) threads.emplace_back(prepareCrops, id);
        }
        if (!options.reid) scheduler.finishCrops();
        npu.start({[&](int camera, const Stamp& stamp) { stats.inferred(camera, stamp); }, submitEmbedding,
                   [&](const std::string& message) { fail(message); }});

        std::array<Renderer, 2> renderers;
        std::array<std::optional<DecodedFrame>, 2> preview_frames;
        cv::Mat canvas;
        if (options.preview) canvas = cv::Mat::zeros(600, 1600, CV_8UC3);
        double next_sample = 0;
        while ((npu.running() || correction_left) && !aborted) {
            const double now = nowMs();
            if (signal_stop && *signal_stop) { reason = "signal"; cancel(); break; }
            if (now >= end) reason = "duration";
            {
                std::lock_guard<std::mutex> lock(pairing_mutex);
                // 实摄由两路各自收到第一张窗外帧后结束。到点立即设置 stop 会
                // 吞掉窗口末尾的断流；两路都结束后，排空耗时不属于采集超时。
                if (!aborted && !pairer.finished() && stats.captureDeadlineReached(now, options.replay)) {
                    if (!options.replay) throw CaptureIoError("camera capture deadline exceeded");
                    capture_stop = true;
                }
                if (!aborted) publishPairs();
            }
            if (now >= next_sample) {
                samplePipeline();
                next_sample = now + 1000;
            }
            if (options.reid) logAssociations(now, false);
            for (int id = 0; options.preview && id < 2; ++id) {
                if (auto frame = cameras[id].previews.take(false)) preview_frames[id] = std::move(frame);
            }
            bool refreshed = preview_frames[0] && preview_frames[1];
            if (refreshed) {
                const auto left = preview_frames[0]->stamp.pair_id, right = preview_frames[1]->stamp.pair_id;
                if (left != right) {
                    preview_frames[left < right ? 0 : 1].reset();
                    refreshed = false;
                }
            }
            std::array<double, 2> preview_timestamps{};
            std::array<bool, 2> predicted{};
            for (int id = 0; refreshed && id < 2; ++id) {
                auto& camera = cameras[id];
                auto frame = std::move(preview_frames[id]);
                preview_frames[id].reset();
                preview_timestamps[id] = frame->stamp.timestamp_ms;
                std::optional<TrackerSnapshot> tracking;
                {
                    std::lock_guard<std::mutex> lock(camera.snapshot_mutex);
                    for (auto it = camera.snapshots.rbegin(); it != camera.snapshots.rend(); ++it) {
                        if (it->timestamp_ms <= frame->stamp.timestamp_ms) { tracking = *it; break; }
                    }
                }
                auto image = renderers[id].convert(*frame);
                if (tracking) {
                    const auto tracks = tracking->predictAt(frame->stamp.timestamp_ms, 500, image.cols, image.rows);
                    predicted[id] = !tracks.empty() && tracking->source_sequence != frame->stamp.sequence;
                    for (const auto& prediction : tracks) {
                        const auto& d = prediction.detection;
                        std::optional<uint64_t> global;
                        if (options.reid && d.class_id == 0) {
                            std::lock_guard<std::mutex> lock(association_mutex);
                            global = associator.globalId(id, prediction.track_id, frame->stamp.timestamp_ms);
                        }
                        static const std::array<cv::Scalar, 6> palette{{
                            {90, 235, 115}, {80, 180, 255}, {255, 220, 90},
                            {220, 110, 255}, {80, 235, 245}, {255, 165, 130}}};
                        const auto color = global ? palette[(*global - 1) % palette.size()] : cv::Scalar(202, 202, 202);
                        cv::rectangle(image, cv::Point(int(d.x1), int(d.y1)), cv::Point(int(d.x2), int(d.y2)), color, 2);
                        auto label = config.class_names.at(d.class_id) + cv::format(" %.2f L%d", d.score, prediction.track_id);
                        if (global) label += " G" + std::to_string(*global);
                        cv::putText(image, label, {int(d.x1), std::max(16, int(d.y1) - 4)},
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv::LINE_AA);
                    }
                }
                image.copyTo(canvas(cv::Rect(id * 800, 0, 800, 600)));
                renderers[id].finish();
            }
            if (refreshed) {
                preview.show(canvas);
                for (int id = 0; id < 2; ++id) stats.previewed(id, preview_timestamps[id], predicted[id]);
            }
            if (preview.opened()) {
                if (preview.closeRequested()) {
                    reason = "preview";
                    cancel();
                    break;
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }
    } catch (const CaptureIoError& e) { fail(e.what(), true); }
    catch (const std::exception& e) { fail(e.what()); }

    // 正常结束由各阶段依次 finish，保留等待项。取消时队列已经关闭并清空。
    for (auto& thread : threads) thread.join();
    npu.join();
    if (!options.replay && reason == "eof" && nowMs() >= end) reason = "duration";
    try {
        if (options.reid && !aborted) logAssociations(nowMs(), true);
        if (!aborted) samplePipeline();
    } catch (const std::exception& e) { fail(e.what()); }
    log.finish();
    if (writer.joinable()) writer.join();
    if (log.dropped()) fail("event log queue overrun");

    std::array<DualLiveStats::ChannelSummary, 2> channels;
    std::string shutdown_error;
    for (int id = 0; id < 2; ++id) {
        const auto& camera = cameras[id];
        channels[id] = {sources[id]->counters(), camera.packets.dropped(), camera.previews.dropped(),
                        camera.crop_frames.dropped(), scheduler.stats(id)};
        if (options.replay) {
            channels[id].replay_eof = replay_eof[id];
            const auto info = sources[id]->info();
            if (info.contains("negotiated_fps") && info.at("negotiated_fps").is_number())
                channels[id].replay_fps = info.at("negotiated_fps").get<double>();
        }
        try { sources[id]->stop(); }
        catch (const std::exception& e) {
            channels[id].source["shutdown_error"] = e.what();
            if (shutdown_error.empty())
                shutdown_error = "capture " + std::to_string(id) + ": " + e.what();
        }
        sources[id].reset();
    }
    // 停流失败不可覆盖运行中首个故障，也不能导致已完成的采集时段被自动重跑。
    auto summary = stats.summary(options, reason, error.empty() ? shutdown_error : error, log.dropped(),
                                 channels, pairer.stats(), capture_error);
    if (!shutdown_error.empty()) {
        summary["shutdown_error"] = shutdown_error;
        if (error.empty()) summary["error_kind"] = "capture_shutdown";
    }
    summary["cores"] = DualLiveStats::coreCounters(npu);
    const double seconds = summary.at("channels").at(0).at("window_seconds");
    summary["web"] = {{"requested_fps", options.web_fps}, {"published_pairs", web_pairs.load()},
        {"counted_pairs", window_web_pairs}, {"window_seconds", seconds},
        {"output_fps", web && seconds > 0 ? Json(window_web_pairs / seconds) : Json(nullptr)},
        {"rate_skipped", web_rate.skipped()}, {"queue_replaced", web_frames.dropped()},
        {"queue_cancelled", web_frames.cancelled()}, {"retained_pairs", web ? web->retained() : 0},
        {"retained_bytes", web ? web->retainedBytes() : 0}};
    std::ofstream output(directory / "summary.json.tmp");
    output << summary.dump(2) << '\n';
    output.close();
    if (!output) throw std::runtime_error("summary write failed");
    std::filesystem::rename(directory / "summary.json.tmp", directory / "summary.json");
    return summary;
}
}  // namespace yolo::live
