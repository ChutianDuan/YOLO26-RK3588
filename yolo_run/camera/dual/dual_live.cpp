#include "camera/dual/dual_live.h"
#include "camera/common/live_media.h"
#include "camera/dual/frame_pairer.h"
#include "metrics/dual_live_stats.h"
#include "npu/dual_npu.h"
#include "profiling/sampler.h"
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
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <thread>

namespace yolo::live {
namespace {
using Json = nlohmann::json;
struct CropBatch { DecodedFrame frame; std::vector<reid::Observation> observations; };

struct CameraState {
    LatestSlot<EncodedFrame> packets;
    LatestSlot<DecodedFrame> previews;
    LatestSlot<CropBatch> crop_frames;
    std::mutex snapshot_mutex;
    std::deque<TrackerSnapshot> snapshots;
};

double firstReplayTimestamp(const std::filesystem::path& manifest) {
    std::ifstream file(manifest);
    std::string line;
    if (!std::getline(file, line) || !std::getline(file, line))
        throw std::runtime_error("replay manifest has no frames: " + manifest.string());
    const double timestamp = Json::parse(line).at("timestamp_ms");
    if (!std::isfinite(timestamp) || timestamp < 0) throw std::runtime_error("invalid replay clock origin");
    return timestamp;
}
}  // namespace

nlohmann::json runDualLive(const AppConfig& config, const DualLiveOptions& options,
                           const volatile sig_atomic_t* signal_stop) {
    FramePairer pairer(options.sync_tolerance_ms);
    if (options.preview && !std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY"))
        throw std::runtime_error("preview needs a graphical session; use --preview off for headless runs");
    const auto& directory = options.output_dir;
    if (!std::filesystem::create_directory(directory)) throw std::runtime_error("output directory must be new");
    std::ofstream events(directory / "events.jsonl");
    trace::Sampler sampler(directory);
    if (!events || !sampler.good()) throw std::runtime_error("cannot write dual-camera output");

    DualNpu npu(config, options.osnet_model, options.shared, options.reid);
    auto& scheduler = npu.scheduler();
    std::array<std::unique_ptr<MjpegDecoder>, 2> decoders;
    for (auto& decoder : decoders) decoder = std::make_unique<MjpegDecoder>(config.inference_timeout_ms, 12);
    std::array<std::unique_ptr<FrameSource>, 2> sources;
    double replay_start = 0;
    if (options.replay) {
        const double origin = std::min(firstReplayTimestamp(options.inputs[0]), firstReplayTimestamp(options.inputs[1]));
        replay_start = nowMs() + 100;
        const ReplayClock clock{replay_start, origin};
        for (int i = 0; i < 2; ++i)
            sources[i] = replaySource(options.inputs[i], true, clock, FramePairer::queue_depth);
    } else {
        for (int i = 0; i < 2; ++i) sources[i] = cameraSource(options.inputs[i], FramePairer::queue_depth);
    }

    std::array<CameraState, 2> cameras;
    std::mutex pairing_mutex;
    LatestSlot<Json> log(trace::PacketQueue, nullptr, 256);
    std::atomic<bool> capture_stop{false}, aborted{false};
    std::atomic<int> correction_left{2}, crop_workers_left{options.reid ? 2 : 0};
    std::mutex error_mutex;
    std::string error;
    std::mutex association_mutex;
    reid::Associator associator;
    std::map<int64_t, std::vector<reid::Feature>> feature_batches;
    int64_t finalized_batch = -1;

    DualLiveStats stats(options.replay ? replay_start : nowMs(), options.warmup_seconds,
                        options.benchmark_seconds);
    const double end = stats.endMs();
    auto cancel = [&] {
        if (aborted.exchange(true)) return;
        capture_stop = true;
        scheduler.cancel();
        {
            std::lock_guard<std::mutex> lock(pairing_mutex);
            pairer.cancel();
        }
        for (auto& camera : cameras) {
            camera.packets.close();
            camera.previews.close();
            camera.crop_frames.close();
        }
    };
    auto fail = [&](const std::string& text) {
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (error.empty()) error = text;
        }
        cancel();
    };

    auto submitEmbedding = [&](OsnetResult result) {
        const auto& obs = result.observation;
        const bool expired = result.completed_ms - obs.timestamp_ms > reid::max_sample_age_ms;
        stats.osnetFinished(result, expired);
        if (!result.embedding || expired) return;
        const auto key = static_cast<int64_t>(obs.timestamp_ms / reid::batch_ms);
        std::lock_guard<std::mutex> lock(association_mutex);
        if (key <= finalized_batch) {
            stats.lateEmbedding(obs.camera_id);
        } else {
            feature_batches[key].push_back({obs, std::move(*result.embedding), result.queue_ms, result.inference_ms});
        }
    };

    auto logAssociations = [&](double now, bool flush) {
        std::vector<reid::Association> updates;
        {
            std::lock_guard<std::mutex> lock(association_mutex);
            if (!flush) {
                const auto through = static_cast<int64_t>((now - reid::max_sample_age_ms) / reid::batch_ms) - 1;
                finalized_batch = std::max(finalized_batch, through);
            }
            while (!feature_batches.empty()) {
                auto batch = feature_batches.begin();
                const double batch_end = (batch->first + 1) * reid::batch_ms;
                if (!flush && now < batch_end + reid::max_sample_age_ms) break;
                auto matches = associator.apply(std::move(batch->second), batch_end);
                feature_batches.erase(batch);
                for (auto& match : matches) updates.push_back(std::move(match));
            }
            // 保留仍可能参与未结算批次的轨迹观测。
            associator.expire(now - reid::max_sample_age_ms - reid::batch_ms);
        }
        for (const auto& update : updates) log.put(stats.associationEvent(update, now));
    };

    // 采集线程和主循环共用这把锁，按配对顺序移交压缩包租约。
    auto publishPairs = [&] {
        while (auto pair = pairer.take(nowMs())) {
            for (size_t id = 0; id < cameras.size(); ++id)
                cameras[id].packets.put(std::move((*pair)[id]));
        }
    };
    auto capture = [&](int id) {
        try {
            while (!capture_stop) {
                auto packet = sources[id]->next(capture_stop);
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
            if (pairer.finished()) for (auto& camera : cameras) camera.packets.finish();
        } catch (const std::exception& e) { fail("capture " + std::to_string(id) + ": " + e.what()); }
    };

    auto decode = [&](int id) {
        auto& camera = cameras[id];
        try {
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
                stats.corrected(id, *completed);
                std::vector<std::optional<int>> local_ids(detections.size());
                std::vector<std::optional<uint64_t>> global_ids(detections.size());
                std::vector<reid::Observation> candidates;
                // 此处只同步跨路轨迹状态，裁剪筛选和调度在这把锁之外。
                if (options.reid) {
                    std::lock_guard<std::mutex> lock(association_mutex);
                    for (const auto& match : matches) {
                        const auto& detection = detections[match.detection_index];
                        if (detection.class_id != 0) continue;
                        associator.observe(id, match.track_id, stamp.timestamp_ms);
                        global_ids[match.detection_index] = associator.globalId(id, match.track_id, stamp.timestamp_ms);
                    }
                }
                for (const auto& match : matches) {
                    const auto& detection = detections[match.detection_index];
                    local_ids[match.detection_index] = match.track_id;
                    if (options.reid && candidates.size() < 4 &&
                        !reid::cropRegion(detection, frame.image.width, frame.image.height).empty() &&
                        scheduler.wantsCrop(id, match.track_id, stamp.timestamp_ms)) {
                        candidates.push_back({id, match.track_id, stamp.frame_id, stamp.sequence,
                            stamp.timestamp_ms, match.detection_index, detection});
                    }
                }
                // 裁剪队列保留同一原图的租约。校正完成后就可归还检测名额。
                if (!candidates.empty()) camera.crop_frames.put({frame, std::move(candidates)});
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
            Renderer renderer;
            cv::Mat resized;
            // 每路预留八个排队槽和写入、推理各一个槽。
            std::array<std::shared_ptr<cv::Mat>, 10> pool;
            for (auto& slot : pool) slot = std::make_shared<cv::Mat>(256, 128, CV_8UC3);
            while (auto batch = camera.crop_frames.take()) {
                if (nowMs() - batch->frame.stamp.timestamp_ms > reid::max_sample_age_ms) {
                    stats.cropBatchExpired(id, batch->observations.size());
                    continue;
                }
                const auto bgr = renderer.convert(batch->frame);
                const double crop_begin = nowMs();
                for (const auto& observation : batch->observations) {
                    if (!scheduler.wantsCrop(id, observation.local_id, observation.timestamp_ms)) continue;
                    auto slot = std::find_if(pool.begin(), pool.end(), [](const auto& item) {
                        // 只有池自身持有引用时，才能覆盖这张 RGB 小图。
                        return item.use_count() == 1;
                    });
                    if (slot == pool.end()) {
                        stats.cropPoolExhausted(id);
                        continue;
                    }
                    const auto region = reid::cropRegion(observation.detection, bgr.cols, bgr.rows);
                    reid::prepareCrop(bgr, region, resized, **slot);
                    scheduler.putCrop({observation, *slot, nowMs()});
                }
                renderer.finish();
                stats.cropsPrepared(id, nowMs() - crop_begin);
            }
        } catch (const std::exception& e) { fail("crop " + std::to_string(id) + ": " + e.what()); }
        if (--crop_workers_left == 0) scheduler.finishCrops();
    };

    log.put(stats.metadata(config, options, {sources[0]->info(), sources[1]->info()}));
    std::vector<std::thread> threads;
    threads.reserve(8);
    std::thread writer;
    bool preview_opened = false;
    std::string reason = "eof";
    try {
        writer = std::thread([&] {
            try {
                while (auto row = log.take()) {
                    events << row->dump() << '\n';
                    if (!events) throw std::runtime_error("event log write failed");
                }
                events.flush();
                if (!events) throw std::runtime_error("event log flush failed");
            } catch (const std::exception& e) { fail(e.what()); }
        });
        for (int id = 0; id < 2; ++id) {
            threads.emplace_back(capture, id);
            threads.emplace_back(decode, id);
            threads.emplace_back(track, id);
            if (options.reid) threads.emplace_back(prepareCrops, id);
        }
        if (!options.reid) scheduler.finishCrops();
        npu.start({[&](int camera, const Stamp& stamp) { stats.inferred(camera, stamp); }, submitEmbedding, fail});

        std::array<Renderer, 2> renderers;
        std::array<std::optional<DecodedFrame>, 2> preview_frames;
        cv::Mat canvas;
        if (options.preview) canvas = cv::Mat::zeros(600, 1600, CV_8UC3);
        double next_sample = 0;
        while ((npu.running() || correction_left) && !aborted) {
            const double now = nowMs();
            if (signal_stop && *signal_stop) { reason = "signal"; cancel(); break; }
            if (now >= end) { reason = "duration"; capture_stop = true; }
            {
                std::lock_guard<std::mutex> lock(pairing_mutex);
                if (!aborted) publishPairs();
            }
            if (now >= next_sample) {
                sampler.sample();
                if (!sampler.good()) throw std::runtime_error("resource sample write failed");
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
            for (int id = 0; refreshed && id < 2; ++id) {
                auto& camera = cameras[id];
                auto frame = std::move(preview_frames[id]);
                preview_frames[id].reset();
                std::optional<TrackerSnapshot> tracking;
                {
                    std::lock_guard<std::mutex> lock(camera.snapshot_mutex);
                    for (auto it = camera.snapshots.rbegin(); it != camera.snapshots.rend(); ++it) {
                        if (it->timestamp_ms <= frame->stamp.timestamp_ms) { tracking = *it; break; }
                    }
                }
                auto image = renderers[id].convert(*frame);
                if (tracking) {
                    if (tracking->source_sequence != frame->stamp.sequence) stats.predicted(id);
                    for (const auto& prediction : tracking->predictAt(frame->stamp.timestamp_ms, 500, image.cols, image.rows)) {
                        const auto& d = prediction.detection;
                        const cv::Scalar color(70, 220, 110);
                        cv::rectangle(image, cv::Point(int(d.x1), int(d.y1)), cv::Point(int(d.x2), int(d.y2)), color, 2);
                        auto label = config.class_names.at(d.class_id) + " L" + std::to_string(prediction.track_id);
                        if (options.reid && d.class_id == 0) {
                            std::lock_guard<std::mutex> lock(association_mutex);
                            if (auto global = associator.globalId(id, prediction.track_id, frame->stamp.timestamp_ms))
                                label += " G" + std::to_string(*global);
                        }
                        cv::putText(image, label, {int(d.x1), std::max(16, int(d.y1) - 4)},
                            cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv::LINE_AA);
                    }
                }
                image.copyTo(canvas(cv::Rect(id * 800, 0, 800, 600)));
                renderers[id].finish();
                stats.previewed(id);
            }
            if (refreshed) { cv::imshow("RK3588 dual camera", canvas); preview_opened = true; }
            if (preview_opened) {
                const int key = cv::waitKey(1);
                if (key == 27 || key == 'q') { reason = "preview"; cancel(); break; }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
        }
    } catch (const std::exception& e) { fail(e.what()); }

    // 正常结束由各阶段依次 finish，保留等待项。取消时队列已经关闭并清空。
    for (auto& thread : threads) thread.join();
    npu.join();
    if (reason == "eof" && nowMs() >= end) reason = "duration";
    try {
        if (options.reid && !aborted) logAssociations(nowMs(), true);
        if (preview_opened) cv::destroyWindow("RK3588 dual camera");
    } catch (const std::exception& e) { fail(e.what()); }
    log.finish();
    if (writer.joinable()) writer.join();
    if (log.dropped()) fail("event log queue overrun");

    std::array<DualLiveStats::ChannelSummary, 2> channels;
    for (int id = 0; id < 2; ++id) {
        const auto& camera = cameras[id];
        channels[id] = {sources[id]->counters(), camera.packets.dropped(), camera.previews.dropped(),
                        camera.crop_frames.dropped(), scheduler.stats(id)};
        sources[id].reset();
    }
    const auto summary = stats.summary(options, reason, error, log.dropped(), channels, pairer.stats());
    std::ofstream output(directory / "summary.json");
    output << summary.dump(2) << '\n';
    output.close();
    if (!output) throw std::runtime_error("summary write failed");
    return summary;
}
}  // namespace yolo::live
