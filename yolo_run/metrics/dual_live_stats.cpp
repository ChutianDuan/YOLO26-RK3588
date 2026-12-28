#include "metrics/dual_live_stats.h"
#include "camera/common/capture_error.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <unistd.h>
#include <utility>

namespace yolo::live {
namespace {
using Json = nlohmann::json;

Json boxJson(const Detection& detection) {
    return {detection.x1, detection.y1, detection.x2, detection.y2};
}

}  // namespace

DualLiveStats::DualLiveStats(double started_ms, double warmup_seconds, double benchmark_seconds)
    : begin_ms_(started_ms + 1000 * warmup_seconds),
      end_ms_(benchmark_seconds > 0 ? begin_ms_ + 1000 * benchmark_seconds
                                    : std::numeric_limits<double>::infinity()),
      benchmark_seconds_(benchmark_seconds) {}

bool DualLiveStats::inWindow(double timestamp_ms) const {
    return timestamp_ms >= begin_ms_ && timestamp_ms < end_ms_;
}

bool DualLiveStats::captureDeadlineReached(double now_ms, bool replay) const {
    return now_ms >= end_ms_ + (replay ? 0 : camera_grace_ms);
}

void DualLiveStats::captured(int id, double timestamp_ms) {
    auto& camera = channels_[id];
    if (timestamp_ms < begin_ms_) {
        camera.seen_during_warmup = true;
        return;
    }
    if (!inWindow(timestamp_ms)) return;
    const auto valid = camera.valid.load();
    if (!valid) {
        camera.first_ms = timestamp_ms;
    } else {
        camera.last_period_ms = timestamp_ms - camera.last_ms;
        if (valid == 1) camera.first_period_ms = camera.last_period_ms;
    }
    camera.last_ms = timestamp_ms;
    ++camera.valid;
}

void DualLiveStats::decoded(int id, bool has_surface) {
    auto& camera = channels_[id];
    if (has_surface) ++camera.decoded;
    else ++camera.decode_pool_dropped;
}

void DualLiveStats::inferred(int id, const Stamp& stamp) {
    if (inWindow(stamp.timestamp_ms)) ++channels_[id].inferred;
}

void DualLiveStats::corrected(int id, const DetectionResult& detection, double track_ms) {
    const double timestamp_ms = detection.frame.stamp.timestamp_ms;
    if (!inWindow(timestamp_ms)) return;
    auto& camera = channels_[id];
    ++camera.corrected;
    camera.detection_age.add(detection.detected_ms - timestamp_ms);
    camera.decode.add(detection.frame.decode_ms);
    camera.queue.add(detection.result.queue_wait_ms);
    camera.rga.add(detection.result.preprocess_ms);
    camera.rknn.add(detection.result.infer_ms);
    camera.postprocess.add(detection.result.postprocess_ms);
    camera.track.add(track_ms);
}

void DualLiveStats::cropBatchExpired(int id, size_t count) {
    channels_[id].crop_before_resize_expired.fetch_add(count, std::memory_order_relaxed);
}

void DualLiveStats::cropPoolExhausted(int id) {
    ++channels_[id].crop_pool_dropped;
}

void DualLiveStats::cropsPrepared(int id, double elapsed_ms) {
    channels_[id].crop_cpu_ms += elapsed_ms;
}

void DualLiveStats::osnetFinished(const OsnetResult& result, bool expired) {
    auto& camera = channels_[result.observation.camera_id];
    ++camera.embeddings;
    camera.osnet_total_ms += result.inference_ms;
    if (!result.embedding) ++camera.invalid_embeddings;
    else if (expired) ++camera.stale_embeddings;
}

void DualLiveStats::lateEmbedding(int id) {
    ++channels_[id].stale_embeddings;
}

void DualLiveStats::previewed(int id, double timestamp_ms, bool predicted) {
    auto& camera = channels_[id];
    ++camera.previews;
    if (predicted) ++camera.predicted;
    if (!inWindow(timestamp_ms)) return;
    ++camera.window_previews;
    if (predicted) ++camera.window_predicted;
}

Json DualLiveStats::metadata(const AppConfig& config, const DualLiveOptions& options, Json sources) const {
    return {{"type", "meta"}, {"schema_version", 1}, {"coordinates", "original_xyxy"},
            {"sources", std::move(sources)}, {"model", config.model_path},
            {"labels", config.class_names}, {"model_width", config.input_width}, {"model_height", config.input_height},
            {"output_interface", config.output_interface}, {"conf_threshold", config.conf_threshold},
            {"class_conf_thresholds", config.class_conf_thresholds},
            {"preview", options.preview}, {"web_fps", options.web_fps},
            {"osnet_model", options.reid ? options.osnet_model.string() : ""},
            {"osnet_interval_ms", options.osnet_interval_ms},
            {"osnet_queue_depth", options.osnet_queue_depth},
            {"schedule", options.shared ? "shared" : "dedicated"}, {"reid", options.reid},
            {"association_batch_ms", reid::batch_ms}, {"association_max_wait_ms", reid::max_sample_age_ms},
            {"association_settlement", "both_trackers_advanced_and_crops_released_or_timeout"},
            {"window_start_ms", begin_ms_}, {"window_end_ms", std::isfinite(end_ms_) ? Json(end_ms_) : Json(nullptr)},
            {"benchmark_seconds", benchmark_seconds_}, {"warmup_seconds", options.warmup_seconds},
            {"sync_tolerance_ms", options.sync_tolerance_ms}};
}

Json DualLiveStats::detectionEvent(int id, const DetectionResult& detection,
                                   const std::vector<std::optional<int>>& local_ids,
                                   const std::vector<std::optional<uint64_t>>& global_ids,
                                   double track_begin_ms, double track_end_ms) const {
    const auto& frame = detection.frame;
    const auto& stamp = frame.stamp;
    const auto& result = detection.result;
    if (local_ids.size() != result.detections.size() || global_ids.size() != result.detections.size())
        throw std::invalid_argument("dual-camera track IDs do not align with detections");
    Json boxes = Json::array();
    for (size_t i = 0; i < result.detections.size(); ++i) {
        const auto& box = result.detections[i];
        boxes.push_back({{"det_id", i}, {"class_id", box.class_id}, {"score", box.score},
                         {"det_xyxy", boxJson(box)}, {"local_id", local_ids[i] ? Json(*local_ids[i]) : Json(nullptr)},
                         {"global_id", global_ids[i] ? Json(*global_ids[i]) : Json(nullptr)}});
    }
    return {{"type", "detection"}, {"camera_id", id}, {"frame_id", stamp.frame_id}, {"pair_id", stamp.pair_id},
            {"source_sequence", stamp.sequence}, {"timestamp_ms", stamp.timestamp_ms},
            {"raw_timestamp_ms", stamp.raw_timestamp_ms}, {"arrival_ms", stamp.arrival_ms},
            {"paired_ms", stamp.paired_ms}, {"pair_skew_ms", stamp.pair_skew_ms},
            {"queued_ms", detection.queued_ms}, {"dispatched_ms", detection.dispatched_ms},
            {"dispatch_order", stamp.dispatch}, {"detected_ms", detection.detected_ms},
            {"track_begin_ms", track_begin_ms}, {"track_end_ms", track_end_ms},
            {"timestamp_clock", stamp.clock}, {"counted", inWindow(stamp.timestamp_ms)},
            {"core", detection.core}, {"decode_ms", frame.decode_ms}, {"rga_ms", result.preprocess_ms},
            {"queue_ms", result.queue_wait_ms}, {"rknn_ms", result.infer_ms},
            {"input_bind_ms", result.input_bind_ms}, {"rknn_run_ms", result.rknn_run_ms},
            {"output_get_ms", result.output_get_ms}, {"postprocess_ms", result.postprocess_ms},
            {"track_ms", track_end_ms - track_begin_ms}, {"reorder_ms", track_begin_ms - detection.detected_ms},
            {"capture_to_detection_ms", detection.detected_ms - stamp.timestamp_ms}, {"detections", std::move(boxes)}};
}

Json DualLiveStats::associationEvent(const reid::Association& association, double now_ms) {
    const auto& feature = association.feature;
    const auto& obs = feature.observation;
    ++channels_[obs.camera_id].associations;
    return {{"type", "association"}, {"camera_id", obs.camera_id}, {"frame_id", obs.frame_id},
            {"source_sequence", obs.sequence}, {"timestamp_ms", obs.timestamp_ms}, {"det_id", obs.det_id},
            {"local_id", obs.local_id}, {"det_xyxy", boxJson(obs.detection)}, {"score", obs.detection.score},
            {"global_id", association.global_id}, {"osnet_queue_ms", feature.queue_ms},
            {"method", association.method}, {"similarity", association.similarity ? Json(*association.similarity) : Json(nullptr)},
            {"core", 2}, {"completed_ms", feature.completed_ms}, {"counted", inWindow(obs.timestamp_ms)},
            {"osnet_ms", feature.inference_ms}, {"association_age_ms", now_ms - obs.timestamp_ms}};
}

Json DualLiveStats::coreCounters(const DualNpu& npu) {
    Json cores = Json::array();
    for (size_t core = 0; core < npu.counters().size(); ++core) {
        const auto& counts = npu.counters()[core];
        cores.push_back({{"core", core}, {"detections", counts.detections.load()},
                         {"osnet_runs", counts.osnet_runs.load()}});
    }
    return cores;
}

Json DualLiveStats::pipelineSample(const std::array<QueueSample, 2>& samples, const DualNpu& npu,
                                   uint64_t web_pairs) const {
    Json channels = Json::array();
    for (size_t camera = 0; camera < samples.size(); ++camera) {
        const auto& sample = samples[camera];
        const auto& pending = sample.scheduler;
        const auto& counts = channels_[camera];
        // 从下游向上游取累计计数，避免同一快照内校正数超过推理数。
        const auto corrected = counts.corrected.load();
        const auto inferred = counts.inferred.load();
        const auto valid = counts.valid.load();
        channels.push_back({{"camera_id", camera}, {"packet_waiting", sample.packet_waiting},
            {"valid_source_frames", valid}, {"inferred", inferred}, {"corrected", corrected},
            {"window_predicted_frames", counts.window_predicted}, {"window_preview_frames", counts.window_previews},
            {"sync_dropped", sample.sync_dropped},
            {"sync_waiting", sample.sync_waiting}, {"detection_waiting", pending.waiting},
            {"outstanding", pending.outstanding}, {"crop_waiting", pending.crops},
            {"crop_capacity", pending.crop_capacity},
            {"detection_replaced", pending.stats.replaced}, {"crop_replaced", pending.stats.crop_replaced}});
    }
    return {{"sampled_ms", nowMs()}, {"channels", std::move(channels)}, {"cores", coreCounters(npu)},
            {"web_pairs", web_pairs}};
}

Json DualLiveStats::threadSample() {
    // 在日志线程读取累计用户态和内核态 CPU tick。线程可能在枚举后即退出。
    Json threads = Json::array();
    const long hz = sysconf(_SC_CLK_TCK);
    if (hz <= 0) return threads;
    std::error_code ec;
    const std::filesystem::directory_iterator end;
    for (std::filesystem::directory_iterator it("/proc/self/task", ec); !ec && it != end; it.increment(ec)) {
        std::string line;
        if (!std::getline(std::ifstream(it->path() / "stat"), line)) continue;
        const auto open = line.find('('), close = line.rfind(')');
        if (open == std::string::npos || close == std::string::npos || close <= open) continue;
        const auto name = line.substr(open + 1, close - open - 1);
        if (name.rfind("dual-", 0) != 0) continue;
        std::istringstream fields(line.substr(close + 1));
        std::string state, ignored;
        uint64_t user_ticks = 0, system_ticks = 0;
        int cpu = 0, tid = 0;
        if (!(std::istringstream(line) >> tid) || !(fields >> state)) continue;
        // /proc/<tid>/stat 的 utime、stime 和 processor 分别为字段 14、15、39。
        for (int column = 4; column < 14; ++column) fields >> ignored;
        fields >> user_ticks >> system_ticks;
        for (int column = 16; column < 39; ++column) fields >> ignored;
        if (!(fields >> cpu)) continue;
        threads.push_back({{"tid", tid}, {"name", name}, {"state", state}, {"last_cpu", cpu},
                           {"cpu_ms", (user_ticks + system_ticks) * 1000.0 / hz}});
    }
    return threads;
}

bool DualLiveStats::replayCoversWindow(size_t id, const ChannelSummary& input) const {
    const auto& channel = channels_[id];
    if (channel.valid.load() < 2) return false;
    // 两路共用计量起点，不能给晚启动的源单独平移时间轴。已经在预热段
    // 到达的源不受启动偏移影响。无预热时允许不足一帧的相位差。
    // 只用两端相邻的真实周期，并用有效的清单帧率封顶，避免中途缺帧
    // 把平均周期拉大。微秒时间戳取整时，末帧与末周期各允许 1 微秒误差。
    const auto nominal_ms = input.replay_fps > 0 && std::isfinite(input.replay_fps)
        ? 1000.0 / input.replay_fps : std::numeric_limits<double>::infinity();
    const double initial_ms = std::min(channel.first_period_ms, nominal_ms);
    if (!channel.seen_during_warmup && channel.first_ms - begin_ms_ >= initial_ms - .001)
        return false;
    // 非 EOF 表示该路回放已到截止时间。自然耗尽时，末帧必须覆盖到窗口末端。
    return !input.replay_eof ||
           channel.last_ms + std::min(channel.last_period_ms, nominal_ms) >= end_ms_ - .002;
}

Json DualLiveStats::summary(const DualLiveOptions& options, const std::string& stop_reason,
                            const std::string& error, uint64_t log_dropped,
                            const std::array<ChannelSummary, 2>& inputs,
                            const FramePairer::Stats& pairing, bool capture_error) const {
    Json channels = Json::array();
    auto reason = stop_reason;
    const bool timed_replay = options.replay && benchmark_seconds_ > 0 && error.empty() &&
                              (reason == "eof" || reason == "duration");
    std::array<bool, 2> covers{};
    if (timed_replay) {
        for (size_t id = 0; id < channels_.size(); ++id)
            covers[id] = replayCoversWindow(id, inputs[id]);
        // 推理、OSNet、Web 排空耗时不参与回放计量窗口判定。
        reason = covers[0] && covers[1] ? "duration" : "eof";
    }
    const bool full_window = benchmark_seconds_ > 0 && reason == "duration" && error.empty();
    bool passed = full_window && !log_dropped;
    for (size_t id = 0; id < channels_.size(); ++id) {
        const auto& camera = channels_[id];
        const auto& input = inputs[id];
        const auto latency = camera.detection_age.summary();
        const auto valid = camera.valid.load();
        const auto inferred = camera.inferred.load();
        const auto corrected = camera.corrected.load();
        // 按源时间判断是否进入窗口，正常排空时晚于窗口完成的检测仍可计入。
        double seconds = full_window ? benchmark_seconds_ : 0;
        if (seconds <= 0 && valid > 1)
            seconds = (camera.last_ms - camera.first_ms) * valid / (valid - 1) / 1000;
        const double fps = seconds > 0 ? inferred / seconds : 0;
        const double coverage = valid ? double(inferred) / valid : 0;
        passed &= fps >= 29.5 && coverage >= 0.99 && corrected == inferred && latency["count"] == inferred &&
            !latency["p99"].is_null() && latency["p99"].get<size_t>() <= 150;
        auto rate = [seconds](uint64_t frames) { return seconds > 0 ? Json(frames / seconds) : Json(nullptr); };
        channels.push_back({{"camera_id", id}, {"source", input.source},
            {"valid_source_frames", valid}, {"inferred", inferred}, {"corrected", corrected},
            {"window_seconds", seconds}, {"capture_fps", rate(valid)},
            {"prediction_fps", rate(camera.window_predicted)}, {"output_fps", rate(camera.window_previews)},
            {"window_predicted_frames", camera.window_predicted}, {"window_preview_frames", camera.window_previews},
            {"detection_drop_rate", valid ? Json(1.0 - coverage) : Json(nullptr)},
            {"detection_fps", fps}, {"detection_coverage", coverage}, {"capture_to_detection_ms", latency},
            {"stage_ms", {{"decode", camera.decode.summary()}, {"queue", camera.queue.summary()},
                          {"rga", camera.rga.summary()}, {"rknn", camera.rknn.summary()},
                          {"postprocess", camera.postprocess.summary()}, {"track", camera.track.summary()}}},
            {"decoded", camera.decoded}, {"capture_queue_replaced", input.packets_replaced},
            {"sync_dropped", pairing.dropped[id]},
            {"sync_drop_reasons", {{"overflow", pairing.overflow[id]}, {"timeout", pairing.timeout[id]},
                  {"outside_tolerance", pairing.outside_tolerance[id]}, {"superseded", pairing.superseded[id]},
                  {"unpaired_eof", pairing.unpaired_eof[id]}, {"cancelled", pairing.cancelled[id]}}},
            {"decode_pool_dropped", camera.decode_pool_dropped}, {"detection_queue_replaced", input.scheduler.replaced},
            {"preview_frames", camera.previews}, {"preview_queue_replaced", input.previews_replaced},
            {"predicted_frames", camera.predicted}, {"crop_frame_replaced", input.crop_frames_replaced},
            {"crop_queue_replaced", input.scheduler.crop_replaced}, {"crop_queue_expired", input.scheduler.crop_expired},
            {"crop_before_resize_expired", camera.crop_before_resize_expired.load()}, {"crop_cpu_ms", camera.crop_cpu_ms},
            {"crop_pool_dropped", camera.crop_pool_dropped}, {"osnet_runs", camera.embeddings},
            {"osnet_total_ms", camera.osnet_total_ms}, {"osnet_invalid", camera.invalid_embeddings},
            {"osnet_stale", camera.stale_embeddings}, {"association_events", camera.associations}});
        if (timed_replay) channels.back()["replay_covers_window"] = covers[id];
    }
    return {{"status", error.empty() ? "completed" : "error"}, {"stop_reason", error.empty() ? reason : "error"},
            {"error", error}, {"schedule", options.shared ? "shared" : "dedicated"}, {"reid", options.reid},
            {"osnet_interval_ms", options.osnet_interval_ms}, {"osnet_queue_depth", options.osnet_queue_depth},
            {"association_batch_ms", reid::batch_ms},
            {"retryable_capture_error", !error.empty() && capture_error && !options.replay},
            {"error_kind", error.empty() ? Json(nullptr) : Json(capture_error ? "capture_io" : "pipeline")},
            {"full_window", full_window}, {"benchmark_seconds", benchmark_seconds_},
            {"thresholds_passed", passed}, {"event_log_dropped", log_dropped},
            {"frame_sync", {{"tolerance_ms", options.sync_tolerance_ms}, {"matched_pairs", pairing.matched},
                            {"skew_ms", pairing.skew.summary()},
                            {"max_skew_ms", pairing.matched ? Json(pairing.max_skew_ms) : Json(nullptr)}}},
            {"channels", std::move(channels)}};
}

}  // namespace yolo::live
