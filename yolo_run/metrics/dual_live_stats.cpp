#include "metrics/dual_live_stats.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace yolo::live {
namespace {
using Json = nlohmann::json;

Json boxJson(const Detection& detection) {
    return {detection.x1, detection.y1, detection.x2, detection.y2};
}

template <size_t N>
std::optional<size_t> percentile(const std::array<uint64_t, N>& bins, double q) {
    uint64_t total = 0;
    for (auto count : bins) total += count;
    if (!total) return {};
    const auto rank = static_cast<uint64_t>(std::ceil(q * total));
    uint64_t seen = 0;
    for (size_t bin = 0; bin < bins.size(); ++bin) {
        seen += bins[bin];
        if (seen >= rank) return bin;
    }
    return {};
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

void DualLiveStats::captured(int id, double timestamp_ms) {
    if (!inWindow(timestamp_ms)) return;
    auto& camera = channels_[id];
    if (!camera.valid) camera.first_ms = timestamp_ms;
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

void DualLiveStats::corrected(int id, const DetectionResult& detection) {
    const double timestamp_ms = detection.frame.stamp.timestamp_ms;
    if (!inWindow(timestamp_ms)) return;
    auto& camera = channels_[id];
    ++camera.corrected;
    const double age = detection.detected_ms - timestamp_ms;
    const auto max_bin = static_cast<double>(camera.detection_age.size() - 1);
    const auto bin = static_cast<size_t>(std::clamp(std::ceil(age), 0.0, max_bin));
    ++camera.detection_age[bin];
}

void DualLiveStats::cropBatchExpired(int id, size_t count) {
    channels_[id].crop_before_resize_expired += count;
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

void DualLiveStats::predicted(int id) {
    ++channels_[id].predicted;
}

void DualLiveStats::previewed(int id) {
    ++channels_[id].previews;
}

Json DualLiveStats::metadata(const AppConfig& config, const DualLiveOptions& options, Json sources) const {
    return {{"type", "meta"}, {"schema_version", 1}, {"coordinates", "original_xyxy"},
            {"sources", std::move(sources)}, {"model", config.model_path},
            {"osnet_model", options.reid ? options.osnet_model.string() : ""},
            {"schedule", options.shared ? "shared" : "dedicated"}, {"reid", options.reid},
            {"window_start_ms", begin_ms_}, {"benchmark_seconds", benchmark_seconds_},
            {"sync_tolerance_ms", options.sync_tolerance_ms}};
}

Json DualLiveStats::detectionEvent(int id, const DetectionResult& detection,
                                   const std::vector<std::optional<int>>& local_ids,
                                   const std::vector<std::optional<uint64_t>>& global_ids,
                                   double track_begin_ms, double track_end_ms) const {
    const auto& frame = detection.frame;
    const auto& stamp = frame.stamp;
    const auto& result = detection.result;
    Json boxes = Json::array();
    for (size_t i = 0; i < result.detections.size(); ++i) {
        const auto& box = result.detections[i];
        boxes.push_back({{"det_id", i}, {"class_id", box.class_id}, {"score", box.score},
                         {"det_xyxy", boxJson(box)}, {"local_id", local_ids[i] ? Json(*local_ids[i]) : Json(nullptr)},
                         {"global_id", global_ids[i] ? Json(*global_ids[i]) : Json(nullptr)}});
    }
    return {{"type", "detection"}, {"camera_id", id}, {"frame_id", stamp.frame_id}, {"pair_id", stamp.pair_id},
            {"source_sequence", stamp.sequence}, {"timestamp_ms", stamp.timestamp_ms},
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
            {"osnet_ms", feature.inference_ms}, {"association_age_ms", now_ms - obs.timestamp_ms}};
}

Json DualLiveStats::detectionLatency(const Channel& channel) {
    Json latency = Json::object();
    for (auto [name, q] : {std::pair{"p50", 0.50}, {"p95", 0.95}, {"p99", 0.99}}) {
        const auto value = percentile(channel.detection_age, q);
        latency[name] = value ? Json(*value) : Json(nullptr);
    }
    latency["overflow"] = channel.detection_age.back();
    return latency;
}

Json DualLiveStats::summary(const DualLiveOptions& options, const std::string& stop_reason,
                            const std::string& error, uint64_t log_dropped,
                            const std::array<ChannelSummary, 2>& inputs,
                            const FramePairer::Stats& pairing) const {
    Json channels = Json::array();
    bool passed = benchmark_seconds_ > 0 && stop_reason == "duration" && error.empty();
    for (size_t id = 0; id < channels_.size(); ++id) {
        const auto& camera = channels_[id];
        const auto& input = inputs[id];
        const auto latency = detectionLatency(camera);
        // 按源时间判断是否进入窗口，正常排空时晚于窗口完成的检测仍可计入。
        double seconds = benchmark_seconds_;
        if (seconds <= 0 && camera.valid > 1)
            seconds = (camera.last_ms - camera.first_ms) * camera.valid / (camera.valid - 1) / 1000;
        const uint64_t inferred = camera.inferred;
        const double fps = seconds > 0 ? inferred / seconds : 0;
        const double coverage = camera.valid ? double(inferred) / camera.valid : 0;
        passed &= fps >= 29.5 && coverage >= 0.99 && camera.corrected == inferred &&
            !latency["p99"].is_null() && latency["p99"].get<size_t>() <= 150;
        channels.push_back({{"camera_id", id}, {"source", input.source},
            {"valid_source_frames", camera.valid}, {"inferred", inferred}, {"corrected", camera.corrected},
            {"detection_fps", fps}, {"detection_coverage", coverage}, {"capture_to_detection_ms", latency},
            {"decoded", camera.decoded}, {"capture_queue_replaced", input.packets_replaced},
            {"sync_dropped", pairing.dropped[id]},
            {"decode_pool_dropped", camera.decode_pool_dropped}, {"detection_queue_replaced", input.scheduler.replaced},
            {"preview_frames", camera.previews}, {"preview_queue_replaced", input.previews_replaced},
            {"predicted_frames", camera.predicted}, {"crop_frame_replaced", input.crop_frames_replaced},
            {"crop_queue_replaced", input.scheduler.crop_replaced}, {"crop_queue_expired", input.scheduler.crop_expired},
            {"crop_before_resize_expired", camera.crop_before_resize_expired}, {"crop_cpu_ms", camera.crop_cpu_ms},
            {"crop_pool_dropped", camera.crop_pool_dropped}, {"osnet_runs", camera.embeddings},
            {"osnet_total_ms", camera.osnet_total_ms}, {"osnet_invalid", camera.invalid_embeddings},
            {"osnet_stale", camera.stale_embeddings}, {"association_events", camera.associations}});
    }
    return {{"status", error.empty() ? "completed" : "error"}, {"stop_reason", error.empty() ? stop_reason : "error"},
            {"error", error}, {"schedule", options.shared ? "shared" : "dedicated"}, {"reid", options.reid},
            {"thresholds_passed", passed}, {"event_log_dropped", log_dropped},
            {"frame_sync", {{"tolerance_ms", options.sync_tolerance_ms}, {"matched_pairs", pairing.matched},
                            {"max_skew_ms", pairing.matched ? Json(pairing.max_skew_ms) : Json(nullptr)}}},
            {"channels", std::move(channels)}};
}

}  // namespace yolo::live
