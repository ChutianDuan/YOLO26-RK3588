#include "metrics/multi_stats.h"
#include "tracking/byte_tracker.h"
#include "video/multi_video.h"
#include <utility>

namespace yolo::multi {
namespace {
Json detectionJson(const Detection& d, const AppConfig& config) {
    return {{"class_id", d.class_id}, {"class_name", config.class_names.at(d.class_id)},
        {"score", d.score}, {"bbox", {d.x1, d.y1, d.x2, d.y2}}};
}
} // namespace

Json ChannelStats::summary(const ChannelInfo& channel, const QueueStats& queue,
                           const ChannelStatus& status, double seconds) const {
    return {{"channel_id", channel.id}, {"input", channel.path.string()}, {"width", channel.width}, {"height", channel.height},
        {"source_fps", channel.fps}, {"advertised_frames", channel.expected_frames}, {"grabbed", grabbed.load()},
        {"rotation_pool", channel.rotation_slots},
        {"frame_count_mismatch", frame_count_mismatch.load()},
        {"decoded", decoded.load()}, {"decode_late_dropped", late_dropped.load()}, {"pool_dropped", pool_dropped.load()},
        {"inference_count", inferred.load()}, {"accepted_results", accepted.load()},
        {"stale_results", stale_results.load()}, {"output_frames", output_frames.load()},
        {"recorded_frames", recorded.load()}, {"repeated_frames", repeated.load()},
        {"output_ticks_skipped", output_skipped.load()},
        {"detection_rate_skipped", rate_skipped.load()},
        {"tracking", {{"prediction_frames", prediction_frames.load()}, {"correction_frames", correction_frames.load()},
            {"predicted_boxes", predicted_boxes.load()}, {"lost_predictions", lost_boxes.load()}}},
        {"detection_fps", seconds > 0 ? inferred / seconds : 0},
        {"output_fps", seconds > 0 ? output_frames / seconds : 0},
        {"core_results", {cores[0].load(), cores[1].load(), cores[2].load()}},
        {"scheduler", {{"dispatched", queue.dispatched}, {"replaced", queue.replaced}, {"cancelled", queue.cancelled},
            {"pending", queue.pending}, {"busy", queue.busy}, {"eof", queue.eof}}},
        {"event_queue_peak", event_peak}, {"event_dropped", event_dropped.load()},
        {"source_done", status.source_done.load()}, {"source_error", status.source_error},
        {"output_error", status.output_error}, {"record_error", status.record_error},
        {"timing", {{"decode", decode_ms.json()}, {"queue_wait", queue_ms.json()},
            {"preprocess", preprocess_ms.json()}, {"infer", infer_ms.json()}, {"postprocess", postprocess_ms.json()},
            {"source_to_result", result_ms.json()}, {"output_latency", output_ms.json()},
            {"result_age", age_ms.json()}, {"record", record_ms.json()},
            {"tracking", tracking_ms.json()}, {"track_detection_age", detection_age_ms.json()}}}};
}

Json ChannelStats::outputEnd(size_t channel) const {
    return {{"type", "output_end"}, {"channel_id", channel},
            {"recorded_frames", recorded.load()}, {"output_frames", output_frames.load()}};
}

Json runMetadata(const AppConfig& config, const Options& options, size_t channels,
                 const std::array<int, 3>& masks, bool preview, double start, size_t pool_size,
                 size_t event_capacity, size_t history_capacity, double recording_lag_limit_ms,
                 size_t upload_capacity) {
    return {{"type", "multi_video"}, {"schema_version", 1}, {"channels", channels}, {"workers", 3},
        {"core_masks", masks}, {"model", config.model_path}, {"input_width", config.input_width}, {"input_height", config.input_height},
        {"output_interface", config.output_interface}, {"num_classes", config.num_classes}, {"labels", config.class_names},
        {"conf_threshold", config.conf_threshold}, {"class_conf_thresholds", config.class_conf_thresholds},
        {"preprocess", "rga"}, {"decode", options.decoder == "mpp" ? "mpp_h264_nv12" : "opencv_ffmpeg_cpu"},
        {"decoder_threads_per_channel", options.decoder == "mpp" ? Json(nullptr) : Json(options.decode_threads)},
        {"record_requested", options.record}, {"preview", preview}, {"epoch_monotonic_ms", start},
        {"recorder", "opencv_jpeg85_system_avformat_avi"},
        {"tracking", "bytetrack_native_kalman"}, {"detect_fps_limit", options.detect_fps},
        {"detect_rate_policy", options.detect_fps ? "media_time_bins_1us_eof_v1" : "unlimited"},
        {"frame_pool_per_channel", pool_size}, {"frame_pool_format", options.decoder == "mpp" ? "nv12" : "bgr"},
        {"pending_per_channel", 1}, {"inflight_per_channel", 1},
        {"event_capacity_per_channel", event_capacity}, {"snapshot_capacity_per_channel", history_capacity},
        {"prediction_horizon_ms", options.track_max_age_ms}, {"recording_lag_limit_ms", recording_lag_limit_ms},
        {"bgr_upload_reserved_bytes_per_worker", upload_capacity}, {"timing_policy", "source_index/source_fps; shared steady clock epoch"}};
}

Json channelMetadata(Json metadata, const ChannelInfo& channel) {
    metadata.update({{"channel_id", channel.id}, {"input", channel.path.string()}, {"source_fps", channel.fps},
                     {"width", channel.width}, {"height", channel.height}, {"rotation_pool", channel.rotation_slots}});
    return metadata;
}

Json detectionEvent(const AppConfig& config, const ChannelInfo& channel, const FrameTiming& frame,
                    const InferResult& result, double began, double prepared, double completed,
                    size_t worker, int mask, bool accepted) {
    Json detections = Json::array();
    for (const auto& d : result.detections) detections.push_back(detectionJson(d, config));
    return {{"type", "detection"}, {"channel_id", channel.id}, {"source_frame_index", frame.sequence},
        {"media_timestamp_ms", frame.media_ms}, {"scheduled_monotonic_ms", frame.due_ms},
        {"completed_monotonic_ms", completed}, {"worker", worker}, {"core_mask", mask},
        {"width", channel.width}, {"height", channel.height}, {"accepted", accepted},
        {"queue_wait_ms", began - frame.published_ms}, {"preprocess_ms", prepared},
        {"infer_ms", result.infer_ms}, {"postprocess_ms", result.postprocess_ms},
        {"source_to_result_ms", completed - frame.due_ms}, {"detections", std::move(detections)}};
}

Json trackRows(const AppConfig& config, size_t channel, const std::vector<TrackPrediction>& predictions) {
    Json values = Json::array();
    for (const auto& prediction : predictions) {
        const auto& t = prediction.track;
        auto row = detectionJson(t.detection, config); row["track_id"] = t.track_id;
        row["track_uid"] = std::to_string(channel) + ":" + std::to_string(t.track_id);
        row["last_detection_source_frame_index"] = prediction.last_detection_sequence;
        row["last_detection_timestamp_ms"] = prediction.last_detection_ms;
        row["detection_age_ms"] = prediction.detection_age_ms;
        row["prediction_ms"] = prediction.prediction_ms;
        row["center_stddev_px"] = prediction.center_stddev_px;
        row["state"] = prediction.lost ? "lost" : "tracked";
        row["predicted"] = prediction.detection_age_ms > 1e-6;
        values.push_back(std::move(row));
    }
    return values;
}

Json frameEvent(const ChannelInfo& channel, const FrameTiming& frame, const FrameOutput& output,
                const TrackerSnapshot* snapshot, Json tracks) {
    return {{"type", "frame"}, {"channel_id", channel.id}, {"output_index", output.tick},
        {"output_timestamp_ms", output.timestamp_ms}, {"source_frame_index", frame.sequence},
        {"media_timestamp_ms", frame.media_ms}, {"emitted_monotonic_ms", output.emitted_ms},
        {"width", channel.width}, {"height", channel.height}, {"duplicate", output.duplicate},
        {"tracks_source", snapshot ? "kalman" : "empty"},
        {"tracking_ms", output.tracking_ms}, {"detection_correction_applied", output.corrected},
        {"predicted_boxes", output.predicted}, {"lost_predictions", output.lost},
        {"detection_source_frame_index", snapshot ? snapshot->source_sequence : -1},
        {"detection_age_ms", snapshot ? Json(frame.media_ms - snapshot->timestamp_ms) : Json(nullptr)},
        {"tracks", std::move(tracks)}, {"record_active", output.record_active}};
}

Json resourceEvent(Json sample, double elapsed_ms, std::vector<Json> channels) {
    sample["elapsed_ms"] = elapsed_ms;
    sample["channels"] = std::move(channels);
    return sample;
}

RunSummary::RunSummary(const AppConfig& config, const Options& options, const std::string& stop_reason,
                       const std::string& fatal_error, double elapsed, double cpu_start)
    : value_{{"schema_version", 1}, {"status", "completed"}, {"stop_reason", stop_reason},
        {"tracking", "bytetrack_native_kalman"}, {"detect_fps_limit", options.detect_fps},
        {"detect_rate_policy", options.detect_fps ? "media_time_bins_1us_eof_v1" : "unlimited"},
        {"track_max_age_ms", options.track_max_age_ms},
        {"fatal_error", fatal_error}, {"elapsed_ms", elapsed}, {"model", config.model_path},
        {"cpu_percent", elapsed > 0 ? (cpuSeconds() - cpu_start) * 100000 / elapsed : 0}, {"channels", Json::array()}} {}

void RunSummary::addChannel(const Json& channel, uint64_t inferred, bool output_failed, bool record_failed) {
    if (!channel["source_error"].get<std::string>().empty() || output_failed || record_failed)
        value_["status"] = "failed";
    else if (channel.value("frame_count_mismatch", false) && value_["status"] != "failed")
        value_["status"] = "partial";
    inferred_ += inferred;
    value_["channels"].push_back(channel);
}

Json RunSummary::finish(bool fatal, bool eof, double elapsed) {
    if (fatal) value_["status"] = "failed";
    else if (value_["status"] == "partial") {
        if (eof) value_["stop_reason"] = "frame_count_mismatch";
    } else if (value_["status"] != "failed" && !eof) value_["status"] = "stopped";
    value_["inference_count"] = inferred_;
    value_["inference_fps"] = elapsed > 0 ? inferred_ * 1000 / elapsed : 0;
    for (auto& row : value_["channels"])
        row["dispatch_share"] = inferred_ ? row["inference_count"].get<double>() / inferred_ : 0;
    return std::move(value_);
}
} // namespace yolo::multi
