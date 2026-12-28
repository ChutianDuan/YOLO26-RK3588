#include "metrics/live_stats.h"
#include "camera/common/capture_error.h"
#include "camera/common/frame_sampler.h"
#include "camera/single/live_pipeline.h"
#include "camera/single/stream_output.h"
#include "tracking/byte_tracker.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <utility>

namespace yolo::live {
using Json = nlohmann::json;
namespace {
Json detectionJson(const Detection& d) {
    return {{"class_id", d.class_id}, {"score", d.score}, {"bbox", {d.x1, d.y1, d.x2, d.y2}}};
}

Json stabilizationJson(const StabilizationInfo& s) {
    return {{"enabled", s.enabled}, {"roi", {s.roi.x, s.roi.y, s.roi.width, s.roi.height}},
            {"motion_valid", s.valid}, {"reference_reset", s.reference_reset}, {"clamped", s.clamped},
            {"delta_px", {s.delta.x, s.delta.y}}, {"compensation_px", {s.compensation.x, s.compensation.y}},
            {"sampled_points", s.sampled_points}, {"valid_points", s.valid_points}, {"inliers", s.inliers},
            {"background_cells", s.background_cells}, {"inlier_ratio", s.inlier_ratio},
            {"mask_source_timestamp_ms", s.mask_source_timestamp_ms < 0 ? Json(nullptr) : Json(s.mask_source_timestamp_ms)},
            {"mask_target_timestamp_ms", s.mask_target_timestamp_ms < 0 ? Json(nullptr) : Json(s.mask_target_timestamp_ms)},
            {"gray_ms", s.gray_ms}, {"motion_ms", s.motion_ms}, {"total_ms", s.total_ms}};
}
} // namespace

void LiveStats::Distribution::add(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    latency_.add(ms);
}

Json LiveStats::Distribution::json() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latency_.json();
}

Json LiveStats::Resources::sample() {
    size_t fd = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        (void)entry;
        ++fd;
    }
    uint64_t size = 0, resident = 0;
    std::ifstream("/proc/self/statm") >> size >> resident;
    const double rss = resident * double(sysconf(_SC_PAGESIZE)) / 1048576;
    double temp = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/sys/class/thermal")) {
        if (entry.path().filename().string().rfind("thermal_zone", 0)) continue;
        double value = 0;
        std::ifstream(entry.path() / "temp") >> value;
        temp = std::max(temp, value / 1000);
    }
    std::string load;
    std::getline(std::ifstream("/sys/kernel/debug/rknpu/load"), load);
    if (!samples++) {
        first_fd = fd;
        first_rss = rss;
    }
    last_fd = fd;
    max_fd = std::max(max_fd, fd);
    last_rss = rss;
    max_rss = std::max(max_rss, rss);
    max_temp = std::max(max_temp, temp);
    return {{"fd_count", fd}, {"rss_mb", rss}, {"temperature_c", temp}, {"npu_load", load}};
}

Json LiveStats::Resources::json() const {
    return {{"samples", samples}, {"first_fd", first_fd}, {"last_fd", last_fd}, {"max_fd", max_fd},
            {"first_rss_mb", first_rss}, {"last_rss_mb", last_rss}, {"max_rss_mb", max_rss},
            {"max_temperature_c", max_temp}};
}

LiveStats::LiveStats() {
    getrusage(RUSAGE_SELF, &usage_start_);
    start_ms_ = nowMs();
}

Json LiveStats::metadata(Json source, const AppConfig& config, const LiveOptions& options, int workers,
                         size_t snapshot_history, size_t json_queue_capacity) {
    const auto geometry = resizeGeometry(800, 600, config);
    source.update({{"type", "camera_live"},
                   {"schema_version", 2},
                   {"decoder", "mpp"},
                   {"npu_mode", options.npu_mode},
                   {"core_masks", options.masks},
                   {"workers", workers},
                   {"preview", options.preview},
                   {"web_fps", options.web_fps},
                   {"stream",
                    {{"enabled", options.stream},
                     {"port", options.stream_port},
                     {"bitrate", options.stream_bitrate},
                     {"codec", "h264"},
                     {"transport", "loopback_udp_mpegts"}}},
                   {"stabilization",
                    {{"enabled", options.stabilize},
                     {"alpha", options.stabilize_alpha},
                     {"analysis_width", 320},
                     {"analysis_height", 240},
                     {"crop_width", 720},
                     {"crop_height", 540},
                     {"loss_policy", "smooth_recenter"},
                     {"transform", "view=(raw-roi_origin)*view_size/roi_size"}}},
                   {"max_predict_ms", options.max_predict_ms},
                   {"warmup_seconds", options.warmup_seconds},
                   {"benchmark_seconds", options.benchmark_seconds},
                   {"detect_fps", options.detect_fps},
                   {"detect_rate_policy", options.detect_fps ? FrameSampler::source_policy : "unlimited"},
                   {"model", config.model_path},
                   {"model_width", config.input_width},
                   {"model_height", config.input_height},
                   {"output_interface", config.output_interface},
                   {"conf_threshold", config.conf_threshold},
                   {"class_conf_thresholds", config.class_conf_thresholds},
                   {"num_classes", config.num_classes},
                   {"labels", config.class_names},
                   {"labels_path", config.labels_path},
                   {"bbox_coordinates", options.stabilize ? "stabilized_800x600" : "source_800x600"},
                   {"padding",
                    {{"top", geometry.top},
                     {"bottom", config.input_height - geometry.height - geometry.top},
                     {"left", geometry.left},
                     {"right", config.input_width - geometry.width - geometry.left},
                     {"rgb", {114, 114, 114}}}},
                   {"scale_x", geometry.transform.scale_x},
                   {"scale_y", geometry.transform.scale_y},
                   {"packet_pool", source.value("packet_pool_buffers", 4)},
                   {"decoded_pool", options.surface_count},
                   {"snapshot_history", snapshot_history},
                   {"json_queue_capacity", json_queue_capacity}});
    return source;
}

double LiveStats::captured(double arrival_ms, const LiveOptions& options) {
    capture_last_ = arrival_ms;
    if (!capture_origin_) {
        capture_origin_ = arrival_ms;
        if (options.benchmark_seconds)
            capture_end_ms_.store(arrival_ms + 1000 * (options.warmup_seconds + options.benchmark_seconds));
    }
    const double age = (arrival_ms - capture_origin_) / 1000;
    if (age >= options.warmup_seconds &&
        (!options.benchmark_seconds || age < options.warmup_seconds + options.benchmark_seconds))
        ++window_inputs_;
    return age;
}

bool LiveStats::captureDeadlineReached(double now_ms, bool live_camera) const {
    const double end_ms = capture_end_ms_.load();
    // 正常采集保留首张到达窗口外的边界帧。实摄给三次 1 秒 poll 超时
    // 留出报告断流的机会，避免在窗口末端把真实设备故障降级为回放不足。
    return end_ms > 0 && now_ms >= end_ms + (live_camera ? camera_grace_ms : 1000);
}

void LiveStats::decoded(double decode_ms) {
    ++decoded_;
    decode_ms_.add(decode_ms);
}

void LiveStats::stabilized(const StabilizationInfo& info) {
    ++stabilization_frames_;
    stabilization_valid_ += info.valid;
    stabilization_clamped_ += info.clamped;
    stabilization_reset_ += info.reference_reset;
    stabilize_ms_.add(info.total_ms);
    gray_ms_.add(info.gray_ms);
    motion_ms_.add(info.motion_ms);
}

void LiveStats::inferred(const InferResult& result, double capture_to_result_ms) {
    ++inference_count_;
    preprocess_ms_.add(result.preprocess_ms);
    infer_ms_.add(result.infer_ms);
    postprocess_ms_.add(result.postprocess_ms);
    result_age_ms_.add(capture_to_result_ms);
}

Json LiveStats::lateDetectionEvent(const Stamp& stamp, double completed_ms) {
    return {{"type", "late_detection"}, {"frame_id", stamp.frame_id}, {"sequence", stamp.sequence},
            {"arrival_ms", stamp.arrival_ms}, {"completed_ms", completed_ms}};
}

Json LiveStats::detectionEvent(const Stamp& stamp, const InferResult& result, double completed_ms,
                               int worker, const StabilizationInfo& stabilization) {
    Json values = Json::array();
    for (const auto& detection : result.detections)
        values.push_back(detectionJson(detection));
    return {{"type", "detection"},
            {"frame_id", stamp.frame_id},
            {"arrival_ms", stamp.arrival_ms},
            {"sequence", stamp.sequence},
            {"timestamp_ms", stamp.timestamp_ms},
            {"completed_ms", completed_ms},
            {"worker", worker},
            {"detections", values},
            {"preprocess_ms", result.preprocess_ms},
            {"infer_ms", result.infer_ms},
            {"postprocess_ms", result.postprocess_ms},
            {"stabilization", stabilizationJson(stabilization)}};
}

Json LiveStats::trackRow(const TrackedDetection& track, const TrackerSnapshot& snapshot, double timestamp_ms) {
    auto row = detectionJson(track.detection);
    row["track_id"] = track.track_id;
    for (const auto& state : snapshot.states)
        if (state.track.track_id == track.track_id)
            row["last_match_age_ms"] = timestamp_ms - state.last_match_ms;
    return row;
}

Json LiveStats::frameEvent(const Stamp& stamp, const StabilizationInfo& stabilization,
                           const TrackerSnapshot* snapshot, const Json& tracks, double output_time,
                           bool stream_submitted, bool unpaced) {
    const double latency = output_time - stamp.latencyOrigin(unpaced);
    output_latency_ms_.add(latency);
    double correction_age = 0;
    double prediction = 0;
    if (snapshot) {
        correction_age = output_time - (unpaced ? snapshot->trace_arrival_ms : snapshot->timestamp_ms);
        correction_age_ms_.add(correction_age);
        prediction = stamp.timestamp_ms - snapshot->timestamp_ms;
        prediction_ms_.add(prediction);
    } else {
        ++empty_snapshot_frames_;
    }
    if (!output_count_) first_output_ts_ = stamp.timestamp_ms;
    last_output_ts_ = stamp.timestamp_ms;
    return {{"type", "frame"},
            {"frame_id", stamp.frame_id},
            {"arrival_ms", stamp.arrival_ms},
            {"frame_index", output_count_},
            {"sequence", stamp.sequence},
            {"timestamp_ms", stamp.timestamp_ms},
            {"raw_timestamp_ms", stamp.raw_timestamp_ms},
            {"timestamp_clock", stamp.clock},
            {"timestamp_flags", stamp.flags},
            {"width", 800},
            {"height", 600},
            {"output_monotonic_ms", output_time},
            {"output_latency_ms", latency},
            {"stream_submitted", stream_submitted},
            {"stabilization", stabilizationJson(stabilization)},
            {"corrected_from_sequence", snapshot ? snapshot->source_sequence : -1},
            {"correction_timestamp_ms", snapshot ? Json(snapshot->timestamp_ms) : Json(nullptr)},
            {"prediction_ms", snapshot ? Json(prediction) : Json(nullptr)},
            {"correction_age_ms", snapshot ? Json(correction_age) : Json(nullptr)},
            {"tracks", tracks}};
}

Json LiveStats::resourceEvent(const StreamOutput* stream) {
    auto row = resources_.sample();
    row["type"] = "resource";
    row["frame_count"] = output_count_;
    if (stream) row["stream"] = stream->stats();
    return row;
}

void LiveStats::finishTiming() {
    elapsed_ms_ = nowMs() - start_ms_;
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    auto cpuMs = [](const rusage& r) {
        return r.ru_utime.tv_sec * 1000.0 + r.ru_utime.tv_usec / 1000.0 +
               r.ru_stime.tv_sec * 1000.0 + r.ru_stime.tv_usec / 1000.0;
    };
    cpu_percent_ = elapsed_ms_ > 0 ? (cpuMs(usage) - cpuMs(usage_start_)) * 100 / elapsed_ms_ : 0;
}

Json LiveStats::summary(const LiveOptions& options, const QueueStats& queues, Json source,
                         const StreamOutput* stream) const {
    Json result = {{"type", "summary"},
            {"status", capture_timed_out_ ? "partial" : "completed"},
            {"error", ""},
            {"npu_mode", options.npu_mode},
            {"core_masks", options.masks},
            {"frame_count", output_count_},
            {"capture_origin_ms", capture_origin_},
            {"capture_last_ms", capture_last_},
            {"window_inputs", window_inputs_},
            {"decoded_count", decoded_.load()},
            {"inference_count", inference_count_.load()},
            {"accepted_results", accepted_.load()},
            {"late_results_dropped", late_results_.load()},
            {"decoded_pool_dropped", decode_pool_dropped_.load()},
            {"packet_pending_dropped", queues.packet_dropped},
            {"inference_pending_dropped", queues.inference_dropped},
            {"output_pending_dropped", queues.output_dropped},
            {"detect_rate_skipped", detect_rate_skipped_.load()},
            {"packet_shutdown_discarded", queues.packet_cancelled},
            {"inference_shutdown_discarded", queues.inference_cancelled},
            {"output_shutdown_discarded", queues.output_cancelled},
            {"empty_snapshot_frames", empty_snapshot_frames_},
            {"result_queue_peak", queues.result_peak},
            {"json_queue_peak", queues.json_peak},
            {"elapsed_ms", elapsed_ms_},
            {"output_fps", elapsed_ms_ > 0 ? output_count_ * 1000 / elapsed_ms_ : 0},
            {"output_timeline_fps", last_output_ts_ > first_output_ts_
                                        ? (output_count_ - 1) * 1000 / (last_output_ts_ - first_output_ts_)
                                        : 0},
            {"inference_fps", elapsed_ms_ > 0 ? inference_count_.load() * 1000 / elapsed_ms_ : 0},
            {"cpu_percent", cpu_percent_},
            {"resources", resources_.json()},
            {"source", std::move(source)},
            {"stabilization",
             {{"enabled", options.stabilize},
              {"frames", stabilization_frames_},
              {"valid_frames", stabilization_valid_},
              {"lost_frames", stabilization_frames_ - stabilization_valid_ - stabilization_reset_},
              {"reference_resets", stabilization_reset_},
              {"clamped_frames", stabilization_clamped_},
              {"total", stabilize_ms_.json()},
              {"gray", gray_ms_.json()},
              {"motion", motion_ms_.json()}}},
            {"stream", stream ? stream->stats() : Json{{"status", "disabled"}}},
            {"timing",
             {{"decode", decode_ms_.json()},
              {"preprocess", preprocess_ms_.json()},
              {"infer", infer_ms_.json()},
              {"postprocess", postprocess_ms_.json()},
              {"capture_to_result", result_age_ms_.json()},
              {"output_latency", output_latency_ms_.json()},
              {"correction_age", correction_age_ms_.json()},
              {"prediction", prediction_ms_.json()}}}};
    if (capture_timed_out_) result["stop_reason"] = "capture_deadline";
    return result;
}

void LiveStats::applyStop(Json& summary, const std::string& error, bool signal, bool preview_closed) {
    // 关闭预览不等于录像 EOF。即使用户同时关闭窗口，仍需保留真实流水线故障。
    if (!error.empty()) {
        summary["status"] = "error";
        summary["stop_reason"] = "error";
        summary["error"] = error;
    } else if (signal || preview_closed) {
        summary["status"] = "interrupted";
        summary["stop_reason"] = signal ? "signal" : "preview_closed";
    }
}
} // namespace yolo::live
