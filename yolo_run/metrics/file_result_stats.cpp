#include "metrics/file_result_stats.h"
#include "video/video_inference.h"
#include <nlohmann/json.hpp>
#include <utility>

namespace yolo {
using Json = nlohmann::json;
namespace {
Json detectionJson(const Detection& d, const AppConfig& c) {
    return {{"class_id", d.class_id}, {"class_name", c.class_names.at(d.class_id)},
            {"score", d.score}, {"bbox", {d.x1, d.y1, d.x2, d.y2}}};
}
Json timingJson(const TimingAggregate& a) {
    auto data = a.timing();
    data["total_ms"] = a.total_ms;
    return data;
}
}

Json fileFrameEvent(const AppConfig& config, const FrameResult& r) {
    Json detections = Json::array(), tracks = Json::array();
    for (const auto& d : r.detections) detections.push_back(detectionJson(d, config));
    for (const auto& t : r.tracks) {
        auto j = detectionJson(t.detection, config);
        j["track_id"] = t.track_id;
        tracks.push_back(std::move(j));
    }
    return {{"type", "frame"}, {"frame_index", r.frame_index}, {"timestamp_ms", r.timestamp_ms},
        {"width", r.width}, {"height", r.height}, {"is_detection_frame", r.is_detection_frame},
        {"tracks_source", r.tracks_source}, {"corrected_from_frame_index", r.corrected_from_frame_index},
        {"detections", std::move(detections)}, {"tracks", std::move(tracks)}};
}

Json fileSummary(const AppConfig& config, const RunStats& s, bool video) {
    const bool mismatch = video && s.frameCountMismatch();
    Json summary = {{"type", "summary"}, {"model_path", config.model_path}, {"preprocess", config.preprocess},
        {"status", mismatch ? "partial" : "completed"},
        {"stop_reason", !video ? "image" : mismatch ? "frame_count_mismatch" : "eof"},
        {"advertised_frames", video && s.advertised_frames ? Json(s.advertised_frames) : Json(nullptr)},
        {"output_interface", config.output_interface}, {"labels", config.class_names},
        {"conf_threshold", config.conf_threshold}, {"class_conf_thresholds", config.class_conf_thresholds},
        {"input_width", config.input_width}, {"input_height", config.input_height},
        {"num_classes", config.num_classes}, {"use_letterbox", config.use_letterbox},
        {"lk_preprocess", config.lk_preprocess}, {"lk_scale", config.lk_scale},
        {"lk_width", s.flow_width}, {"lk_height", s.flow_height},
        {"frame_count", s.frames}, {"inference_count", s.inference_count}, {"source_fps", s.source_fps},
        {"video_tracking", video && config.video_tracking},
        {"video_flow", video && config.video_tracking && config.video_flow},
        {"video_model_async", video && config.video_tracking && config.video_flow && config.video_model_async && s.max_stride > 1},
        {"stride_mode", config.video_stride_mode}, {"min_stride", s.min_stride}, {"max_stride", s.max_stride}, {"final_stride", s.final_stride},
        {"async_submissions", s.async_submissions}, {"async_corrections", s.async_corrections},
        {"discarded_results", s.discarded_results}, {"skipped_detections", s.skipped_detections}, {"forced_detections", s.forced_detections},
        {"max_pending", s.max_pending}, {"pending_at_end", s.pending_at_end}, {"history_peak", s.history_peak},
        {"elapsed_ms", s.elapsed_ms}, {"processing_fps", s.elapsed_ms > 0 ? s.frames * 1000.0 / s.elapsed_ms : 0},
        {"cpu_percent", s.cpu_percent}, {"peak_rss_mb", s.peak_rss_mb},
        {"timing", {{"decode", timingJson(s.decode)}, {"preprocess", timingJson(s.preprocess)},
                    {"infer", timingJson(s.infer)}, {"postprocess", timingJson(s.postprocess)},
                    {"flow", timingJson(s.flow)}, {"tracker", timingJson(s.tracker)}, {"queue_wait", timingJson(s.queue_wait)}}}};
    if (video && s.detector.count) summary["timing"]["detector"] = timingJson(s.detector);
    summary["flow_detail"] = {{"prepare", timingJson(s.flow_prepare)},
        {"frame_diff", timingJson(s.flow_object[0])}, {"features", timingJson(s.flow_object[1])},
        {"pyramid", timingJson(s.flow_object[2])}, {"forward", timingJson(s.flow_object[3])},
        {"backward", timingJson(s.flow_object[4])}, {"quality", timingJson(s.flow_object[5])},
        {"motion", timingJson(s.flow_motion)}, {"compensation", timingJson(s.flow_compensation)}};
    return summary;
}
} // namespace yolo
