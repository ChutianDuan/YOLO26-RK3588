#include "metrics/camera_stats.h"
#include "camera/single/v4l2_camera.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <unistd.h>

namespace yolo {
using Json = nlohmann::json;
namespace {
Json detections(const std::vector<Detection>& values, const AppConfig& c) {
    auto array = Json::array();
    for (const auto& d : values)
        array.push_back({{"class_id", d.class_id}, {"class_name", c.class_names.at(d.class_id)},
                         {"score", d.score}, {"bbox", {d.x1, d.y1, d.x2, d.y2}}});
    return array;
}
} // namespace

Json CameraStats::Resources::sample() {
    size_t fds = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) { (void)entry; ++fds; }
    uint64_t virtual_pages = 0, resident_pages = 0;
    std::ifstream("/proc/self/statm") >> virtual_pages >> resident_pages;
    const double rss = resident_pages * double(sysconf(_SC_PAGESIZE)) / 1048576.0;
    double temp = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/sys/class/thermal")) {
        if (entry.path().filename().string().rfind("thermal_zone", 0) != 0) continue;
        double value = 0; std::ifstream(entry.path() / "temp") >> value;
        temp = std::max(temp, value / 1000.0);
    }
    std::string load;
    std::getline(std::ifstream("/sys/kernel/debug/rknpu/load"), load);
    if (!samples++) { first_fd = min_fd = fds; first_rss = rss; }
    last_fd = fds; min_fd = std::min(min_fd, fds); max_fd = std::max(max_fd, fds);
    last_rss = rss; max_rss = std::max(max_rss, rss); max_temp = std::max(max_temp, temp);
    return {{"fd_count", fds}, {"rss_mb", rss}, {"temperature_c", temp}, {"npu_load", load}};
}

Json CameraStats::Resources::summary() const {
    return {{"samples", samples}, {"first_fd", first_fd}, {"last_fd", last_fd}, {"min_fd", min_fd}, {"max_fd", max_fd},
            {"first_rss_mb", first_rss}, {"last_rss_mb", last_rss}, {"max_rss_mb", max_rss}, {"max_temperature_c", max_temp}};
}

Json CameraStats::metadata(const AppConfig& config, const std::string& device,
                           const std::string& mode, const CameraFormat& format,
                           const ResizeGeometry& geometry) {
    return {{"type", "camera"}, {"device", device}, {"requested_io", mode}, {"io_mode", "dmabuf"},
                  {"model_path", config.model_path}, {"source_width", 800}, {"source_height", 600},
                  {"model_width", config.input_width}, {"model_height", config.input_height}, {"num_classes", config.num_classes},
                  {"output_interface", config.output_interface}, {"labels", config.class_names},
                  {"conf_threshold", config.conf_threshold}, {"class_conf_thresholds", config.class_conf_thresholds},
                  {"labels_path", config.labels_path}, {"pixel_format", "YUYV"}, {"color_space", "BT.601 limited"},
                  {"bytes_per_line", format.bytes_per_line}, {"size_image", format.size_image}, {"buffers", format.buffers},
                  {"requested_fps", 15}, {"negotiated_fps", format.fps}, {"bbox_coordinates", "source_800x600"},
                  {"padding", {{"top", geometry.top}, {"bottom", config.input_height - geometry.height - geometry.top},
                      {"left", geometry.left}, {"right", config.input_width - geometry.width - geometry.left}, {"rgb", {114, 114, 114}}}},
                  {"scale_x", geometry.transform.scale_x}, {"scale_y", geometry.transform.scale_y}};
}

Json CameraStats::frameEvent(const AppConfig& config, const InferResult& result,
                             int64_t sequence, double timestamp, bool driver_timestamp, double latency) {
    end_to_end_.add(latency);
    return {{"type", "frame"}, {"frame_index", run_.frames - 1}, {"sequence", sequence},
                  {"timestamp_ms", timestamp}, {"timestamp_clock", driver_timestamp ? "v4l2_monotonic" : "host_monotonic"},
                  {"width", 800}, {"height", 600}, {"model_width", config.input_width}, {"model_height", config.input_height},
                  {"detections", detections(result.detections, config)}, {"preprocess_ms", result.preprocess_ms},
                  {"infer_ms", result.infer_ms}, {"postprocess_ms", result.postprocess_ms}, {"latency_ms", latency}};
}

Json CameraStats::resourceEvent() {
    auto row = resources_.sample();
    row["type"] = "resource";
    row["frame_count"] = run_.frames;
    return row;
}

Json CameraStats::summary(const CameraFormat& format, const CameraCounters& before,
                          const CameraCounters& after, bool stopping, const std::string& error,
                          bool capture_error, const std::string& shutdown_error) const {
    const double seconds = run_.elapsed_ms / 1000;
    const uint64_t captured = after.dequeued - before.dequeued;
    const double ts_elapsed = after.last_timestamp_ms - before.last_timestamp_ms;
    const double observed_fps = before.last_sequence >= 0 && ts_elapsed > 0 ?
        (after.last_sequence - before.last_sequence) * 1000.0 / ts_elapsed :
        (after.first_sequence >= 0 && after.last_timestamp_ms > after.first_timestamp_ms ?
         (after.last_sequence - after.first_sequence) * 1000.0 / (after.last_timestamp_ms - after.first_timestamp_ms) : 0);
    const auto& failure = error.empty() ? shutdown_error : error;
    Json kind = nullptr;
    if (!error.empty()) kind = capture_error ? "capture_io" : "pipeline";
    else if (!shutdown_error.empty()) kind = "capture_shutdown";
    Json result{{"type", "summary"}, {"status", failure.empty() ? (stopping ? "interrupted" : "completed") : "error"},
                  {"error", failure}, {"error_kind", kind},
                  {"retryable_capture_error", !error.empty() && capture_error},
                  {"io_mode", "dmabuf"}, {"frame_count", run_.frames}, {"inference_count", run_.inference_count},
                  {"dequeued_count", captured}, {"stale_dropped", after.stale_dropped - before.stale_dropped},
                  {"sequence_dropped", after.sequence_dropped - before.sequence_dropped},
                  {"timestamp_dropped", after.timestamp_dropped - before.timestamp_dropped},
                  {"corrupt_dropped", after.corrupt_dropped - before.corrupt_dropped}, {"driver_sequence_gaps", after.sequence_gaps - before.sequence_gaps},
                  {"negotiated_fps", format.fps}, {"observed_source_fps", observed_fps}, {"dequeued_fps", seconds > 0 ? captured / seconds : 0},
                  {"processing_fps", seconds > 0 ? run_.frames / seconds : 0}, {"inference_fps", seconds > 0 ? run_.inference_count / seconds : 0},
                  {"elapsed_ms", run_.elapsed_ms}, {"cpu_percent", run_.cpu_percent}, {"peak_rss_mb", run_.peak_rss_mb},
                  {"application_upload_bytes", 0},
                  {"snapshot_conversion_count", snapshot_timing_.count}, {"snapshot_conversion_output_bytes", snapshot_bytes_},
                  {"resources", resources_.summary()},
                  {"timing", {{"capture_wait", capture_wait_.timing()}, {"preprocess", run_.preprocess.timing()}, {"infer", run_.infer.timing()},
                              {"postprocess", run_.postprocess.timing()}, {"capture_to_result", end_to_end_.timing()}, {"snapshot", snapshot_timing_.timing()}}}};
    if (!shutdown_error.empty()) result["shutdown_error"] = shutdown_error;
    return result;
}
} // namespace yolo
