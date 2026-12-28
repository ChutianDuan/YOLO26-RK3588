#include "io/result_writer.h"
#include "metrics/file_result_stats.h"
#include <cmath>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace yolo {
ResultWriter::ResultWriter(const AppConfig& c, const std::filesystem::path& jsonl,
    const std::filesystem::path& annotated, bool video, double fps)
    : config_(c), annotated_(annotated), video_(video), fps_(fps) {
    if (!annotated.empty()) {
        auto ext = annotated.extension().string();
        if (video && ext != ".avi") throw std::runtime_error("annotated video must use .avi (MJPG)");
        if (!video && ext != ".jpg" && ext != ".jpeg" && ext != ".png")
            throw std::runtime_error("annotated image must use .jpg, .jpeg or .png");
        if (video && (!std::isfinite(fps) || fps <= 0)) throw std::runtime_error("invalid annotation FPS");
    }
    // Malformed annotation settings must not truncate an existing result.
    jsonl_.exceptions(std::ios::badbit | std::ios::failbit);
    jsonl_.open(jsonl);
}
void ResultWriter::frame(const cv::Mat& image, const FrameResult& r) {
    // 到这里框和轨迹都已处于原图坐标；序列化/画框不再做 letterbox 逆变换。
    const auto value = fileFrameEvent(config_, r);
    if (!annotated_.empty()) {
        // 可选标注只绘制到可复用副本，避免污染仍要参与 LK 或检测的原始 BGR 帧。
        image.copyTo(drawing_);
        auto draw = [&](const Detection& d, int id) {
            const cv::Scalar color(40 + (d.class_id * 67) % 180, 200, 60 + (d.class_id * 29) % 180);
            cv::rectangle(drawing_, cv::Point(cvRound(d.x1), cvRound(d.y1)), cv::Point(cvRound(d.x2), cvRound(d.y2)), color, 2);
            std::string label = config_.class_names.at(d.class_id) + " " + std::to_string(int(std::round(d.score * 100))) + "%";
            if (id >= 0) label += " #" + std::to_string(id);
            cv::putText(drawing_, label, cv::Point(std::max(0, cvRound(d.x1)), std::max(18, cvRound(d.y1) - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
        };
        if (video_) {
            if (config_.video_tracking) {
                for (const auto& t : r.tracks) draw(t.detection, t.track_id);
            } else {
                for (const auto& d : r.detections) draw(d, -1);
            }
            if (!video_writer_.isOpened()) {
                if (!video_writer_.open(annotated_.string(), cv::VideoWriter::fourcc('M','J','P','G'), fps_, drawing_.size()))
                    throw std::runtime_error("cannot create annotated video: " + annotated_.string());
            }
            video_writer_.write(drawing_);
        } else {
            for (const auto& d : r.detections) draw(d, -1);
            if (!cv::imwrite(annotated_.string(), drawing_)) throw std::runtime_error("cannot write annotated image");
        }
    }
    // 逐帧写出，不在内存中积累整段结果；frame_index 保留源视频时序。
    jsonl_ << value.dump() << '\n';
}
void ResultWriter::finish(const RunStats& s) {
    // 汇总中的 processing_fps 包含 LK 帧，不能当作 NPU 每秒推理次数。
    video_writer_.release();
    jsonl_ << fileSummary(config_, s, video_).dump() << '\n';
    jsonl_.flush();
}
}  // namespace yolo
