#include "io/result_writer.h"
#include "metrics/file_result_stats.h"
#include "tracking/byte_tracker.h"
#include "video/video_inference.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>

namespace {
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void visibleTracks() {
    using namespace yolo;
    ByteTracker tracker;
    auto first = tracker.update({{0, .9F, 0, 10, 60, 70}}, 0);
    require(first.size() == 1, "missing initial track");
    const int id = first.front().track_id;
    // 模拟贴左缘的 LK 观测。中心更新快于宽高比，滤波后的框越过左边界。
    const Detection observation{0, .8F, 0, 10, 30, 70};
    auto internal = tracker.updateTracked({{id, observation}}, 1);
    require(internal.size() == 1 && internal.front().detection.x1 < 0, "missing Kalman boundary case");
    internal.push_back({12, {0, .7F, 120.5F, -3, 132, 110}});
    internal.push_back({13, {0, .6F, 128, 10, 140, 90}});
    internal.push_back({14, {0, .5F, 10, -20, 40, 0}});
    internal.push_back({15, {0, .4F, 25, 10, 24, 20}});
    internal.push_back({16, {0, .4F, 0, 0, std::numeric_limits<float>::infinity(), 20}});
    internal.push_back({17, {0, .9F, 3, 4, 5, 6}});
    FrameResult frame;
    frame.width = 128;
    frame.height = 96;
    frame.detections.push_back(observation);
    frame.tracks = visibleVideoTracks(internal, {frame.width, frame.height});
    require(frame.tracks.size() == 3 && frame.tracks[0].track_id == id &&
            frame.tracks[0].detection.x1 == 0 &&
            frame.tracks[0].detection.x2 == internal[0].detection.x2 &&
            frame.tracks[0].detection.score == observation.score &&
            frame.tracks[1].track_id == 12 && frame.tracks[2].track_id == 17,
            "clipping dropped a visible track, changed identity, or published an invisible box");
    require(internal.size() == 7 && internal[0].detection.x1 < 0 && internal[1].detection.y2 == 110,
            "output clipping changed the next LK input");
    AppConfig config;
    config.class_names = {"car"};
    const auto row = fileFrameEvent(config, frame);
    using Json = nlohmann::json;
    require(row.at("tracks").at(1).at("bbox") == Json::array({120.5, 0, 128, 96}) &&
            row.at("tracks").at(2).at("bbox") == Json::array({3, 4, 5, 6}) &&
            row.at("detections").at(0).at("bbox") == Json::array({0, 10, 30, 70}),
            "serialized track bounds or detector coordinates changed");
}

struct Fixture {
    char path[64] = "/tmp/visiontrack-det-XXXXXX";
    Fixture() { require(mkdtemp(path) != nullptr, "temporary directory"); }
    ~Fixture() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

// 只保留 AVI 的前 N 个完整 JPEG，保留原始 4 帧头。不能通过改写帧数
// 或直接删 JSONL 行来代替真实解码器提前结束。
void truncateAvi(const std::filesystem::path& input, const std::filesystem::path& output, int frames) {
    std::ifstream file(input, std::ios::binary);
    std::string data(std::istreambuf_iterator<char>(file), {});
    auto offset = data.find("movi");
    require(offset != std::string::npos, "missing AVI movie data");
    offset += 4;
    for (int i = 0; i < frames; ++i) {
        require(offset + 8 <= data.size() && data.compare(offset, 4, "00dc") == 0, "missing MJPEG packet");
        size_t length = 0;
        for (unsigned byte = 0; byte < 4; ++byte)
            length |= size_t(static_cast<unsigned char>(data[offset + 4 + byte])) << (8 * byte);
        offset += 8 + length + (length & 1);
    }
    require(offset < data.size() && data.compare(offset, 4, "00dc") == 0, "bad AVI truncation point");
    std::ofstream truncated(output, std::ios::binary);
    truncated.write(data.data(), static_cast<std::streamsize>(offset));
    truncated.close();
    require(truncated.good(), "cannot create truncated video");
}
}

int main() {
    try {
        visibleTracks();
        Fixture fixture;
        const std::filesystem::path base(fixture.path);
        const auto input = base / "input.avi";
        cv::VideoWriter source(input.string(), cv::VideoWriter::fourcc('M','J','P','G'), 25, {128, 96});
        require(source.isOpened(), "MJPEG writer unavailable");
        for (int i = 0; i < 4; ++i)
            source.write(cv::Mat(96, 128, CV_8UC3, cv::Scalar::all(i * 15)));
        source.release();

        yolo::AppConfig config;
        require(config.video_tracking && config.video_flow, "default tracking changed");
        config.model_path = "unused.rknn";
        config.num_classes = 1;
        config.class_names = {"car"};
        config.video_tracking = false;
        bool rejected = false;
        try { yolo::validateConfig(config); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "accepted sparse detection without tracking");
        config.video_detect_fps = 0;
        yolo::validateConfig(config);
        const auto annotated = base / "annotated.avi";
        const auto existing = base / "prior.jsonl";
        std::ofstream(existing) << "prior-record\n";
        for (const auto& name : {annotated, base / "invalid.mov"}) {
            rejected = false;
            try { yolo::ResultWriter invalid(config, existing, name, true, 0); }
            catch (const std::runtime_error&) { rejected = true; }
            std::string content;
            std::ifstream(existing) >> content;
            require(rejected && content == "prior-record", "failed preflight truncated earlier JSONL");
        }
        yolo::ResultWriter writer(config, base / "events.jsonl", annotated, true, 25);
        int64_t received = 0;
        auto infer = [](const cv::Mat&, int64_t index) {
            yolo::InferResult result;
            result.frame_index = index;
            if (index != 2) result.detections.push_back({0, 0.9F, 15, 25, 70, 75});
            return result;
        };
        auto stats = yolo::inferVideoFile(input, config, infer,
            [&](const cv::Mat& bgr, const yolo::FrameResult& r) {
                require(r.frame_index == received && r.timestamp_ms == received * 40, "source timing");
                require(r.is_detection_frame && r.tracks_source == "disabled" && r.tracks.empty(), "unexpected tracker");
                require(r.detections.size() == (received == 2 ? 0U : 1U), "missing detection or fabricated result");
                writer.frame(bgr, r);
                ++received;
            });
        writer.finish(stats);
        require(received == 4 && stats.inference_count == 4 && stats.detector.count == 4 && !stats.async_submissions &&
                !stats.flow.count && !stats.flow_prepare.count && !stats.tracker.count, "unexpected work");
        cv::VideoCapture capture(annotated.string());
        cv::Mat frame;
        require(capture.read(frame) && cv::sum(frame)[1] > 1000, "raw detections missing in annotation");
        std::ifstream events(base / "events.jsonl");
        nlohmann::json row;
        for (int i = 0; i < 5; ++i) events >> row;
        require(row.at("type") == "summary" && row.at("status") == "completed" &&
                row.at("advertised_frames") == 4 && row.at("stop_reason") == "eof" &&
                row.at("video_tracking") == false &&
                row.at("video_model_async") == false && row.at("conf_threshold") == config.conf_threshold,
                "bad evaluation metadata");
        yolo::AppConfig dense = config;
        dense.video_tracking = true;
        dense.video_flow = false;
        dense.video_detect_fps = 4;
        rejected = false;
        try { yolo::validateConfig(dense); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "accepted sparse tracking without flow");
        dense.video_detect_fps = 0;
        yolo::validateConfig(dense);
        int64_t previous_id = -1, seen = 0;
        auto tracked = yolo::inferVideoFile(input, dense, infer, [&](const cv::Mat&, const yolo::FrameResult& r) {
            require(r.is_detection_frame && r.frame_index == seen++ && r.tracks_source == "detected",
                    "dense tracking lost source alignment");
            require(r.detections.size() == (r.frame_index == 2 ? 0U : 1U), "dense tracking changed detections");
            if (r.frame_index == 2) {
                require(r.tracks.empty(), "missing detections were treated as observations");
                return;
            }
            require(r.tracks.size() == 1, "missing dense track");
            if (previous_id < 0) previous_id = r.tracks[0].track_id;
            require(previous_id == r.tracks[0].track_id, "dense tracking lost original identity");
        });
        const auto dense_summary = yolo::fileSummary(dense, tracked, true);
        require(seen == 4 && tracked.tracker.count == 4 && tracked.detector.count == 4 && !tracked.flow.count && !tracked.flow_prepare.count &&
                !tracked.async_submissions && !tracked.history_peak && dense_summary.at("video_flow") == false &&
                dense_summary.at("video_tracking") == true && dense_summary.at("video_model_async") == false &&
                dense_summary.at("timing").at("tracker").at("p99_ms").is_number(), "unexpected dense-stage work");
        yolo::TimingAggregate time;
        time.add(0.11);
        time.add(1001.);
        time.add(std::numeric_limits<double>::quiet_NaN());
        const auto tail = time.timing();
        require(tail.at("overflow") == 1 && tail.at("p50_ms") == .2 && tail.at("p99_ms").is_null() &&
                tail.at("max_ms") == 1001. && tail.at("count") == 2, "file quantile overflow");
        for (int frames : {3, 2}) {
            const auto truncated = base / "truncated.avi";
            truncateAvi(input, truncated, frames);
            int count = 0;
            const auto partial = yolo::inferVideoFile(truncated, config, infer,
                [&](const cv::Mat&, const yolo::FrameResult& result) {
                    require(result.frame_index == count++, "missing prefix of truncated video");
                });
            const auto summary = yolo::fileSummary(config, partial, true);
            require(count == frames && summary.at("frame_count") == frames &&
                    summary.at("advertised_frames") == 4 && summary.at("status") == "partial" &&
                    summary.at("stop_reason") == "frame_count_mismatch", "truncated video reported as complete");
        }
        for (double reported : {0., -1., 4.2, 0x1p53, std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity()})
            require(!yolo::advertisedFrameCount(reported), "invalid container frame count accepted");
        stats.advertised_frames = 0;
        const auto unknown = yolo::fileSummary(config, stats, true);
        require(unknown.at("advertised_frames").is_null() && unknown.at("status") == "completed",
                "unknown frame count treated as truncation");
        stats.frames = 1;
        const auto image = yolo::fileSummary(config, stats, false);
        require(image.at("advertised_frames").is_null() && image.at("stop_reason") == "image",
                "image treated as video");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
