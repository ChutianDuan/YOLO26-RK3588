#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <opencv2/videoio.hpp>
#include "config/app_config.h"
#include "image/image_processing.h"
#include "io/result_writer.h"
#include "model/yolo_engine.h"

using namespace yolo;
int main(int argc, char** argv) {
    try {
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) throw std::runtime_error("diagnostic routing failed");
        std::map<std::string, std::string> args;
        const std::set<std::string> options{"--config", "--input", "--output", "--mode", "--frame-map", "--ready-file"};
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (!options.count(key) || i + 1 >= argc || args.count(key)) throw std::runtime_error("invalid argument: " + key);
            args[key] = argv[++i];
        }
        auto config = loadAppConfig(args.at("--config"));
        const auto mode = args.at("--mode");
        if (mode != "detection" && mode != "pipeline") throw std::runtime_error("mode must be detection or pipeline");
        if (!std::filesystem::is_regular_file(args.at("--input"))) throw std::runtime_error("expected local video file");
        for (const auto* key : {"--output", "--ready-file"}) {
            if (args.count(key) && (args.at(key).empty() || std::filesystem::exists(std::filesystem::symlink_status(args.at(key)))))
                throw std::runtime_error(std::string(key) + " requires a new path");
        }
        std::set<int64_t> selected;
        if (mode == "detection") {
            // 这个分支只推理标注帧，摘要不能沿用视频跟踪的默认开关。
            config.video_tracking = false;
            config.video_flow = false;
            config.video_model_async = false;
            config.video_detect_fps = 0;
            std::ifstream map_file(args.at("--frame-map"));
            const auto map = nlohmann::json::parse(map_file);
            if (!map.is_array()) throw std::runtime_error("frame map must be an array");
            for (const auto& row : map) {
                if (!row.at("frame_index").is_number_integer()) throw std::runtime_error("expected integer frame index");
                const auto index = row.at("frame_index").get<int64_t>();
                if (index < 0 || !selected.insert(index).second) throw std::runtime_error("invalid frame map");
            }
            if (selected.empty()) throw std::runtime_error("empty frame map");
        }
        cv::setNumThreads(config.opencv_threads);
        YoloEngine engine(config);
        ImagePreprocessor preprocessor(config, engine.inputMemoryLayout());
        const InferFunction infer = [&](const cv::Mat& frame, int64_t index) {
            const auto start = Clock::now();
            auto input = preprocessor.prepare(frame);
            const double preprocessing_ms = elapsedMs(start);
            auto result = engine.infer(input, index);
            result.preprocess_ms = preprocessing_ms;
            return result;
        };
        double fps;
        {
            cv::VideoCapture warmup(args.at("--input"));
            cv::Mat first;
            if (!warmup.read(first) || first.empty()) throw std::runtime_error("warmup video decode failed");
            if (first.cols != 1280 || first.rows != 720) throw std::runtime_error("expected display-oriented video 1280x720; verify rotation metadata");
            fps = warmup.get(cv::CAP_PROP_FPS);
            if (!std::isfinite(fps) || fps <= 0) throw std::runtime_error("invalid input FPS");
            for (int i = 0; i < 5; ++i) infer(first, 0);
        }
        ResultWriter writer(config, args.at("--output"), {}, true, fps);
        if (args.count("--ready-file")) {
            auto* ready = std::fopen(args.at("--ready-file").c_str(), "wx");
            if (!ready) throw std::runtime_error("cannot create measurement marker");
            const bool written = std::fputs("warmup_complete\n", ready) >= 0;
            if (std::fclose(ready) != 0 || !written) throw std::runtime_error("cannot write measurement marker");
        }
        RunStats stats;
        if (mode == "pipeline") {
            stats = inferVideoFile(args.at("--input"), config, infer,
                [&](const cv::Mat& frame, const FrameResult& result) { writer.frame(frame, result); });
        } else {
            UsageTimer timer;
            cv::VideoCapture capture(args.at("--input"));
            cv::Mat frame;
            int64_t index = 0;
            while (true) {
                const auto start = Clock::now();
                const bool ok = capture.read(frame);
                const auto decode_ms = elapsedMs(start);
                if (!ok || frame.empty()) break;
                stats.decode.add(decode_ms);
                if (frame.cols != 1280 || frame.rows != 720) throw std::runtime_error("decoded orientation/dimensions changed");
                if (selected.count(index)) {
                    auto result = infer(frame, index);
                    stats.add(result);
                    FrameResult output;
                    output.frame_index = index;
                    output.timestamp_ms = index * 1000.0 / fps;
                    output.width = frame.cols; output.height = frame.rows;
                    output.is_detection_frame = true;
                    output.tracks_source = "detected";
                    output.detections = std::move(result.detections);
                    writer.frame(frame, output);
                    ++stats.frames;
                    if (stats.frames % 50 == 0) std::cerr << "Annotated inferences: " << stats.frames << '/' << selected.size() << '\n';
                }
                ++index;
            }
            if (stats.frames != selected.size()) throw std::runtime_error("missing annotated source frames");
            stats.source_fps = fps;
            timer.finish(stats);
        }
        writer.finish(stats);
        std::cerr << "Finished " << mode << ": decoded=" << stats.decode.count << " inferred=" << stats.inference_count << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Benchmark error: " << e.what() << '\n';
        return 1;
    }
}
