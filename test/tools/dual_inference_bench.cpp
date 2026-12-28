#include "config/app_config.h"
#include "image/image_processing.h"
#include "metrics/latency_histogram.h"
#include "model/yolo_engine.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    using namespace yolo;
    namespace fs = std::filesystem;
    using Clock = std::chrono::steady_clock;
    using Json = nlohmann::json;
    const bool help = argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h");
    if (help || argc < 3) {
        std::cerr << "Usage: dual_inference_bench IMAGE MEASUREMENT_SECONDS [NEW_REPORT.json]\n"
                  << "       [--config SPLIT_CONFIG] [--model SPLIT_MODEL]\n"
                  << "Warm up three independent contexts (COCO640 INT8 by default) for 2 s, then measure completed "
                     "inferences (0 < seconds <= 600) on prepared RGB inputs.\n";
        return help ? 0 : 1;
    }
    try {
        size_t parsed = 0;
        const double seconds = std::stod(argv[2], &parsed);
        if (parsed != std::string_view(argv[2]).size() || !std::isfinite(seconds) || seconds <= 0 || seconds > 600)
            throw std::runtime_error("measurement duration must be greater than 0 and at most 600 seconds");
        // The report remains the optional third positional argument. Only
        // read-only asset paths are accepted after it or in its absence.
        const bool report_path = argc > 3 && std::string_view(argv[3]).rfind("--", 0) != 0;
        if (report_path && fs::exists(fs::symlink_status(argv[3])))
            throw std::runtime_error("report path must be new");
        const fs::path source = YOLO_SOURCE_DIR;
        fs::path config_path, model_path;
        for (int i = report_path ? 4 : 3; i < argc; ++i) {
            const std::string key = argv[i];
            if (key != "--config" && key != "--model")
                throw std::runtime_error("unknown option " + key);
            auto& path = key == "--config" ? config_path : model_path;
            if (!path.empty()) throw std::runtime_error("duplicate option " + key);
            if (++i == argc || argv[i][0] == '\0' || std::string_view(argv[i]).rfind("--", 0) == 0)
                throw std::runtime_error("missing value for " + key);
            path = argv[i];
        }
        if (config_path.empty()) {
            config_path = source / "config/camera_coco640.yaml";
            // The positional CLI defaults to INT8. An explicit config owns its
            // own model path unless the caller supplies a separate override.
            if (model_path.empty()) model_path = source / "../yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn";
        }
        if (!fs::is_regular_file(config_path))
            throw std::runtime_error("benchmark config unavailable: " + config_path.string());
        auto config = loadAppConfig(config_path.string());
        const bool coco = config.input_width == 640 && config.input_height == 640 &&
                          config.num_classes == 80 && config.class_names.front() == "person";
        const bool traffic = config.input_width == 800 && config.input_height == 608 && config.num_classes == 10;
        if (config.output_interface != "split" || !config.use_letterbox || !(coco || traffic))
            throw std::runtime_error("benchmark requires a letterboxed COCO640 split or traffic 800x608 split configuration");
        if (!model_path.empty()) config.model_path = fs::absolute(model_path).lexically_normal().string();
        validateConfig(config);
        if (!fs::is_regular_file(config.model_path))
            throw std::runtime_error("YOLO model unavailable: " + config.model_path);
        cv::setNumThreads(1);
        const auto image = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("cannot read benchmark image");
        struct Worker {
            std::unique_ptr<YoloEngine> engine;
            std::unique_ptr<ImagePreprocessor> preprocessor;
            TensorInput input;
            uint64_t count = 0;
            double run_ms = 0, bind_ms = 0, get_ms = 0, postprocess_ms = 0;
            MillisecondHistogram<1000, 10> run;
        };
        std::array<Worker, 3> workers;
        for (size_t core = 0; core < workers.size(); ++core) {
            auto& w = workers[core];
            w.engine = std::make_unique<YoloEngine>(config, 1 << core);
            w.preprocessor = std::make_unique<ImagePreprocessor>(config, w.engine->inputMemoryLayout());
            w.input = w.preprocessor->prepare(image);
        }
        std::vector<std::thread> threads;
        threads.reserve(workers.size());
        std::atomic<bool> ready{false}, cancel{false};
        std::mutex error_mutex;
        std::string error;
        Clock::time_point begin, end;
        try {
            for (auto& w : workers) {
                threads.emplace_back([&, worker = &w] {
                    try {
                        while (!ready) std::this_thread::yield();
                        while (!cancel && Clock::now() < end) {
                            const auto result = worker->engine->infer(worker->input, worker->count);
                            const auto finished = Clock::now();
                            if (finished < begin || finished >= end) continue;
                            ++worker->count;
                            worker->run.add(result.rknn_run_ms);
                            worker->run_ms += result.rknn_run_ms;
                            worker->bind_ms += result.input_bind_ms;
                            worker->get_ms += result.output_get_ms;
                            worker->postprocess_ms += result.postprocess_ms;
                        }
                    } catch (const std::exception& e) {
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (error.empty()) error = e.what();
                        cancel = true;
                    }
                });
            }
            begin = Clock::now() + std::chrono::seconds(2);
            end = begin + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(error_mutex);
            error = e.what();
            cancel = true;
        }
        ready = true;
        for (auto& thread : threads) thread.join();
        if (!error.empty()) throw std::runtime_error(error);
        Json cores = Json::array();
        uint64_t total = 0;
        for (size_t core = 0; core < workers.size(); ++core) {
            const auto& w = workers[core];
            if (!w.count) throw std::runtime_error("core completed no timed inference");
            total += w.count;
            cores.push_back({{"core", core}, {"frames", w.count}, {"fps", w.count / seconds},
                {"run_ms", w.run.summary()},
                {"mean_bind_ms", w.bind_ms / w.count}, {"mean_run_ms", w.run_ms / w.count},
                {"mean_get_ms", w.get_ms / w.count}, {"mean_postprocess_ms", w.postprocess_ms / w.count}});
        }
        const auto report = Json({{"type", "model_benchmark"}, {"model", config.model_path},
            {"runtime", workers[0].engine->runtimeInfo()}, {"image", argv[1]}, {"warmup_seconds", 2},
            {"seconds", seconds}, {"total_fps", total / seconds}, {"cores", cores}}).dump(2);
        if (report_path) {
            // wx 防止在测量过程中被创建的同名文件遭覆盖。
            auto* file = std::fopen(argv[3], "wx");
            if (!file) throw std::runtime_error("cannot create prepared-input report");
            const bool written = std::fprintf(file, "%s\n", report.c_str()) >= 0;
            if (std::fclose(file) != 0 || !written)
                throw std::runtime_error("cannot write prepared-input report");
        } else {
            std::cout << report << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
