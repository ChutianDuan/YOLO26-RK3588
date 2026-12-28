#include "camera/dual/dual_live.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <vector>

namespace {
namespace fs = std::filesystem;
volatile sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }

bool toggle(const std::string& value) {
    if (value == "on") return true;
    if (value == "off") return false;
    throw std::runtime_error("expected on or off, got " + value);
}

double seconds(const std::string& value) {
    size_t consumed = 0;
    const double n = std::stod(value, &consumed);
    if (consumed != value.size() || !std::isfinite(n) || n < 0 || n > 86400)
        throw std::runtime_error("expected a duration between 0 and 86400 seconds");
    return n;
}

void validateDevices(const std::array<fs::path, 2>& paths) {
    std::array<struct stat, 2> device{};
    std::array<fs::path, 2> parent;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (stat(paths[i].c_str(), &device[i]) < 0 || !S_ISCHR(device[i].st_mode))
            throw std::runtime_error("camera device is not an accessible character device: " + paths[i].string());
        const auto real = fs::canonical(paths[i]);
        std::error_code ec;
        parent[i] = fs::canonical(fs::path("/sys/class/video4linux") / real.filename() / "device", ec);
        if (ec) parent[i].clear();
    }
    if (device[0].st_rdev == device[1].st_rdev || (!parent[0].empty() && parent[0] == parent[1]))
        throw std::runtime_error("provide two different USB cameras");
}
}

int main(int argc, char** argv) {
    try {
        yolo::live::DualLiveOptions options;
        const fs::path source = YOLO_SOURCE_DIR;
        options.osnet_model = source / "../yolo_model_rknn/osnet_x0_25/osnet_x0_25_fp16.rknn";
        std::vector<fs::path> devices, replays;
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help" || key == "-h") {
                std::cout << "Usage: camera_multi_live (--device PATH --device PATH | --replay FILE --replay FILE)\n"
                    "  --output-dir NEW_DIR [--schedule shared|dedicated] [--reid on|off] [--preview on|off]\n"
                    "  [--config COCO640_CONFIG] [--model COCO640_SPLIT_MODEL] [--osnet-model MODEL]\n"
                    "  [--warmup-seconds N] [--benchmark-seconds N]\n"
                    "  [--osnet-interval-ms 20..500] Minimum time between OSNet dispatches across both cameras"
                    " (default: " << options.osnet_interval_ms << " ms). Does not change association batches.\n"
                    "  [--osnet-queue-depth 1..8] Maximum queued RGB crops per camera"
                    " (default: " << options.osnet_queue_depth << ").\n"
                    "  [--web-fps 0..30] Publish paired JPEGs to NEW_DIR/frames (0 disables, default).\n"
                    "  [--sync-tolerance-ms MS] Maximum absolute timestamp gap for a frame pair (default: "
                    << options.sync_tolerance_ms << " ms).\n"
                    "Defaults: YOLO26s COCO640 INT8, OSNet x0.25 FP16, shared, ReID on, preview off.\n";
                return 0;
            }
            if (++i == argc || std::string_view(argv[i]).rfind("--", 0) == 0)
                throw std::runtime_error("missing value for " + key);
            if (key == "--device") devices.emplace_back(argv[i]);
            else if (key == "--replay") replays.emplace_back(argv[i]);
            else if (key == "--output-dir" || key == "--schedule" || key == "--reid" || key == "--preview" ||
                     key == "--osnet-model" || key == "--osnet-interval-ms" || key == "--osnet-queue-depth" ||
                     key == "--warmup-seconds" || key == "--benchmark-seconds" ||
                     key == "--sync-tolerance-ms" || key == "--web-fps" || key == "--config" || key == "--model") {
                if (!args.emplace(key, argv[i]).second) throw std::runtime_error("duplicate option " + key);
            } else throw std::runtime_error("unknown option " + key);
        }
        if (devices.size() == 2 && replays.empty()) {
            options.inputs = {devices[0], devices[1]};
            validateDevices(options.inputs);
        } else if (replays.size() == 2 && devices.empty()) {
            options.replay = true;
            options.inputs = {replays[0], replays[1]};
            for (const auto& path : options.inputs)
                if (!fs::is_regular_file(path)) throw std::runtime_error("replay manifest unavailable: " + path.string());
        } else throw std::runtime_error("provide exactly two --device or exactly two --replay arguments");
        auto get = [&](const std::string& key, const std::string& fallback) {
            auto it = args.find(key);
            return it == args.end() ? fallback : it->second;
        };
        options.output_dir = get("--output-dir", "");
        if (options.output_dir.empty() || fs::exists(fs::symlink_status(options.output_dir)))
            throw std::runtime_error("--output-dir must name a new directory");
        const auto schedule = get("--schedule", "shared");
        if (schedule != "shared" && schedule != "dedicated") throw std::runtime_error("expected shared or dedicated schedule");
        options.shared = schedule == "shared";
        options.reid = toggle(get("--reid", "on"));
        options.preview = toggle(get("--preview", "off"));
        options.osnet_model = get("--osnet-model", options.osnet_model.lexically_normal().string());
        if (const auto it = args.find("--osnet-interval-ms"); it != args.end()) {
            const auto& text = it->second;
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, options.osnet_interval_ms);
            if (parsed.ec != std::errc() || parsed.ptr != end)
                throw std::invalid_argument("--osnet-interval-ms must be an integer between 20 and 500");
            yolo::live::checkedOsnetIntervalMs(options.osnet_interval_ms);
        }
        if (const auto it = args.find("--osnet-queue-depth"); it != args.end()) {
            const auto& text = it->second;
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, options.osnet_queue_depth);
            if (parsed.ec != std::errc() || parsed.ptr != end)
                throw std::invalid_argument("--osnet-queue-depth must be an integer between 1 and 8");
            yolo::live::checkedOsnetQueueDepth(options.osnet_queue_depth);
        }
        if (options.reid && !fs::is_regular_file(options.osnet_model))
            throw std::runtime_error("OSNet model unavailable: " + options.osnet_model.string());
        if (const auto it = args.find("--web-fps"); it != args.end()) {
            const auto& text = it->second;
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, options.web_fps);
            if (parsed.ec != std::errc() || parsed.ptr != end || options.web_fps > 30)
                throw std::runtime_error("--web-fps must be an integer between 0 and 30");
        }
        options.warmup_seconds = seconds(get("--warmup-seconds", "0"));
        options.benchmark_seconds = seconds(get("--benchmark-seconds", "0"));
        if (const auto it = args.find("--sync-tolerance-ms"); it != args.end()) {
            size_t consumed = 0;
            options.sync_tolerance_ms = std::stod(it->second, &consumed);
            if (consumed != it->second.size() || !std::isfinite(options.sync_tolerance_ms) ||
                options.sync_tolerance_ms < 0)
                throw std::runtime_error("--sync-tolerance-ms must be finite and nonnegative");
        }
        const auto config_path = get("--config", (source / "config/camera_coco640.yaml").string());
        if (!fs::is_regular_file(config_path))
            throw std::runtime_error("COCO config unavailable: " + config_path);
        auto config = yolo::loadAppConfig(config_path);
        // ReID consumes class zero as a person. Changing the config location
        // must not silently switch the detector or its coordinate convention.
        if (config.output_interface != "split" || config.input_width != 640 || config.input_height != 640 ||
            config.num_classes != 80 || config.class_names.front() != "person" || !config.use_letterbox)
            throw std::runtime_error("dual camera requires a letterboxed COCO640 split configuration");
        const auto default_model = source / "../yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn";
        config.model_path = fs::absolute(get("--model", default_model.string())).lexically_normal().string();
        yolo::validateConfig(config);
        if (!fs::is_regular_file(config.model_path))
            throw std::runtime_error("YOLO model unavailable: " + config.model_path);
        cv::setNumThreads(1);
        std::signal(SIGINT, stop);
        std::signal(SIGTERM, stop);
        const auto summary = runDualLive(config, options, &stopped);
        std::cerr << summary.dump(2) << '\n';
        return summary.at("status") == "error" ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
