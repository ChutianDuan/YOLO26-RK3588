#include "camera/dual/dual_live.h"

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
                    "  [--osnet-model FP16_MODEL] [--warmup-seconds N] [--benchmark-seconds N]\n"
                    "  [--sync-tolerance-ms MS] Maximum absolute timestamp gap for a frame pair (default: "
                    << options.sync_tolerance_ms << " ms).\n"
                    "Uses YOLO26s COCO640 INT8 and OSNet x0.25 FP16. Default: shared, ReID on, preview off.\n";
                return 0;
            }
            if (++i == argc || std::string_view(argv[i]).rfind("--", 0) == 0)
                throw std::runtime_error("missing value for " + key);
            if (key == "--device") devices.emplace_back(argv[i]);
            else if (key == "--replay") replays.emplace_back(argv[i]);
            else if (key == "--output-dir" || key == "--schedule" || key == "--reid" || key == "--preview" ||
                     key == "--osnet-model" || key == "--warmup-seconds" || key == "--benchmark-seconds" ||
                     key == "--sync-tolerance-ms") {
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
        if (options.output_dir.empty() || fs::exists(options.output_dir))
            throw std::runtime_error("--output-dir must name a new directory");
        const auto schedule = get("--schedule", "shared");
        if (schedule != "shared" && schedule != "dedicated") throw std::runtime_error("expected shared or dedicated schedule");
        options.shared = schedule == "shared";
        options.reid = toggle(get("--reid", "on"));
        options.preview = toggle(get("--preview", "off"));
        options.osnet_model = get("--osnet-model", options.osnet_model.lexically_normal().string());
        if (options.reid && !fs::is_regular_file(options.osnet_model))
            throw std::runtime_error("OSNet FP16 model unavailable: " + options.osnet_model.string());
        options.warmup_seconds = seconds(get("--warmup-seconds", "0"));
        options.benchmark_seconds = seconds(get("--benchmark-seconds", "0"));
        if (const auto it = args.find("--sync-tolerance-ms"); it != args.end()) {
            size_t consumed = 0;
            options.sync_tolerance_ms = std::stod(it->second, &consumed);
            if (consumed != it->second.size() || !std::isfinite(options.sync_tolerance_ms) ||
                options.sync_tolerance_ms < 0)
                throw std::runtime_error("--sync-tolerance-ms must be finite and nonnegative");
        }
        auto config = yolo::loadAppConfig((source / "config/camera_coco640.yaml").string());
        config.model_path = (source / "../yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn").lexically_normal().string();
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
