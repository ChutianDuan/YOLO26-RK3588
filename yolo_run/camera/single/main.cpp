#include "camera/single/v4l2_camera.h"
#include "image/dma_buffer.h"
#include "metrics/camera_stats.h"
#include "model/yolo_engine.h"
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <fcntl.h>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using Json = nlohmann::json;
using namespace yolo;
// camera_run 是 YUYV 单 Context 的逐帧检测入口；三 Worker/轨迹 ID 在 camera_live。
volatile sig_atomic_t stopping = 0;
void signalStop(int) { stopping = 1; }

class JsonLines {
public:
    explicit JsonLines(const std::string& path) {
        const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("cannot create new output " + path + ": " + std::strerror(errno));
        file = fdopen(fd, "w");
        if (!file) { close(fd); throw std::runtime_error("fdopen output failed"); }
    }
    ~JsonLines() { if (file) fclose(file); }
    void write(const Json& value) {
        const auto text = value.dump();
        if (fwrite(text.data(), 1, text.size(), file) != text.size() || fputc('\n', file) == EOF || fflush(file))
            throw std::runtime_error("cannot write camera JSONL");
    }
private:
    FILE* file = nullptr;
};

std::shared_ptr<DmaBuffer> allocation(const TensorInput& tensor) {
    return std::static_pointer_cast<DmaBuffer>(tensor.dma.allocation);
}
cv::Mat rgbView(const TensorInput& t) {
    const auto& d = t.dma;
    // 只构造带真实字节步长的外部视图；调用方另行持有 tensor owner 和 CPU READ 区间。
    return cv::Mat(d.height, d.width, CV_8UC3, d.data, size_t(d.width_stride) * 3);
}
void snapshot(const std::filesystem::path& path, const TensorInput& tensor, const InferResult& result,
              const AppConfig& config) {
    // 截图是显式 CPU 读取用途；RGB→BGR 产生独立 Mat 后才结束 DMA-BUF READ 区间。
    CpuAccess read(allocation(tensor), DMA_BUF_SYNC_READ);
    cv::Mat bgr;
    cv::cvtColor(rgbView(tensor), bgr, cv::COLOR_RGB2BGR);
    read.finish();
    for (const auto& d : result.detections) {
        // 检测框已是原图坐标；截图画布为模型输入，需要重新应用缩放/补边来画框。
        const auto& g = tensor.letterbox;
        const cv::Point p1(cvRound(d.x1 * g.scale_x + g.pad_w), cvRound(d.y1 * g.scale_y + g.pad_h));
        const cv::Point p2(cvRound(d.x2 * g.scale_x + g.pad_w), cvRound(d.y2 * g.scale_y + g.pad_h));
        cv::rectangle(bgr, p1, p2, cv::Scalar(30, 220, 60), 2);
        cv::putText(bgr, config.class_names.at(d.class_id) + " " + std::to_string(int(d.score * 100)) + "%",
                    {p1.x, std::max(18, p1.y - 4)}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {30, 220, 60}, 1);
    }
    if (!cv::imwrite(path.string(), bgr)) throw std::runtime_error("cannot save snapshot");
}

uint64_t unsignedValue(const std::string& text) {
    uint64_t value = 0;
    const auto rc = std::from_chars(text.data(), text.data() + text.size(), value);
    if (rc.ec != std::errc() || rc.ptr != text.data() + text.size() || text.empty())
        throw std::runtime_error("--max-frames must be a nonnegative integer");
    return value;
}
void requireNewFile(const std::filesystem::path& path) {
    if (path.empty() || std::filesystem::exists(std::filesystem::symlink_status(path)) ||
        (!path.parent_path().empty() && !std::filesystem::is_directory(path.parent_path())))
        throw std::runtime_error("output must be a new file in an existing directory: " + path.string());
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::set<std::string> keys{"--device", "--config", "--model", "--io", "--max-frames", "--output", "--snapshot"};
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (key == "--help" || key == "-h") {
                std::cout << "Usage: camera_run [--device /dev/v4l/by-id/...] [--io dmabuf]\n"
                             "                  [--model FILE.rknn] [--config FILE] [--max-frames N]\n"
                             "                  [--output NEW.jsonl] [--snapshot NEW.jpg|png]\n"
                             "Capture: 800x600 YUYV, request 15 FPS; RGB model size/labels come from --config.\n"
                             "Without --config, use legacy 800x608 INT8. --model overrides config.\n"
                             "N=0 runs until SIGINT/SIGTERM.\n"
                             "Outputs must not exist. No tracking, preview or recording.\n";
                return 0;
            }
            if (!keys.count(key) || i + 1 == argc || args.count(key)) throw std::runtime_error("invalid/missing/repeated argument: " + key);
            args[key] = argv[++i];
        }
        auto get = [&](const char* key, const std::string& fallback) { return args.count(key) ? args.at(key) : fallback; };
        const auto mode = get("--io", "dmabuf");
        if (mode != "dmabuf") throw std::runtime_error("--io must be dmabuf; CPU copy/fallback was removed");
        const auto limit = unsignedValue(get("--max-frames", "0"));
        const auto device = get("--device", "/dev/v4l/by-id/usb-Generic_USB_Camera_200901010001-video-index0");
        const auto config_path = get("--config", std::string(YOLO_SOURCE_DIR) + "/config.yaml");
        auto config = loadAppConfig(config_path);
        if (args.count("--model"))
            config.model_path = std::filesystem::absolute(args.at("--model")).lexically_normal().string();
        else if (!args.count("--config"))
            config.model_path = std::string(YOLO_SOURCE_DIR) + "/../yolo_model_rknn/yolo26s_800x608/yolo26s_800x608_int8.rknn";
        validateConfig(config);
        if (!config.use_letterbox)
            throw std::runtime_error("camera requires letterbox");
        const auto output = get("--output", "camera_" + std::to_string(std::time(nullptr)) + "_" + std::to_string(getpid()) + ".jsonl");
        const std::filesystem::path picture = get("--snapshot", "");
        requireNewFile(output);
        if (!picture.empty()) {
            requireNewFile(picture);
            const auto ext = picture.extension().string();
            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") throw std::runtime_error("snapshot must be .jpg, .jpeg or .png");
            if (std::filesystem::weakly_canonical(output) == std::filesystem::weakly_canonical(picture))
                throw std::runtime_error("JSONL and snapshot must differ");
        }
        if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) throw std::runtime_error("cannot route SDK stdout to stderr");
        struct sigaction action{};
        action.sa_handler = signalStop; sigemptyset(&action.sa_mask);
        if (sigaction(SIGINT, &action, nullptr) || sigaction(SIGTERM, &action, nullptr)) throw std::runtime_error("cannot install signal handlers");
        cv::setNumThreads(config.opencv_threads);
        // 先查询模型输入布局，再构造预处理器，避免按紧密 RGB 字节数误分配 FP16 容量。
        YoloEngine engine(config);
        ImagePreprocessor processor(config, engine.inputMemoryLayout());
        auto camera = std::make_unique<V4l2Camera>(device);
        const auto format = camera->format();
        const auto geometry = resizeGeometry(800, 600, config);
        JsonLines writer(output);
        writer.write(CameraStats::metadata(config, device, mode, format, geometry));
        std::cerr << "Camera dmabuf: 800x600 YUYV -> " << config.input_width << 'x' << config.input_height
                  << " RGB, negotiated " << format.fps << " FPS\n";
        CameraStats stats;
        const auto before = camera->counters();
        std::string error;
        bool capture_error = false;
        try {
            while (!stopping && (!limit || stats.frames() < limit)) {
                const auto start = Clock::now();
                auto frame = camera->next(&stopping);
                stats.captureWait(elapsedMs(start));
                if (!frame) break;
                const auto prepare_start = Clock::now();
                // RGA 同步读取 YUYV 源并写入独立 RGB；tensor 保留 RGB 当前帧的占用。
                auto tensor = processor.prepareYuyv(frame->image);
                const double preprocess_ms = elapsedMs(prepare_start);
                const auto sequence = frame->sequence;
                const double timestamp = frame->timestamp_ms;
                const bool driver_timestamp = frame->timestamp_from_driver;
                frame.reset(); // RGA IM_SYNC 已完成；立即归还源帧，NPU 不再使用它。
                // 同步推理期间 tensor 仍在；即使 engine 清空内部 active_input，
                // 调用方也继续保留它直到本轮截图/统计结束，随后才允许下一帧覆盖 RGB。
                auto result = engine.infer(tensor, sequence);
                result.preprocess_ms = preprocess_ms;
                stats.inferred(result);
                const double latency = std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count() - timestamp;
                writer.write(stats.frameEvent(config, result, sequence, timestamp, driver_timestamp, latency));
                if (stats.frames() == 1 && !picture.empty()) {
                    const auto snap_start = Clock::now();
                    snapshot(picture, tensor, result, config);
                    stats.snapshot(elapsedMs(snap_start), uint64_t(config.input_width) * config.input_height * 3);
                }
                if (stats.frames() == 1 || stats.frames() % 30 == 0 || (limit && stats.frames() == limit)) {
                    writer.write(stats.resourceEvent());
                }
                if (stats.frames() % 150 == 0) std::cerr << "Processed " << stats.frames() << " frames, " << stats.runningFps() << " FPS\n";
            }
        } catch (const live::CaptureIoError& e) {
            error = e.what();
            capture_error = true;
        } catch (const std::exception& e) { error = e.what(); }
        const auto after = camera->counters();
        // 帧数上限或信号退出后不再调用 next()，在这里检查最后一次 QBUF。
        // 清理阶段的次生错误不能将先前的模型或写入故障误报成可重试断流。
        std::string shutdown_error;
        try {
            camera->stop();
        } catch (const live::CaptureIoError& e) {
            // next() 已报告过的同一次延迟 QBUF 错误不重复记为停流故障。
            if (error != e.what()) shutdown_error = std::string("YUYV stop: ") + e.what();
        }
        stats.finishTiming();
        writer.write(stats.summary(format, before, after, stopping, error, capture_error, shutdown_error));
        const auto& failure = error.empty() ? shutdown_error : error;
        std::cerr << (failure.empty() ? "Completed " : "Stopped with error: " + failure + "; ") << stats.frames() << " frames; "
                  << stats.processingFps() << " FPS; upload=" << 0 << " bytes; " << output << '\n';
        return failure.empty() ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << '\n'; return 1; }
}
