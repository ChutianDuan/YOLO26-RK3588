#include "fixture_recorder.h"
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
namespace {
std::atomic<bool> stopped{false};
void stop(int) { stopped.store(true); }
constexpr auto usage = "Usage: live_fixture capture NEW_DIR N [DEVICE] (or set YOLO_TEST_CAMERA) | "
                       "live_fixture video INPUT NEW_DIR [N]";

uint64_t frameCount(std::string_view text, bool allow_zero) {
    uint64_t value = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || (!allow_zero && !value))
        throw std::runtime_error("invalid frame count");
    return value;
}
} // namespace

int main(int argc, char** argv) {
    try {
        using namespace yolo::live;
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        if (argc < 4 || argc > 5) throw std::runtime_error(usage);
        signal(SIGINT, stop); signal(SIGTERM, stop);
        if (std::string(argv[1]) == "capture") {
            const auto frames = frameCount(argv[3], false);
            const char* device = argc == 5 ? argv[4] : std::getenv("YOLO_TEST_CAMERA");
            if (!device || !*device) throw std::runtime_error(usage);
            auto source = cameraSource(device);
            recordFixture(*source, argv[2], frames, stopped);
            std::cerr << source->counters().dump(2) << '\n';
        } else if (std::string(argv[1]) == "video") {
            const uint64_t limit = argc == 5 ? frameCount(argv[4], true) : 0;
            if (!std::filesystem::is_regular_file(argv[2])) throw std::runtime_error("expected a local fixture video");
            const std::filesystem::path directory(argv[3]);
            cv::VideoCapture capture(argv[2]);
            if (!capture.isOpened()) throw std::runtime_error("cannot open fixture video");
            const double fps = capture.get(cv::CAP_PROP_FPS);
            if (!std::isfinite(fps) || fps <= 0) throw std::runtime_error("invalid video FPS");
            if (!std::filesystem::create_directory(directory)) throw std::runtime_error("fixture directory must be new");
            std::ofstream manifest(directory / "manifest.jsonl");
            if (!manifest) throw std::runtime_error("cannot open fixture manifest");
            manifest << nlohmann::json({{"type", "mjpeg_fixture"}, {"width", 800}, {"height", 600},
                {"negotiated_fps", fps}, {"max_packet_bytes", 960000}, {"input", argv[2]},
                {"resize", "stretch_800x600"}}).dump() << '\n';
            cv::Mat frame, resized;
            uint64_t i = 0;
            for (; !stopped.load() && (!limit || i < limit) && capture.read(frame); ++i) {
                cv::resize(frame, resized, {800, 600});
                const auto name = std::to_string(i) + ".jpg";
                if (!cv::imwrite((directory / name).string(), resized, {cv::IMWRITE_JPEG_QUALITY, 90}))
                    throw std::runtime_error("JPEG write failed");
                manifest << nlohmann::json({{"file", name}, {"sequence", i}, {"timestamp_ms", i * 1000.0 / fps}}).dump() << '\n';
                if (!manifest) throw std::runtime_error("manifest write failed");
            }
            manifest.close();
            if (!manifest) throw std::runtime_error("closing fixture manifest failed");
            if (!i && !stopped.load()) throw std::runtime_error("no video frames decoded");
        } else throw std::runtime_error("unknown fixture mode");
        return stopped.load() ? 130 : 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
