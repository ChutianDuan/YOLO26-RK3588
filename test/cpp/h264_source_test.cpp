// Use an independent software decoder on the same limited-range BT.601 H.264 clip.
// This test intentionally reads pixels on CPU. The production YOLO path does not.
#include "video/h264_source.h"
#include "image/dma_buffer.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>

namespace {
cv::Mat bgr(const yolo::Nv12FrameView& f) {
    yolo::nv12SourceRegion(f);
    if (f.full_range) throw std::runtime_error("use a limited-range BT.601 fixture");
    yolo::CpuAccess access(f.dma, DMA_BUF_SYNC_READ);
    auto* data = static_cast<unsigned char*>(f.dma->data);
    const size_t stride = f.width_stride;
    cv::Mat y(f.height, f.width, CV_8U, data, stride);
    cv::Mat uv(f.height / 2, f.width / 2, CV_8UC2, data + stride * f.height_stride, stride);
    cv::Mat result;
    cv::cvtColorTwoPlane(y, uv, result, cv::COLOR_YUV2BGR_NV12);
    access.finish();
    return result;
}
} // namespace

int main() {
    const char* path = std::getenv("YOLO_TEST_H264");
    if (!path || !*path) return 77;
    try {
        cv::setNumThreads(1);
        cv::VideoCapture reference(path, cv::CAP_FFMPEG, {cv::CAP_PROP_N_THREADS, 1});
        if (!reference.isOpened()) throw std::runtime_error("cannot open software reference");
        auto decoder = std::make_unique<yolo::multi::H264Source>(path);
        auto& source = *decoder;
        const double fps = source.fps();
        if (std::abs(reference.get(cv::CAP_PROP_FPS) - fps) > 0.0001)
            throw std::runtime_error("decoder clocks differ");
        std::atomic<bool> stop{true};
        if (source.next(stop)) throw std::runtime_error("cancelled source consumed a frame");
        volatile sig_atomic_t signal = 1;
        bool interrupted = false;
        try { source.firstFrame(&signal); }
        catch (const yolo::multi::StartupCancelled&) { interrupted = true; }
        if (!interrupted) throw std::runtime_error("cancelled startup consumed a frame");
        // Leave signal set: the normal reads below must not retain its address.
        stop = false;
        size_t frames = 0, worst = 0;
        double sum = 0, maximum = 0;
        std::optional<yolo::Nv12FrameView> first;
        cv::Mat initial, expected;
        while (reference.read(expected)) {
            const auto frame = source.next(stop);
            if (!frame || expected.size() != source.size() ||
                expected.size() != cv::Size(frame->width, frame->height))
                throw std::runtime_error("early end or display geometry mismatch");
            const auto actual = bgr(*frame);
            if (!frames) {
                first = frame;
                initial = actual;
            }
            // H.264 luma is normative, but swscale and OpenCV can round chroma differently.
            const double mae = cv::norm(actual, expected, cv::NORM_L1) / (actual.total() * 3);
            sum += mae;
            if (mae > maximum) { maximum = mae; worst = frames; }
            if (mae > 4.0)
                throw std::runtime_error("frame " + std::to_string(frames) +
                    " BGR mean absolute error " + std::to_string(mae));
            ++frames;
        }
        if (frames < 24 || (source.expectedFrames() > 0 && frames != source.expectedFrames()))
            throw std::runtime_error("need at least 24 frames and an intact video");
        if (source.next(stop) || source.next(stop))
            throw std::runtime_error("unexpected frame after end of software reference");
        const auto rotated = source.rotationSlots();
        // Retain the first allocation even across source destruction. In the
        // direct case this also tests deferred teardown of the decoder group.
        decoder.reset();
        if (cv::norm(bgr(*first), initial, cv::NORM_INF) != 0)
            throw std::runtime_error("decoder overwrote a leased frame");
        std::cout << nlohmann::json{{"h264_frames", frames}, {"width", initial.cols}, {"height", initial.rows},
            {"fps", fps}, {"rotation_pool", rotated}, {"mean_bgr_mae", sum / frames}, {"max_frame_bgr_mae", maximum},
            {"worst_frame_index", worst}, {"lease_preserved", true}}.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "H.264 decode comparison: " << error.what() << '\n';
        return 1;
    }
}
