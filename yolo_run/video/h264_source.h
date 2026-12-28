#pragma once

#include "image/image_processing.h"
#include <atomic>
#include <csignal>
#include <exception>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>

namespace yolo::multi {

// Only a requested stop is converted to a stopped run. SDK failures still propagate.
struct StartupCancelled final : std::exception {
    const char* what() const noexcept override { return "video startup cancelled"; }
    static void check(const volatile sig_atomic_t* signal) {
        if (signal && *signal) throw StartupCancelled{};
    }
};

// 单个本地 AVC1 视频，按解码器显示顺序返回方向已纠正的 NV12。
// 仅由一个线程调用 next，所有读取者须持有返回值的 owner 直到 RGA 完成。
class H264Source {
public:
    static constexpr std::size_t decode_capacity = 24;
    static constexpr std::size_t rotation_capacity = 6;

    explicit H264Source(const std::filesystem::path& path);
    H264Source(const std::filesystem::path& path, const volatile sig_atomic_t* signal);
    ~H264Source();
    H264Source(const H264Source&) = delete;
    H264Source& operator=(const H264Source&) = delete;

    double fps() const;
    double expectedFrames() const;  // 容器未提供时为 0
    cv::Size size() const;
    std::size_t rotationSlots() const;
    std::optional<Nv12FrameView> next(const std::atomic<bool>& stop);
    // The startup signal is borrowed for this call only, before worker threads exist.
    std::optional<Nv12FrameView> firstFrame(const volatile sig_atomic_t* signal);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace yolo::multi
