#pragma once

#include "camera/common/frame_sampler.h"
#include "camera/common/live_media.h"
#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <vector>

namespace yolo::live {

// 以相机 0 的源时间划分固定时间槽。错过的时隙不补发，避免抖动造成长期降频。
class WebFrameRate {
public:
    explicit WebFrameRate(unsigned fps);
    bool select(double timestamp_ms);
    uint64_t skipped() const { return skipped_; }

private:
    bool enabled_;
    FrameSampler sampler_;
    uint64_t skipped_ = 0;
};

// 唯一写入者在私有输出目录内发布完整帧对。浏览器从 latest.json 取得已提交的 ID。
class WebFrameRing {
public:
    static constexpr size_t max_pairs = 120;
    static constexpr size_t max_bytes = 128 * 1024 * 1024;
    static constexpr size_t extra_packet_slots = 2; // 待写一对、CPU 复制中一对
    using Images = std::array<std::vector<unsigned char>, 2>;

    explicit WebFrameRing(const std::filesystem::path& directory, size_t camera_count = 2);
    static nlohmann::json describe(const Stamp& stamp);
    static nlohmann::json describe(const std::array<EncodedFrame, 2>& pair);
    void publish(const nlohmann::json& record, const Images& images);
    size_t retained() const { return retained_.size(); }
    size_t retainedBytes() const { return retained_bytes_; }

private:
    struct Entry { uint64_t id; size_t bytes; };
    std::filesystem::path filename(uint64_t id, size_t camera) const;
    std::filesystem::path directory_;
    size_t camera_count_;
    std::deque<Entry> retained_;
    size_t retained_bytes_ = 0;
};
}  // namespace yolo::live
