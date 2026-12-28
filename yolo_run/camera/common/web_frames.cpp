#include "camera/common/web_frames.h"

#include <cstdio>
#include <stdexcept>

namespace yolo::live {
namespace fs = std::filesystem;

namespace {
// 临时文件与最终名称在同一目录内，原子 rename 之前必须确认 close 成功。
void writeFile(const fs::path& path, const void* bytes, size_t count) {
    const auto temporary = path.string() + ".tmp";
    auto* file = std::fopen(temporary.c_str(), "wbx");
    if (!file) throw std::runtime_error("cannot create web frame file: " + temporary);
    const bool written = std::fwrite(bytes, 1, count, file) == count;
    const int status = std::fclose(file);
    try {
        if (!written || status != 0) throw std::runtime_error("cannot write web frame file: " + path.string());
        fs::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}
}  // namespace

WebFrameRate::WebFrameRate(unsigned fps) : enabled_(fps != 0), sampler_(fps) {
    if (fps > 30) throw std::invalid_argument("--web-fps must be between 0 and 30");
}

bool WebFrameRate::select(double timestamp_ms) {
    if (!enabled_) return false;
    if (sampler_.select(timestamp_ms)) return true;
    ++skipped_;
    return false;
}

WebFrameRing::WebFrameRing(const fs::path& directory, size_t camera_count)
    : directory_(directory), camera_count_(camera_count) {
    if (camera_count != 1 && camera_count != 2)
        throw std::invalid_argument("web frame ring requires one or two cameras");
    if (!fs::create_directory(directory_))
        throw std::runtime_error("web frames directory must be new: " + directory_.string());
}

nlohmann::json WebFrameRing::describe(const Stamp& stamp) {
    // 单路沿用 frame_id 作为发布键。驱动源序号可能非零起始，也可能跳号。
    return {{"pair_id", stamp.frame_id}, {"frame_ids", {stamp.frame_id}},
            {"source_sequences", {stamp.sequence}}, {"timestamp_ms", {stamp.timestamp_ms}}};
}

nlohmann::json WebFrameRing::describe(const std::array<EncodedFrame, 2>& pair) {
    const auto& left = pair[0].stamp;
    const auto& right = pair[1].stamp;
    if (!left.pair_id || left.pair_id != right.pair_id)
        throw std::logic_error("web output requires a matched frame pair");
    return {{"type", "pair"}, {"pair_id", left.pair_id}, {"frame_ids", {left.frame_id, right.frame_id}},
            {"source_sequences", {left.sequence, right.sequence}}, {"paired_ms", left.paired_ms},
            {"timestamp_ms", {left.timestamp_ms, right.timestamp_ms}}, {"skew_ms", left.pair_skew_ms}};
}

fs::path WebFrameRing::filename(uint64_t id, size_t camera) const {
    return directory_ / (std::to_string(id) + "-" + std::to_string(camera) + ".jpg");
}

void WebFrameRing::publish(const nlohmann::json& record, const Images& images) {
    const uint64_t id = record.at("pair_id");
    if (!id || (!retained_.empty() && id <= retained_.back().id))
        throw std::logic_error("web frame pair IDs must increase");
    size_t bytes = 0;
    for (size_t camera = 0; camera < camera_count_; ++camera) {
        const auto& image = images[camera];
        if (image.size() > max_bytes / 2 || !hasMjpegLayout(image.data(), image.size()))
            throw std::runtime_error("invalid MJPEG data for web pair " + std::to_string(id));
        bytes += image.size();
    }
    const auto metadata = record.dump() + '\n';
    size_t written = 0;
    try {
        for (; written < camera_count_; ++written)
            writeFile(filename(id, written), images[written].data(), images[written].size());
        writeFile(directory_ / "latest.json", metadata.data(), metadata.size());
    } catch (...) {
        // 第二张图或提交记录失败时，上一对依然可读，撤销本次未提交的图。
        std::error_code ignored;
        for (size_t camera = 0; camera < written; ++camera) fs::remove(filename(id, camera), ignored);
        throw;
    }
    retained_.push_back({id, bytes});
    retained_bytes_ += bytes;
    while (retained_.size() > max_pairs || retained_bytes_ > max_bytes) {
        const auto oldest = retained_.front();
        for (size_t camera = 0; camera < camera_count_; ++camera) fs::remove(filename(oldest.id, camera));
        retained_bytes_ -= oldest.bytes;
        retained_.pop_front();
    }
}
}  // namespace yolo::live
