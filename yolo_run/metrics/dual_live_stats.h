#pragma once

#include "camera/dual/dual_live.h"
#include "camera/dual/frame_pairer.h"
#include "npu/dual_npu.h"
#include <array>
#include <atomic>
#include <nlohmann/json.hpp>
#include <optional>
#include <vector>

namespace yolo::live {

class DualLiveStats {
public:
    struct ChannelSummary {
        nlohmann::json source;
        uint64_t packets_replaced;
        uint64_t previews_replaced;
        uint64_t crop_frames_replaced;
        DualFrameScheduler::Stats scheduler;
    };

    DualLiveStats(double started_ms, double warmup_seconds, double benchmark_seconds);
    double endMs() const { return end_ms_; }

    void captured(int camera, double timestamp_ms);
    void decoded(int camera, bool has_surface);
    void inferred(int camera, const Stamp& stamp);
    void corrected(int camera, const DetectionResult& detection);
    void cropBatchExpired(int camera, size_t count);
    void cropPoolExhausted(int camera);
    void cropsPrepared(int camera, double elapsed_ms);
    void osnetFinished(const OsnetResult& result, bool expired);
    void lateEmbedding(int camera);
    void predicted(int camera);
    void previewed(int camera);

    nlohmann::json metadata(const AppConfig& config, const DualLiveOptions& options,
                            nlohmann::json sources) const;
    nlohmann::json detectionEvent(int camera, const DetectionResult& detection,
                                  const std::vector<std::optional<int>>& local_ids,
                                  const std::vector<std::optional<uint64_t>>& global_ids,
                                  double track_begin_ms, double track_end_ms) const;
    nlohmann::json associationEvent(const reid::Association& association, double now_ms);
    nlohmann::json summary(const DualLiveOptions& options, const std::string& stop_reason,
                           const std::string& error, uint64_t log_dropped,
                           const std::array<ChannelSummary, 2>& channels,
                           const FramePairer::Stats& pairing) const;

private:
    struct Channel {
        uint64_t valid = 0, decoded = 0, decode_pool_dropped = 0, corrected = 0;
        std::atomic<uint64_t> inferred{0};
        uint64_t previews = 0, predicted = 0, crop_pool_dropped = 0;
        uint64_t embeddings = 0, invalid_embeddings = 0, stale_embeddings = 0, associations = 0;
        uint64_t crop_before_resize_expired = 0;
        double crop_cpu_ms = 0, osnet_total_ms = 0;
        double first_ms = 0, last_ms = 0;
        // 每个桶宽 1 ms，最后一桶记录溢出。长测期间内存有固定上限。
        std::array<uint64_t, 10002> detection_age{};
    };

    bool inWindow(double timestamp_ms) const;
    static nlohmann::json detectionLatency(const Channel& channel);

    const double begin_ms_, end_ms_, benchmark_seconds_;
    // 各阶段只写自己的计数。多核共同更新 inferred，主线程在 join 后汇总。
    std::array<Channel, 2> channels_;
};

}  // namespace yolo::live
