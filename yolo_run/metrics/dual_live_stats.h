#pragma once

#include "camera/dual/dual_live.h"
#include "camera/dual/frame_pairer.h"
#include "metrics/latency_histogram.h"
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
        bool replay_eof = true;
        double replay_fps = 0;
    };
    struct QueueSample {
        size_t sync_waiting, packet_waiting;
        uint64_t sync_dropped;
        DualFrameScheduler::Snapshot scheduler;
    };

    DualLiveStats(double started_ms, double warmup_seconds, double benchmark_seconds);
    double beginMs() const { return begin_ms_; }
    double endMs() const { return end_ms_; }
    bool captureDeadlineReached(double now_ms, bool replay) const;

    void captured(int camera, double timestamp_ms);
    void decoded(int camera, bool has_surface);
    void inferred(int camera, const Stamp& stamp);
    void corrected(int camera, const DetectionResult& detection, double track_ms = 0);
    void cropBatchExpired(int camera, size_t count);
    void cropPoolExhausted(int camera);
    void cropsPrepared(int camera, double elapsed_ms);
    void osnetFinished(const OsnetResult& result, bool expired);
    void lateEmbedding(int camera);
    void previewed(int camera, double timestamp_ms, bool predicted);

    nlohmann::json metadata(const AppConfig& config, const DualLiveOptions& options,
                            nlohmann::json sources) const;
    nlohmann::json detectionEvent(int camera, const DetectionResult& detection,
                                  const std::vector<std::optional<int>>& local_ids,
                                  const std::vector<std::optional<uint64_t>>& global_ids,
                                  double track_begin_ms, double track_end_ms) const;
    nlohmann::json associationEvent(const reid::Association& association, double now_ms);
    static nlohmann::json coreCounters(const DualNpu& npu);
    nlohmann::json pipelineSample(const std::array<QueueSample, 2>& samples,
                                  const DualNpu& npu, uint64_t web_pairs) const;
    static nlohmann::json threadSample();
    nlohmann::json summary(const DualLiveOptions& options, const std::string& stop_reason,
                           const std::string& error, uint64_t log_dropped,
                           const std::array<ChannelSummary, 2>& channels,
                           const FramePairer::Stats& pairing, bool capture_error = false) const;

private:
    struct Channel {
        std::atomic<uint64_t> valid{0}, inferred{0}, corrected{0};
        uint64_t decoded = 0, decode_pool_dropped = 0;
        uint64_t previews = 0, predicted = 0, crop_pool_dropped = 0;
        uint64_t window_previews = 0, window_predicted = 0;
        uint64_t embeddings = 0, invalid_embeddings = 0, stale_embeddings = 0, associations = 0;
        // 跟踪端发现批次已结算、裁剪端发现任务过期均计入此项。
        std::atomic<uint64_t> crop_before_resize_expired{0};
        double crop_cpu_ms = 0, osnet_total_ms = 0;
        double first_ms = 0, last_ms = 0;
        double first_period_ms = 0, last_period_ms = 0;
        bool seen_during_warmup = false;
        // 每个桶宽 1 ms，最后一桶记录溢出。长测期间内存有固定上限。
        MillisecondHistogram<10000> detection_age;
        MillisecondHistogram<200, 10> decode, queue, rga, rknn, postprocess, track;
    };

    bool inWindow(double timestamp_ms) const;
    // 仅在采集线程 join 后读取首末时间，判定回放是否覆盖整个计量窗口。
    bool replayCoversWindow(size_t id, const ChannelSummary& input) const;

    const double begin_ms_, end_ms_, benchmark_seconds_;
    // 阶段内独占写，运行中跨线程采样的计数用原子变量。其余数据在 join 后汇总。
    std::array<Channel, 2> channels_;
};

}  // namespace yolo::live
