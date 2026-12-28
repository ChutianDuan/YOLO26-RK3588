#pragma once

#include "model/inference_types.h"
#include <array>
#include <deque>
#include <map>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace yolo::reid {
constexpr double max_sample_age_ms = 500;
constexpr double sample_interval_ms = 1000;
constexpr double match_window_ms = 3000;
constexpr double batch_ms = 100;
using Embedding = std::array<float, 512>;

struct Observation {
    int camera_id, local_id;
    uint64_t frame_id;
    int64_t sequence;
    double timestamp_ms;
    size_t det_id;
    Detection detection;
};
struct Feature {
    Observation observation;
    Embedding embedding;
    double queue_ms, inference_ms;
    double completed_ms = 0;
};
struct Association {
    Feature feature;
    uint64_t global_id;
    const char* method = "new";
    std::optional<float> similarity{};
};

// One token per source-time batch, shared by crop preparation, queued RGBs and
// the active OSNet call. Dropping a queued crop also releases its reference.
struct PendingCrops {};
using CropLease = std::shared_ptr<const PendingCrops>;

// Serialized together with Associator. Each tracker advances in source order.
class FeatureBatches {
public:
    // 回放以两路共享的起点分批，实摄沿用单调时钟原点。
    explicit FeatureBatches(double origin_ms = 0) : origin_ms_(origin_ms) {}
    CropLease advance(int camera, double timestamp_ms, bool has_crops);
    bool submit(Feature feature);
    struct Ready {
        double end_ms;
        std::vector<Feature> features;
    };
    std::optional<Ready> take(double now_ms, bool flush);

private:
    int64_t batchKey(double timestamp_ms) const;
    const double origin_ms_;
    struct Batch {
        std::weak_ptr<const PendingCrops> pending;
        std::vector<Feature> features;
    };
    std::array<int64_t, 2> latest_{{-1, -1}};
    std::map<int64_t, Batch> batches_;
    int64_t closed_ = -1;
};

cv::Rect cropRegion(const Detection& detection, int width, int height);
void prepareCrop(const cv::Mat& bgr, const cv::Rect& region, cv::Mat& resized, cv::Mat& rgb);
bool normalize(Embedding& values);

// All calls are serialized by the dual-camera coordinator.
class Associator {
public:
    void observe(int camera, int local_id, double timestamp_ms);
    std::optional<uint64_t> globalId(int camera, int local_id, double timestamp_ms) const;
    std::vector<Association> apply(std::vector<Feature> features, double batch_end_ms);
    void expire(double timestamp_ms);

private:
    struct Local {
        double seen_ms = 0;
        uint64_t global_id = 0;
        std::deque<std::pair<double, Embedding>> recent;
        Embedding mean{};
    };
    struct Global { std::array<int, 2> owners{}; };
    std::array<std::map<int, Local>, 2> locals_;
    std::map<uint64_t, Global> globals_;
    uint64_t next_id_ = 1;
};
}  // namespace yolo::reid
