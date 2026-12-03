#pragma once

#include "model/inference_types.h"
#include <array>
#include <deque>
#include <map>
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
};
struct Association {
    Feature feature;
    uint64_t global_id;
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
