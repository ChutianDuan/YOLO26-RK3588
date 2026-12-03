#pragma once
#include <rknn_api.h>
#include "config/app_config.h"
#include "model/inference_types.h"

namespace yolo {
struct YoloPostprocessScratch {
    struct Anchor { size_t index; float score; };
    struct Pair { size_t anchor, order; int cls; float score; };
    std::vector<float> anchor_scores;
    std::vector<Anchor> ranked;
    std::vector<Pair> pairs;
};
// Only the deployed YOLO26 one-to-one, two-output export is accepted.
void validateModelLayout(const rknn_tensor_attr& input,
                         const std::vector<rknn_tensor_attr>& outputs,
                         const AppConfig& config);
std::vector<Detection> decodeYolo26(const float* boxes, const float* scores,
                                  size_t anchors, const TensorInput& input,
                                  const AppConfig& config, YoloPostprocessScratch* scratch = nullptr);
}  // namespace yolo
