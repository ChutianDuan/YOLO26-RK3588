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
// The configured export selects the decoder. Do not infer semantics from shape alone.
void validateModelLayout(const rknn_tensor_attr& input,
                         const std::vector<rknn_tensor_attr>& outputs,
                         const AppConfig& config);
std::vector<Detection> decodeYolo26(const float* boxes, const float* scores,
                                  size_t anchors, const TensorInput& input,
                                  const AppConfig& config, YoloPostprocessScratch* scratch = nullptr);
std::vector<Detection> decodeYolo26E2E(const std::vector<float>& rows, const TensorInput& input,
                                      const AppConfig& config);
}  // namespace yolo
