#pragma once
#include <rknn_api.h>
#include "config/app_config.h"
#include "model/inference_types.h"

namespace yolo {
struct YoloPostprocessScratch {
    struct Anchor { size_t index; float score; };
    struct Pair { size_t anchor, order; int cls; float score; };
    std::vector<float> anchor_scores;
    std::vector<int8_t> anchor_scores_int8;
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
// 仅当整个量化取值范围都是合法概率时，才能直接在 INT8 中取最大值。
bool canRankInt8Scores(const rknn_tensor_attr& scores);
std::vector<Detection> decodeYolo26Int8(const float* boxes, const int8_t* scores,
                                      const rknn_tensor_attr& attr, const TensorInput& input,
                                      const AppConfig& config, YoloPostprocessScratch& scratch);
std::vector<Detection> decodeYolo26E2E(const std::vector<float>& rows, const TensorInput& input,
                                      const AppConfig& config);
}  // namespace yolo
