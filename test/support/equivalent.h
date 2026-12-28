#pragma once
#include "model/inference_types.h"
#include <cmath>
#include <stdexcept>
#include <string>

namespace yolo::test {
inline void equivalent(const InferResult& a, const InferResult& b) {
    if (a.detections.size() != b.detections.size())
        throw std::runtime_error("same RGB: DMA/CPU detection count mismatch");
    for (size_t i = 0; i < a.detections.size(); ++i) {
        const auto& x = a.detections[i];
        const auto& y = b.detections[i];
        if (x.class_id == y.class_id && std::abs(x.score - y.score) <= 1e-6F &&
            std::abs(x.x1 - y.x1) <= 1e-3F && std::abs(x.y1 - y.y1) <= 1e-3F &&
            std::abs(x.x2 - y.x2) <= 1e-3F && std::abs(x.y2 - y.y2) <= 1e-3F) continue;
        throw std::runtime_error("same RGB: DMA/CPU class/order/score/coordinates mismatch at frame " +
            std::to_string(a.frame_index) + " detection " + std::to_string(i) + ", scores " +
            std::to_string(x.score) + "/" + std::to_string(y.score));
    }
}
}  // namespace yolo::test
