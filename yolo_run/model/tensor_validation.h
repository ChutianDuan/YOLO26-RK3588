#pragma once
#include <cmath>
#include <rknn_api.h>
#include <stdexcept>

namespace yolo {
// 校验模型原始张量。输入 RGB UINT8 和输出是否请求浮点转换由引擎决定。
inline void validateQuantization(const rknn_tensor_attr& a) {
    if (a.type != RKNN_TENSOR_FLOAT16 && a.type != RKNN_TENSOR_FLOAT32 && a.type != RKNN_TENSOR_INT8)
        throw std::runtime_error("unsupported tensor type");
    if (a.type == RKNN_TENSOR_INT8 && (a.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC
        || !std::isfinite(a.scale) || a.scale <= 0 || a.zp < -128 || a.zp > 127))
        throw std::runtime_error("invalid INT8 affine quantization");
}
}  // namespace yolo
