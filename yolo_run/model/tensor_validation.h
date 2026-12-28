#pragma once
#include <cmath>
#include <rknn_api.h>
#include <stdexcept>

namespace yolo {
// Application buffers use RGB UINT8 and want_float=1. These checks apply to
// the queried model tensors, before the Runtime performs any conversion.
inline void validateQuantization(const rknn_tensor_attr& a) {
    if (a.type != RKNN_TENSOR_FLOAT16 && a.type != RKNN_TENSOR_FLOAT32 && a.type != RKNN_TENSOR_INT8)
        throw std::runtime_error("unsupported tensor type");
    if (a.type == RKNN_TENSOR_INT8 && (a.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC
        || !std::isfinite(a.scale) || a.scale <= 0 || a.zp < -128 || a.zp > 127))
        throw std::runtime_error("invalid INT8 affine quantization");
}
}  // namespace yolo
