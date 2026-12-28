#include "model/osnet_engine.h"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void rejects(const rknn_tensor_attr& input, const rknn_tensor_attr& output) {
    try {
        yolo::reid::validateOsnetLayout(input, output);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid OSNet layout accepted");
}

void test() {
    rknn_tensor_attr input{}, output{};
    input.type = output.type = RKNN_TENSOR_FLOAT16;
    input.fmt = RKNN_TENSOR_NHWC;
    input.n_dims = 4;
    input.dims[0] = 1; input.dims[1] = 256; input.dims[2] = 128; input.dims[3] = 3;
    input.n_elems = 128 * 256 * 3;
    output.n_dims = 2;
    output.dims[0] = 1; output.dims[1] = output.n_elems = 512;
    yolo::reid::validateOsnetLayout(input, output);
    input.type = RKNN_TENSOR_INT8;
    rejects(input, output);
    input.qnt_type = RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC;
    input.scale = 1.F / 255;
    input.zp = -128;
    yolo::reid::validateOsnetLayout(input, output);
    output.type = RKNN_TENSOR_INT8;
    output.qnt_type = RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC;
    output.scale = 0.098667696F;
    output.zp = -128;
    yolo::reid::validateOsnetLayout(input, output);
    for (auto scale : {0.F, -0.1F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        auto invalid = output;
        invalid.scale = scale;
        rejects(input, invalid);
    }
    for (int zp : {-129, 128}) {
        auto invalid = output;
        invalid.zp = zp;
        rejects(input, invalid);
    }
    auto invalid = output;
    invalid.dims[1] = 256;
    rejects(input, invalid);
    invalid = output;
    invalid.n_dims = RKNN_MAX_DIMS + 1;
    rejects(input, invalid);
    invalid = output;
    invalid.type = RKNN_TENSOR_INT16;
    rejects(input, invalid);
    input.fmt = RKNN_TENSOR_NCHW;
    rejects(input, output);
    input.dims[1] = 3; input.dims[2] = 256; input.dims[3] = 128;
    yolo::reid::validateOsnetLayout(input, output);
}
}  // namespace

int main() {
    try {
        test();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
