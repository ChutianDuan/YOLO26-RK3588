#include "model/yolo_postprocess.h"
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
template<class F>
void rejects(F run) {
    try {
        run();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid YOLO26 input accepted");
}

void test() {
    auto config = yolo::loadAppConfig(COCO_E2E_CONFIG);
    if (config.output_interface != "e2e") throw std::runtime_error("wrong output interface");
    auto wrong = config;
    wrong.use_letterbox = false;
    rejects([&] { yolo::validateConfig(wrong); });
    wrong = config;
    wrong.output_interface = "raw";
    rejects([&] { yolo::validateConfig(wrong); });
    wrong.output_interface = "split";
    yolo::validateConfig(wrong);

    rknn_tensor_attr input{}, output{};
    input.type = output.type = RKNN_TENSOR_FLOAT16;
    input.fmt = RKNN_TENSOR_NHWC;
    input.n_dims = 4;
    input.dims[0] = 1; input.dims[1] = 640; input.dims[2] = 640; input.dims[3] = 3;
    input.n_elems = 640 * 640 * 3;
    output.fmt = RKNN_TENSOR_UNDEFINED;
    output.n_dims = 3;
    output.dims[0] = 1; output.dims[1] = 300; output.dims[2] = 6;
    output.n_elems = 1800;
    std::strcpy(output.name, "output0");
    yolo::validateModelLayout(input, {output}, config);
    rejects([&] { yolo::validateModelLayout(input, {output}, wrong); });
    rejects([&] { yolo::validateModelLayout(input, {output, output}, config); });
    auto invalid = output;
    invalid.type = RKNN_TENSOR_INT8;
    rejects([&] { yolo::validateModelLayout(input, {invalid}, config); });
    invalid = output;
    std::swap(invalid.dims[1], invalid.dims[2]);
    rejects([&] { yolo::validateModelLayout(input, {invalid}, config); });
    invalid = output;
    ++invalid.n_elems;
    rejects([&] { yolo::validateModelLayout(input, {invalid}, config); });
    invalid = output;
    invalid.name[0] = 'x';
    rejects([&] { yolo::validateModelLayout(input, {invalid}, config); });

    for (const bool traffic : {false, true}) {
        auto split_config = wrong;
        auto rgb = input;
        if (traffic) {
            split_config.input_width = rgb.dims[2] = 800;
            split_config.input_height = rgb.dims[1] = 608;
            rgb.n_elems = 800 * 608 * 3;
            split_config.num_classes = 10;
        }
        auto boxes = output, scores = output;
        boxes.dims[1] = 4;
        scores.dims[1] = split_config.num_classes;
        auto validate = [&](uint32_t count) {
            boxes.dims[2] = scores.dims[2] = count;
            boxes.n_elems = boxes.dims[1] * count;
            scores.n_elems = scores.dims[1] * count;
            yolo::validateModelLayout(rgb, {scores, boxes}, split_config);
        };
        const uint32_t count = traffic ? 9975 : 8400;
        validate(count);
        rejects([&] { validate(count - 1); });
        rejects([&] { validate(count + 1); });
    }

    yolo::TensorInput image{};
    image.image_width = 800; image.image_height = 600;
    image.letterbox = {0.8F, 0.8F, 0, 80};
    config.class_conf_thresholds.assign(80, -1);
    config.class_conf_thresholds[79] = 0.2F;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> rows{
        8, 64, 160, 96, 0.25F, 0,
        8, 64, 160, 96, 0.2F, 79,
        8, 64, 160, 96, 0.2F, 78,
        8, 64, 160, 96, 0.8F, -1,
        8, 64, 160, 96, 0.8F, 80,
        8, 64, 160, 96, 0.8F, 0.5F,
        8, 64, 160, 96, 0.8F, nan,
        8, 64, 160, 96, nan, 2,
        8, 64, 160, 96, 1.1F, 2,
        8, 64, nan, 96, 0.8F, 2,
        8, 64, 160, 70, 0.8F, 2
    };
    rows.resize(1800);
    const auto found = yolo::decodeYolo26E2E(rows, image, config);
    if (found.size() != 2 || found[0].class_id != 0 || found[1].class_id != 79 ||
        found[1].score != 0.2F || found[0].x1 != 10 || found[0].x2 != 200 ||
        found[0].y1 != 0 || found[0].y2 != 20 || found[0].visible_fraction != 0.5F)
        throw std::runtime_error("wrong e2e threshold, order, inverse letterbox or visible fraction");
    rejects([&] { yolo::decodeYolo26E2E(rows, image, wrong); });
    rows.pop_back();
    rejects([&] { yolo::decodeYolo26E2E(rows, image, config); });

    // The split path uses class-major scores and channel-major coordinates.
    const float xy[] = {8, 0, 64, 0, 160, 0, 96, 0};
    std::vector<float> scores(2 * 80, 0);
    scores[0] = 0.25F; scores[2 * 79] = 0.2F;
    rejects([&] { yolo::decodeYolo26(xy, scores.data(), 2, image, config); });
    wrong.class_conf_thresholds = config.class_conf_thresholds;
    const auto split = yolo::decodeYolo26(xy, scores.data(), 2, image, wrong);
    if (split.size() != found.size() || split[1].class_id != found[1].class_id ||
        split[1].visible_fraction != found[1].visible_fraction || split[0].x1 != found[0].x1)
        throw std::runtime_error("split/e2e restoration mismatch");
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
