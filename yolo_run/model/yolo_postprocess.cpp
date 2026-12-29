#include "model/yolo_postprocess.h"
#include "model/tensor_validation.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace yolo {
namespace {
constexpr size_t e2e_rows = 300;
constexpr size_t e2e_columns = 6;

void validateGeometry(const TensorInput& input, const AppConfig& c) {
    if (c.num_classes <= 0 ||
        (!c.class_conf_thresholds.empty() && c.class_conf_thresholds.size() != size_t(c.num_classes)) ||
        input.image_width <= 0 || input.image_height <= 0 ||
        !std::isfinite(input.letterbox.scale_x) || !std::isfinite(input.letterbox.scale_y) ||
        !std::isfinite(input.letterbox.pad_w) || !std::isfinite(input.letterbox.pad_h) ||
        input.letterbox.scale_x <= 0 || input.letterbox.scale_y <= 0)
        throw std::runtime_error("invalid YOLO26 decoder input");
}

// Both exports supply decoded xyxy in model pixels. Keep the unclipped area
// for the ReID crop quality gate, including boxes crossing the image boundary.
void appendDetection(std::vector<Detection>& detections, const TensorInput& input, const AppConfig& c,
                     int cls, float score, const float* xy, size_t step) {
    const float threshold = !c.class_conf_thresholds.empty() && c.class_conf_thresholds[cls] >= 0
        ? c.class_conf_thresholds[cls] : c.conf_threshold;
    if (!(score >= threshold && score <= 1)) return;
    const float x1 = (xy[0] - input.letterbox.pad_w) / input.letterbox.scale_x;
    const float y1 = (xy[step] - input.letterbox.pad_h) / input.letterbox.scale_y;
    const float x2 = (xy[2 * step] - input.letterbox.pad_w) / input.letterbox.scale_x;
    const float y2 = (xy[3 * step] - input.letterbox.pad_h) / input.letterbox.scale_y;
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) return;
    Detection d;
    d.class_id = cls;
    d.score = score;
    d.x1 = std::clamp(x1, 0.0F, float(input.image_width));
    d.y1 = std::clamp(y1, 0.0F, float(input.image_height));
    d.x2 = std::clamp(x2, 0.0F, float(input.image_width));
    d.y2 = std::clamp(y2, 0.0F, float(input.image_height));
    if (d.x2 > d.x1 && d.y2 > d.y1) {
        d.visible_fraction = ((d.x2 - d.x1) * (d.y2 - d.y1)) / ((x2 - x1) * (y2 - y1));
        detections.push_back(d);
    }
}
}  // namespace

void validateModelLayout(const rknn_tensor_attr& in, const std::vector<rknn_tensor_attr>& out, const AppConfig& c) {
    // 先验证维度、类型和量化参数，避免形状近似的其他 YOLO 模型被误解码。
    if (in.n_dims != 4 || in.fmt != RKNN_TENSOR_NHWC || in.dims[0] != 1 ||
        in.dims[1] != unsigned(c.input_height) || in.dims[2] != unsigned(c.input_width) || in.dims[3] != 3 ||
        in.n_elems != unsigned(c.input_width * c.input_height * 3))
        throw std::runtime_error("RKNN input must be [1," + std::to_string(c.input_height) + "," +
                                 std::to_string(c.input_width) + ",3] NHWC");
    validateQuantization(in);
    if (c.output_interface == "e2e") {
        if (out.size() != 1) throw std::runtime_error("YOLO26 COCO e2e requires one output");
        const auto& a = out.front();
        // The supplied integrated models retain FP16 in the TopK/Gather path,
        // including the two quantized variants. Never apply a shared INT8 scale.
        if (c.input_width != 640 || c.input_height != 640 || c.num_classes != 80 || !c.use_letterbox ||
            a.n_dims != 3 || a.dims[0] != 1 || a.dims[1] != e2e_rows || a.dims[2] != e2e_columns ||
            a.n_elems != e2e_rows * e2e_columns || a.type != RKNN_TENSOR_FLOAT16 ||
            a.fmt != RKNN_TENSOR_UNDEFINED || std::strncmp(a.name, "output0", sizeof(a.name)) != 0)
            throw std::runtime_error("expected YOLO26 COCO e2e output0 FP16 [1,300,6]");
        return;
    }
    if (c.output_interface != "split") throw std::runtime_error("unknown YOLO26 output interface");
    if (out.size() != 2) throw std::runtime_error("YOLO26 requires exactly boxes and scores outputs");
    bool boxes = false, scores = false;
    uint32_t anchors = 0;
    for (const auto& a : out) {
        validateQuantization(a);
        if (a.n_dims != 3 || a.dims[0] != 1 || !a.dims[2] ||
            uint64_t(a.n_elems) != uint64_t(a.dims[1]) * a.dims[2] ||
            a.n_elems > std::numeric_limits<uint32_t>::max() / sizeof(float) ||
            (a.fmt != RKNN_TENSOR_NCHW && a.fmt != RKNN_TENSOR_UNDEFINED))
            throw std::runtime_error("unexpected YOLO26 output layout");
        if (anchors && anchors != a.dims[2]) throw std::runtime_error("YOLO26 outputs have different candidate counts");
        anchors = a.dims[2];
        // 四类模型的两个输出具有相同形状，必须用约定的名称消除歧义。
        const bool box_tensor = a.dims[1] == 4 &&
            (c.num_classes != 4 || std::strncmp(a.name, "boxes", sizeof(a.name)) == 0);
        const bool score_tensor = a.dims[1] == unsigned(c.num_classes) &&
            (c.num_classes != 4 || std::strncmp(a.name, "scores", sizeof(a.name)) == 0);
        if (box_tensor && !boxes) boxes = true;
        else if (score_tensor && !scores) scores = true;
        else throw std::runtime_error("expected boxes[1,4,N] and scores[1," + std::to_string(c.num_classes) + ",N]");
    }
    if (!boxes || !scores) throw std::runtime_error("missing YOLO26 output");
    // Both deployed split families concatenate one grid per stride 8/16/32.
    // Two mutually consistent tensors can still belong to a different head.
    const bool coco = c.input_width == 640 && c.input_height == 640 && c.num_classes == 80;
    const bool traffic = c.input_width == 800 && c.input_height == 608 && c.num_classes == 10;
    if (coco || traffic) {
        uint32_t expected = 0;
        for (int stride : {8, 16, 32})
            expected += (c.input_width / stride) * (c.input_height / stride);
        if (anchors != expected)
            throw std::runtime_error("expected " + std::to_string(expected) + " YOLO26 split candidates");
    }
}

namespace {
template<class Score>
std::vector<Detection> decodeSplit(const float* boxes, const Score* scores, size_t anchors,
                                   const TensorInput& input, const AppConfig& c, YoloPostprocessScratch& work,
                                   std::vector<Score>& maxima, float scale = 1.F, int zp = 0) {
    validateGeometry(input, c);
    if (!boxes || !scores || anchors == 0 || c.output_interface != "split")
        throw std::runtime_error("invalid YOLO26 split decoder input");
    // 对齐当前 YOLO26 one-to-one 导出：先按每个候选的最高类别分数选 TopK，
    // 再对候选/类别组合选 TopK；同一候选可保留多个类别，不额外执行 NMS。
    // 并列分数按原始次序排序，与参考 NumPy 稳定排序一致，尤其影响 INT8 大量同分情况。
    float minimum_threshold = c.conf_threshold;
    for (float threshold : c.class_conf_thresholds)
        if (threshold >= 0) minimum_threshold = std::min(minimum_threshold, threshold);

    // scores[1,C,N] 按类别连续。INT8 全张量共用正的 scale，先取最大值再反量化。
    // 浮点路径仍要排除 NaN 和大于 1 的值，负值过不了非负的最低阈值。
    const auto probability = [=](Score value) {
        if constexpr (std::is_same_v<Score, float>) return value;
        else return (value - zp) * scale;
    };
    maxima.assign(anchors, std::numeric_limits<Score>::lowest());
    // 保留连续区首地址，让板端 GCC 将 INT8 内层循环向量化为 smax。
    Score* best = maxima.data();
    for (int cls = 0; cls < c.num_classes; ++cls) {
        const Score* class_scores = scores + size_t(cls) * anchors;
        for (size_t i = 0; i < anchors; ++i) {
            Score score = class_scores[i];
            if constexpr (std::is_same_v<Score, float>) score = score <= 1.F ? score : -1.F;
            best[i] = std::max(best[i], score);
        }
    }
    // 低于所有阈值的候选不会挤掉任何保留项。第二次 Top-K 的上限仍按原始 N
    // 计算，同一候选可以有多个类别入选，不能用筛选后的候选数限制输出框数。
    auto& ranked = work.ranked;
    ranked.clear();
    ranked.reserve(anchors);
    for (size_t i = 0; i < anchors; ++i) {
        const float score = probability(best[i]);
        if (score >= minimum_threshold) ranked.push_back({i, score});
    }
    const size_t count = std::min<size_t>(300, anchors);
    const auto anchorOrder = [](const auto& a, const auto& b) {
        return a.score != b.score ? a.score > b.score : a.index < b.index;
    };
    const size_t anchor_count = std::min(count, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + anchor_count, ranked.end(), anchorOrder);
    auto& pairs = work.pairs;
    pairs.clear();
    pairs.reserve(count * c.num_classes);
    for (size_t rank = 0; rank < anchor_count; ++rank) {
        for (int cls = 0; cls < c.num_classes; ++cls) {
            const float score = probability(scores[size_t(cls) * anchors + ranked[rank].index]);
            if (score >= minimum_threshold && score <= 1.F)
                pairs.push_back({ranked[rank].index, rank * c.num_classes + size_t(cls), cls, score});
        }
    }
    const auto pairOrder = [](const auto& a, const auto& b) {
        return a.score != b.score ? a.score > b.score : a.order < b.order;
    };
    const size_t pair_count = std::min(count, pairs.size());
    std::partial_sort(pairs.begin(), pairs.begin() + pair_count, pairs.end(), pairOrder);
    std::vector<Detection> detections;
    detections.reserve(pair_count);
    for (size_t rank = 0; rank < pair_count; ++rank) {
        const auto& pair = pairs[rank];
        appendDetection(detections, input, c, pair.cls, pair.score, boxes + pair.anchor, anchors);
    }
    return detections;
}
}  // namespace

std::vector<Detection> decodeYolo26(const float* boxes, const float* scores, size_t anchors,
                                   const TensorInput& input, const AppConfig& c,
                                   YoloPostprocessScratch* scratch) {
    YoloPostprocessScratch local;
    auto& work = scratch ? *scratch : local;
    return decodeSplit(boxes, scores, anchors, input, c, work, work.anchor_scores);
}

bool canRankInt8Scores(const rknn_tensor_attr& a) {
    // 仿射反量化 (q - zp) * scale 单调递增。检查两个端点即可覆盖所有 256 个值。
    return a.type == RKNN_TENSOR_INT8 && a.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
           (a.fmt == RKNN_TENSOR_NCHW || a.fmt == RKNN_TENSOR_UNDEFINED) &&
           a.n_elems && a.size == a.n_elems && a.zp == -128 && a.scale > 0 && 255.F * a.scale <= 1.F;
}

std::vector<Detection> decodeYolo26Int8(const float* boxes, const int8_t* scores,
                                      const rknn_tensor_attr& attr, const TensorInput& input,
                                      const AppConfig& c, YoloPostprocessScratch& work) {
    if (!canRankInt8Scores(attr) || attr.n_dims != 3 || attr.dims[0] != 1 ||
        attr.dims[1] != unsigned(c.num_classes) || uint64_t(attr.dims[1]) * attr.dims[2] != attr.n_elems)
        throw std::runtime_error("invalid YOLO26 INT8 scores");
    return decodeSplit(boxes, scores, attr.dims[2], input, c, work, work.anchor_scores_int8, attr.scale, attr.zp);
}

std::vector<Detection> decodeYolo26E2E(const std::vector<float>& rows, const TensorInput& input,
                                      const AppConfig& c) {
    validateGeometry(input, c);
    if (c.output_interface != "e2e" || c.num_classes != 80 || rows.size() != e2e_rows * e2e_columns)
        throw std::runtime_error("invalid YOLO26 COCO e2e decoder input");
    // Top-K is already part of the RKNN graph. Preserve order and same-box
    // multi-class detections, and validate class IDs before converting to int.
    std::vector<Detection> detections;
    detections.reserve(e2e_rows);
    for (size_t offset = 0; offset < rows.size(); offset += e2e_columns) {
        const float* row = rows.data() + offset;
        const float cls = row[5];
        if (!(cls >= 0 && cls < c.num_classes && std::floor(cls) == cls)) continue;
        appendDetection(detections, input, c, static_cast<int>(cls), row[4], row, 1);
    }
    return detections;
}
}  // namespace yolo
