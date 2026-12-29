#include "model/yolo_postprocess.h"
#include "tracking/byte_tracker.h"
#include "tracking/person_reid.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace yolo;
using namespace yolo::reid;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void testTrackAndCrop() {
    ByteTracker tracker;
    const std::vector<Detection> detections{{0, 0.2F, 90, 90, 110, 125}, {0, 0.9F, 8, 9, 39, 72}};
    std::vector<DetectionMatch> matches;
    tracker.updateAt(detections, 0, 1000, &matches);
    require(matches.size() == 1 && matches[0].detection_index == 1, "tracker did not return original detection index");
    const int id = matches[0].track_id;
    tracker.updateAt({{0, 0.4F, 9, 9, 40, 72}}, 1, 1033, &matches);
    require(matches.size() == 1 && matches[0].track_id == id && matches[0].detection_index == 0, "low-score match index");
    tracker.updateAt({}, 2, 1066, &matches);
    require(matches.empty(), "prediction reported a real detection index");

    const auto crop = cropRegion(detections[1], 128, 128);
    require(crop == cv::Rect(8, 9, 31, 63), "original detection crop geometry");
    cv::Mat bgr(128, 128, CV_8UC3, cv::Scalar(30, 40, 50));
    bgr(crop).setTo(cv::Scalar(11, 22, 33));
    cv::Mat resized, rgb;
    prepareCrop(bgr, crop, resized, rgb);
    require(rgb.cols == 128 && rgb.rows == 256 && rgb.isContinuous(), "invalid OSNet crop shape");
    require(rgb.at<cv::Vec3b>(255, 127) == cv::Vec3b(33, 22, 11), "incorrect crop pixels or channel order");
    auto clipped = detections[1];
    clipped.visible_fraction = 0.49F;
    require(cropRegion(clipped, 128, 128).empty(), "clipped crop accepted");
}

// Full two-stage ordering followed by per-class thresholds matches the original decoder.
void testPostprocess() {
    constexpr size_t anchors = 8400;
    constexpr int classes = 80;
    AppConfig config;
    config.num_classes = classes;
    config.class_conf_thresholds.assign(classes, -1);
    config.class_conf_thresholds[0] = 0.2F;
    config.class_conf_thresholds[3] = 0.73F;
    TensorInput input;
    input.image_width = 10000;
    input.image_height = 600;
    std::vector<float> scores(anchors * classes), boxes(anchors * 4);
    std::minstd_rand generator(41);
    for (auto& score : scores) score = (generator() % 101) / 100.F;
    for (size_t i = 0; i < scores.size(); i += 11) scores[i] = std::numeric_limits<float>::quiet_NaN();
    for (size_t i = 0; i < scores.size(); i += 17) scores[i] = 1.01F;
    for (size_t i = 0; i < anchors; ++i) {
        boxes[i] = float(i);
        boxes[i + anchors] = -10;
        boxes[i + anchors * 2] = float(i + 10);
        boxes[i + anchors * 3] = 30;
    }
    std::vector<size_t> order(anchors);
    std::vector<float> maxima(anchors, -1);
    std::iota(order.begin(), order.end(), 0);
    auto valid = [](float score) { return std::isfinite(score) && score >= 0 && score <= 1 ? score : -1.F; };
    for (size_t i = 0; i < anchors; ++i)
        for (int cls = 0; cls < classes; ++cls) maxima[i] = std::max(maxima[i], valid(scores[cls * anchors + i]));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return maxima[a] > maxima[b]; });
    struct Entry { int cls; size_t anchor; float score; };
    std::vector<Entry> expected;
    for (size_t i = 0; i < 300; ++i)
        for (int cls = 0; cls < classes; ++cls) expected.push_back({cls, order[i], valid(scores[cls * anchors + order[i]])});
    std::stable_sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) { return a.score > b.score; });
    expected.resize(300);
    expected.erase(std::remove_if(expected.begin(), expected.end(), [&](auto row) {
        const auto threshold = config.class_conf_thresholds[row.cls];
        return row.score < (threshold >= 0 ? threshold : config.conf_threshold);
    }), expected.end());
    YoloPostprocessScratch scratch;
    const auto actual = decodeYolo26(boxes.data(), scores.data(), anchors, input, config, &scratch);
    require(actual.size() == expected.size(), "optimized Top-K changed detection count");
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto& d = actual[i];
        const auto& e = expected[i];
        require(d.class_id == e.cls && d.score == e.score && d.x1 == float(e.anchor) && d.x2 == float(e.anchor + 10) &&
            d.y1 == 0 && d.y2 == 30 && d.visible_fraction == 0.75F, "optimized Top-K changed the contents or ordering");
    }
    std::fill(scores.begin(), scores.end(), 0.01F);
    require(decodeYolo26(boxes.data(), scores.data(), anchors, input, config, &scratch).empty(), "scratch retained stale detections");
}

void testInt8Scores() {
    // 非整向量长度覆盖尾部。框的 x1 唯一标识原始候选，便于核对并列时的顺序。
    constexpr size_t n = 317;
    AppConfig config;
    config.num_classes = 5;
    config.class_conf_thresholds = {-1.F, .125F, .75F, -1.F, -1.F};
    TensorInput input;
    input.image_width = n + 1;
    input.image_height = 20;
    std::vector<float> boxes(n * 4, 0);
    for (size_t i = 0; i < n; ++i) {
        boxes[i] = float(i);
        boxes[i + 2 * n] = float(i + 1);
        boxes[i + 3 * n] = 15;
    }
    std::vector<int8_t> raw(n * config.num_classes, -128);
    std::vector<float> scores(raw.size());
    rknn_tensor_attr attr{};
    attr.type = RKNN_TENSOR_INT8;
    attr.fmt = RKNN_TENSOR_NCHW;
    attr.n_dims = 3;
    attr.dims[0] = 1; attr.dims[1] = config.num_classes; attr.dims[2] = n;
    attr.n_elems = attr.size = raw.size();
    attr.qnt_type = RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC;
    attr.zp = -128;
    attr.scale = 1.F / 256;
    YoloPostprocessScratch scratch;
    auto compare = [&] {
        std::transform(raw.begin(), raw.end(), scores.begin(), [&](int8_t q) { return (q - attr.zp) * attr.scale; });
        const auto ref = decodeYolo26(boxes.data(), scores.data(), n, input, config);
        const auto got = decodeYolo26Int8(boxes.data(), raw.data(), attr, input, config, scratch);
        require(got.size() == ref.size(), "INT8 Top-K count changed");
        for (size_t i = 0; i < got.size(); ++i)
            require(got[i].class_id == ref[i].class_id && got[i].score == ref[i].score && got[i].x1 == ref[i].x1,
                    "INT8 Top-K score, class or order changed");
        return got.size();
    };
    raw[n - 1] = -64;      // 恰好 0.25
    raw[2 * n - 1] = -96;  // 同一候选，恰好达到类别 1 的 0.125
    raw[3 * n - 1] = 63;   // 低于类别 2 的 0.75
    require(compare() == 2, "sparse candidates incorrectly limited the second Top-K");
    // 类别 2 的 150 个高分占用第二轮名额后才被类别阈值剔除，不能回填第 301 项。
    std::fill(raw.begin(), raw.end(), -128);
    std::fill_n(raw.begin() + n, 150, 32);
    std::fill_n(raw.begin() + 2 * n, 150, 63);
    raw[n - 1] = -64;
    require(compare() == 150, "class-specific thresholds applied before the second Top-K");
    std::fill(raw.begin(), raw.end(), 127);
    require(compare() == 300, "dense INT8 ties changed Top-K");
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = int(i % 256) - 128;
    attr.scale = 0.00386143F;
    compare();
    std::fill(raw.begin(), raw.end(), -128);
    require(!compare(), "stale INT8 detections");
    config.conf_threshold = 0;
    require(compare() > 0, "zero probability lost at an inclusive threshold");
    for (auto scale : {0.F, .005F, std::numeric_limits<float>::quiet_NaN()}) {
        attr.scale = scale;
        require(!canRankInt8Scores(attr), "unsafe probability range used raw scores");
    }
    attr.scale = 1.F / 255;
    attr.zp = -127;
    require(!canRankInt8Scores(attr), "negative probabilities accepted");
    attr.zp = -128;
    ++attr.size;
    require(!canRankInt8Scores(attr), "noncompact scores used raw indexing");
}
}  // namespace

int main() {
    try {
        testTrackAndCrop();
        testPostprocess();
        testInt8Scores();
        std::cout << "dual-camera CPU checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
