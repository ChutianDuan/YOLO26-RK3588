#include "model/osnet_engine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <rknn_api.h>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

void check(int rc, const char* operation) {
    if (rc != RKNN_SUCC) throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(rc));
}

struct Context {
    rknn_context value = 0;
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() {
        if (value && rknn_destroy(value) != RKNN_SUCC) std::terminate();
    }
};

Json tensor(rknn_context context, rknn_query_cmd request, uint32_t index) {
    rknn_tensor_attr attr{};
    attr.index = index;
    check(rknn_query(context, request, &attr, sizeof(attr)), "query tensor");
    if (attr.n_dims == 0 || attr.n_dims > RKNN_MAX_DIMS || !std::isfinite(attr.scale))
        throw std::runtime_error("invalid tensor metadata");
    return {{"name", std::string(attr.name, strnlen(attr.name, sizeof(attr.name)))},
            {"shape", std::vector<uint32_t>(attr.dims, attr.dims + attr.n_dims)},
            {"type", get_type_string(attr.type)}, {"format", get_format_string(attr.fmt)},
            {"quantization", get_qnt_type_string(attr.qnt_type)}, {"scale", attr.scale}, {"zp", attr.zp},
            {"elements", attr.n_elems}, {"width_stride", attr.w_stride},
            {"bytes", attr.size}, {"bytes_with_stride", attr.size_with_stride}};
}

Json inspect(const fs::path& path) {
    const auto size = fs::file_size(path);
    if (size == 0 || size > 512 * 1024 * 1024) throw std::runtime_error("invalid model size");
    std::vector<char> bytes(size);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(bytes.data(), size)) throw std::runtime_error("cannot read model");
    Context context;
    check(rknn_init(&context.value, bytes.data(), static_cast<uint32_t>(size), 0, nullptr), "rknn_init");
    rknn_sdk_version version{};
    rknn_input_output_num counts{};
    check(rknn_query(context.value, RKNN_QUERY_SDK_VERSION, &version, sizeof(version)), "query version");
    check(rknn_query(context.value, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "query count");
    if (counts.n_input != 1 || !counts.n_output || counts.n_output > 2)
        throw std::runtime_error("expected one input and one or two outputs");
    Json outputs = Json::array();
    for (uint32_t i = 0; i < counts.n_output; ++i)
        outputs.push_back(tensor(context.value, RKNN_QUERY_OUTPUT_ATTR, i));
    return {{"model", path.filename().string()}, {"bytes", size}, {"runtime", version.api_version},
            {"driver", version.drv_version}, {"input", tensor(context.value, RKNN_QUERY_INPUT_ATTR, 0)},
            {"native_input", tensor(context.value, RKNN_QUERY_NATIVE_INPUT_ATTR, 0)}, {"outputs", outputs}};
}

std::shared_ptr<cv::Mat> crop(const fs::path& root, const Json& item) {
    const auto path = root / item.at("image").get<std::string>();
    const auto bgr = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) throw std::runtime_error("cannot read crop source " + path.string());
    cv::Rect region(0, 0, bgr.cols, bgr.rows);
    if (item.contains("xyxy")) {
        const auto& box = item.at("xyxy");
        if (!box.is_array() || box.size() != 4) throw std::runtime_error("expected xyxy coordinates");
        yolo::Detection detection{0, 1, box[0], box[1], box[2], box[3]};
        if (detection.x1 < 0 || detection.y1 < 0 || detection.x2 > bgr.cols || detection.y2 > bgr.rows)
            throw std::runtime_error("crop outside source image");
        region = yolo::reid::cropRegion(detection, bgr.cols, bgr.rows);
    }
    if (region.empty()) throw std::runtime_error("empty or undersized crop");
    auto rgb = std::make_shared<cv::Mat>();
    cv::Mat resized;
    yolo::reid::prepareCrop(bgr, region, resized, *rgb);
    return rgb;
}

// Keep one context at a time and only the reference embeddings in process.
// Don't write images, identifiers or appearance vectors to the output.
void compare(const fs::path& manifest, int count, char** paths) {
    if (fs::file_size(manifest) > 1024 * 1024) throw std::runtime_error("crop manifest exceeds 1 MiB");
    std::ifstream input(manifest);
    const auto crops = Json::parse(input);
    if (!crops.is_array() || crops.empty() || crops.size() > 4096)
        throw std::runtime_error("expected 1..4096 crop records");
    std::vector<yolo::reid::Embedding> reference;
    reference.reserve(crops.size());
    for (int m = 0; m < count; ++m) {
        yolo::reid::OsnetEngine engine(paths[m], 1000);
        double sum = 0, minimum = 1;
        for (size_t i = 0; i < crops.size(); ++i) {
            const auto result = engine.infer(crop(manifest.parent_path(), crops[i]));
            if (!result) throw std::runtime_error("invalid embedding at crop " + std::to_string(i));
            if (!m) {
                reference.push_back(*result);
            } else {
                const double cosine = std::clamp(
                    std::inner_product(result->begin(), result->end(), reference[i].begin(), 0.0), -1., 1.);
                minimum = std::min(minimum, cosine);
                sum += cosine;
            }
        }
        if (m) {
            Json result{{"reference", fs::path(paths[0]).filename().string()},
                        {"model", fs::path(paths[m]).filename().string()}, {"crops", crops.size()},
                        {"cosine_min", minimum}, {"cosine_mean", sum / crops.size()}};
            std::cout << result.dump() << '\n';
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 3 && std::string(argv[1]) == "inspect") {
            for (int i = 2; i < argc; ++i) std::cout << inspect(argv[i]).dump() << '\n';
        } else if (argc >= 5 && std::string(argv[1]) == "cosine") {
            cv::setNumThreads(1);
            compare(argv[2], argc - 3, argv + 3);
        } else {
            std::cerr << "Usage: edge_model_probe inspect MODEL.rknn...\n"
                         "       edge_model_probe cosine CROPS.json REFERENCE.rknn MODEL.rknn...\n";
            return (argc == 2 && std::string(argv[1]) == "--help") ? 0 : 2;
        }
        if (!std::cout.flush()) throw std::runtime_error("cannot write probe results");
    } catch (const std::exception& e) {
        std::cerr << "edge_model_probe: " << e.what() << '\n';
        return 1;
    }
}
