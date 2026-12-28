#include "model/osnet_engine.h"
#include "model/tensor_validation.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace yolo::reid {
namespace {
constexpr unsigned rgb_bytes = 128 * 256 * 3;

void check(int rc, const char* operation) {
    if (rc != RKNN_SUCC) throw std::runtime_error(std::string("OSNet ") + operation + ": " + std::to_string(rc));
}
}

void validateOsnetLayout(const rknn_tensor_attr& input, const rknn_tensor_attr& output) {
    const bool nhwc = input.fmt == RKNN_TENSOR_NHWC && input.dims[1] == 256 && input.dims[2] == 128 && input.dims[3] == 3;
    const bool nchw = input.fmt == RKNN_TENSOR_NCHW && input.dims[1] == 3 && input.dims[2] == 256 && input.dims[3] == 128;
    if (input.n_dims != 4 || input.dims[0] != 1 || input.n_elems != rgb_bytes || (!nhwc && !nchw))
        throw std::runtime_error("OSNet tensor must represent one 128x256 RGB crop");
    unsigned feature_axes = 0;
    for (uint32_t i = 0; i < output.n_dims && i < RKNN_MAX_DIMS; ++i) {
        if (output.dims[i] == 512) ++feature_axes;
        else if (output.dims[i] != 1) throw std::runtime_error("unexpected OSNet output dimensions");
    }
    if (output.n_dims > RKNN_MAX_DIMS || output.n_elems != 512 || feature_axes != 1)
        throw std::runtime_error("OSNet requires one 512-element embedding");
    validateQuantization(input);
    validateQuantization(output);
}

class OsnetEngine::Impl {
public:
    explicit Impl(int timeout) : timeout_ms(timeout) {}
    ~Impl() {
        if (!context) return;
        if (pending) {
            rknn_run_extend wait{};
            wait.timeout_ms = timeout_ms;
            wait.fence_fd = -1;
            if (rknn_wait(context, &wait) != RKNN_SUCC) {
                std::cerr << "OSNet completion could not be confirmed\n";
                std::terminate();
            }
        }
        if (rknn_destroy(context) != RKNN_SUCC) {
            std::cerr << "OSNet context cleanup failed\n";
            std::terminate();
        }
    }

    void initialize(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) throw std::runtime_error("cannot open OSNet model: " + path.string());
        const auto size = file.tellg();
        if (size <= 0 || size > 64 * 1024 * 1024) throw std::runtime_error("invalid OSNet model size");
        std::vector<char> model(static_cast<size_t>(size));
        file.seekg(0);
        if (!file.read(model.data(), size)) throw std::runtime_error("cannot read OSNet model");
        check(rknn_init(&context, model.data(), static_cast<uint32_t>(model.size()), 0, nullptr), "rknn_init");
        check(rknn_set_core_mask(context, RKNN_NPU_CORE_2), "rknn_set_core_mask");
        rknn_input_output_num counts{};
        check(rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "query IO count");
        if (counts.n_input != 1 || counts.n_output != 1) throw std::runtime_error("OSNet requires one input and one output");
        rknn_tensor_attr input{}, output{};
        check(rknn_query(context, RKNN_QUERY_INPUT_ATTR, &input, sizeof(input)), "query input");
        check(rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)), "query output");
        validateOsnetLayout(input, output);
    }

    std::optional<Embedding> infer(const std::shared_ptr<cv::Mat>& rgb) {
        if (active_crop) throw std::runtime_error("OSNet context unusable after a failed hardware call");
        if (!rgb || rgb->cols != 128 || rgb->rows != 256 || rgb->type() != CV_8UC3 || !rgb->isContinuous())
            throw std::runtime_error("invalid OSNet RGB crop");
        active_crop = rgb;
        rknn_input input{};
        input.buf = rgb->data;
        input.size = rgb_bytes;
        input.type = RKNN_TENSOR_UINT8;
        input.fmt = RKNN_TENSOR_NHWC;
        check(rknn_inputs_set(context, 1, &input), "rknn_inputs_set");
        rknn_run_extend run{};
        run.timeout_ms = timeout_ms;
        run.fence_fd = -1;
        pending = true;
        check(rknn_run(context, &run), "rknn_run");
        rknn_output output{};
        // Runtime also converts the INT8 variant. Applying scale/zp again would
        // corrupt the cosine similarity between embeddings.
        output.want_float = 1;
        check(rknn_outputs_get(context, 1, &output, nullptr), "rknn_outputs_get");
        pending = false;
        Embedding embedding;
        const bool valid = output.buf && output.size == embedding.size() * sizeof(float);
        if (valid) std::memcpy(embedding.data(), output.buf, output.size);
        check(rknn_outputs_release(context, 1, &output), "rknn_outputs_release");
        active_crop.reset();
        if (!valid || !normalize(embedding)) return {};
        return embedding;
    }

private:
    rknn_context context = 0;
    int timeout_ms;
    bool pending = false;
    std::shared_ptr<cv::Mat> active_crop;
};

OsnetEngine::OsnetEngine(const std::filesystem::path& model, int timeout_ms)
    : impl_(std::make_unique<Impl>(timeout_ms)) {
    impl_->initialize(model);
}
OsnetEngine::~OsnetEngine() = default;
std::optional<Embedding> OsnetEngine::infer(const std::shared_ptr<cv::Mat>& rgb) { return impl_->infer(rgb); }
}  // namespace yolo::reid
