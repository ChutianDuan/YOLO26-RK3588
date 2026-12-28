#pragma once

#include "tracking/person_reid.h"
#include <filesystem>
#include <memory>
#include <rknn_api.h>

namespace yolo::reid {
void validateOsnetLayout(const rknn_tensor_attr& input, const rknn_tensor_attr& output);

class OsnetEngine {
public:
    OsnetEngine(const std::filesystem::path& model, int timeout_ms);
    ~OsnetEngine();
    std::optional<Embedding> infer(const std::shared_ptr<cv::Mat>& rgb);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace yolo::reid
