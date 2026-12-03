#pragma once

#include "tracking/person_reid.h"
#include <filesystem>
#include <memory>

namespace yolo::reid {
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
