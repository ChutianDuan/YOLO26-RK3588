#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <utility>

namespace yolo::trace {
// 生成双路和 trace 共用的资源采样行。文件与采样频率由调用方管理。
class ResourceSampler {
public:
    ResourceSampler();
    nlohmann::json sample();

private:
    std::map<std::string, std::filesystem::path> gauges_;
    std::map<std::string, std::pair<uint64_t, uint64_t>> cpu_;
    uint64_t last_wall_ns_ = 0, last_process_ns_ = 0;
};
} // namespace yolo::trace
