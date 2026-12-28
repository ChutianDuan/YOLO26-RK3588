#pragma once
#include "metrics/resource_sampler.h"
#include <filesystem>
#include <fstream>
#include <nlohmann/json_fwd.hpp>
namespace yolo::trace {
class Sampler {
  public:
    explicit Sampler(const std::filesystem::path &directory);
    void sample(const nlohmann::json* pipeline = nullptr);
    bool good() const { return output_.good(); }

  private:
    std::ofstream output_;
    ResourceSampler resources_;
};
} // namespace yolo::trace
