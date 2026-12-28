#include "metrics/sampler.h"
#include <nlohmann/json.hpp>

namespace yolo::trace {
Sampler::Sampler(const std::filesystem::path& dir) : output_(dir / "samples.jsonl") {}

void Sampler::sample(const nlohmann::json* pipeline) {
    auto row = resources_.sample();
    if (pipeline) row["pipeline"] = *pipeline;
    output_ << row.dump() << '\n';
    output_.flush();
}
} // namespace yolo::trace
