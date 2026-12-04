#include "profiling/sampler.h"
#include <nlohmann/json.hpp>

namespace yolo::trace {
Sampler::Sampler(const std::filesystem::path& dir) : output_(dir / "samples.jsonl") {}

void Sampler::sample() {
    output_ << resources_.sample().dump() << '\n';
    output_.flush();
}
} // namespace yolo::trace
