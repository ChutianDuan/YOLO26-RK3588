#pragma once

#include <cstddef>
#include <vector>

namespace yolo {
struct AssignmentMatch {
    size_t row, col;
    float cost;
};

std::vector<AssignmentMatch> hungarianAssign(const std::vector<std::vector<float>>& costs, float threshold);
}
