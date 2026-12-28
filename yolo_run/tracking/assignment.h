#pragma once

#include <cstddef>
#include <vector>

namespace yolo {
struct AssignmentMatch {
    size_t row, col;
    float cost;
};

// 最小化合法匹配的代价之和，未匹配项代价为 threshold + 0.001。
// 代价必须是有限的，阈值按包含等号处理。返回原矩阵的行、列和代价。
std::vector<AssignmentMatch> hungarianAssign(const std::vector<std::vector<float>>& costs, float threshold);
}
