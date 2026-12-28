#include "tracking/assignment.h"
#include "tracking/byte_tracker.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace yolo;
using Matrix = std::vector<std::vector<float>>;
constexpr float threshold = .8F;
constexpr double penalty = .801;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void gatedBoxes() {
    auto square = [](float x) { return Detection{0, .9F, x, 10, x + 100, 110}; };
    ByteTracker tracker;
    std::vector<DetectionMatch> matches;
    tracker.updateAt({square(100), square(226)}, 0, 0, &matches);
    require(matches.size() == 2, "first frame did not start both tracks");
    const auto first = matches.front().track_id;
    tracker.updateAt({square(32), square(158)}, 1, 33, &matches);
    // Fused costs [[.8286, .7608], [1, .8286]]. The unbounded minimum
    // picks both diagonal edges, then post-filtering removes both matches.
    require(matches.size() == 1 && matches.front().detection_index == 1 &&
            matches.front().track_id == first, "threshold discarded the only eligible ByteTrack edge");
}

// Enumerate all partial assignments. This oracle allows either side to
// remain unmatched without depending on the solver's transposition or ties.
double best(const Matrix& costs, size_t row, unsigned used) {
    if (row == costs.size()) return 0;
    double value = best(costs, row + 1, used);
    for (size_t col = 0; col < costs[row].size(); ++col) {
        if (used & (1U << col) || costs[row][col] > threshold) continue;
        value = std::max(value, penalty - costs[row][col] + best(costs, row + 1, used | (1U << col)));
    }
    return value;
}

void verify(const Matrix& costs) {
    unsigned rows = 0, cols = 0;
    double value = 0;
    for (const auto& edge : hungarianAssign(costs, threshold)) {
        require(costs.at(edge.row).at(edge.col) == edge.cost && edge.cost <= threshold,
                "assignment used an ineligible edge");
        require(!(rows & (1U << edge.row)) && !(cols & (1U << edge.col)), "duplicate assignment");
        rows |= 1U << edge.row;
        cols |= 1U << edge.col;
        value += penalty - edge.cost;
    }
    require(std::abs(value - best(costs, 0, 0)) < 1e-5, "suboptimal gated assignment");
}

void exhaustive(size_t rows, size_t cols) {
    const float entries[] = {.24F, .8F, .94F};
    Matrix costs(rows, std::vector<float>(cols));
    size_t combinations = 1;
    for (size_t i = 0; i < rows * cols; ++i) combinations *= 3;
    for (size_t i = 0; i < combinations; ++i) {
        size_t code = i;
        for (auto& row : costs) for (auto& cost : row) {
            cost = entries[code % 3];
            code /= 3;
        }
        verify(costs);
    }
}
} // namespace

int main() {
    try {
        gatedBoxes();
        verify({{.82857F, .76076F}, {1.F, .82857F}});
        verify({{1e6F, .7F, .45F}, {.4F, 1e6F, 1e6F}, {.7F, .75F, .6F}, {1e6F, 1e6F, .9F}});
        exhaustive(3, 2);
        exhaustive(2, 3);
        exhaustive(3, 3);
        for (const Matrix& invalid : {Matrix{{1.F}, {}}, Matrix{{std::numeric_limits<float>::quiet_NaN()}}}) {
            bool rejected = false;
            try {
                hungarianAssign(invalid, threshold);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "invalid assignment matrix not rejected");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
