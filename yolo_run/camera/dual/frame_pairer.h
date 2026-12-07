#pragma once

#include "camera/common/live_media.h"
#include <array>
#include <cmath>
#include <deque>
#include <utility>

namespace yolo::live {

// 调用方串行提交各路时间戳严格递增的帧。配对保留源时间，按原顺序消费两路帧。
class FramePairer {
public:
    static constexpr size_t queue_depth = 2;
    static constexpr double max_wait_ms = 50;
    using Pair = std::array<EncodedFrame, 2>;

    struct Stats {
        std::array<uint64_t, 2> dropped{};
        uint64_t matched = 0;
        double max_skew_ms = 0;
    };

    explicit FramePairer(double tolerance_ms) : tolerance_ms_(tolerance_ms) {
        if (!std::isfinite(tolerance_ms) || tolerance_ms < 0)
            throw std::invalid_argument("--sync-tolerance-ms must be finite and nonnegative");
    }

    void put(int camera, EncodedFrame frame) {
        auto& queue = pending_[camera];
        if (queue.size() == queue_depth) drop(camera);
        queue.push_back(std::move(frame));
    }

    std::optional<Pair> take(double now_ms) {
        while (!pending_[0].empty() && !pending_[1].empty()) {
            const int earlier = time(0) <= time(1) ? 0 : 1;
            const auto& opposite = pending_[1 - earlier].front();
            const double target = opposite.stamp.timestamp_ms;
            auto& candidates = pending_[earlier];
            const double gap = std::abs(time(earlier) - target);
            if (gap > tolerance_ms_) {
                drop(earlier); // 对侧后续帧只会更晚。
                continue;
            }
            if (gap != 0 && candidates.size() > 1) {
                const double next = candidates[1].stamp.timestamp_ms;
                if (next < target) {
                    drop(earlier); // 继续寻找目标时间之后的第一帧。
                    continue;
                }
                if (std::abs(next - target) < gap) drop(earlier);
            } else if (gap != 0 && !finished_[earlier] &&
                       !timedOut(candidates.front(), now_ms) && !timedOut(opposite, now_ms)) {
                return {}; // 给时间更接近的后续帧一次到达机会。
            }

            const double skew = std::abs(time(0) - time(1));
            if (skew > stats_.max_skew_ms) stats_.max_skew_ms = skew;
            Pair pair{std::move(pending_[0].front()), std::move(pending_[1].front())};
            ++stats_.matched;
            for (size_t camera = 0; camera < pair.size(); ++camera) {
                pair[camera].stamp.pair_id = stats_.matched;
                pending_[camera].pop_front();
            }
            return pair;
        }
        for (int camera = 0; camera < 2; ++camera) {
            auto& queue = pending_[camera];
            while (!queue.empty() && (finished_[1 - camera] || timedOut(queue.front(), now_ms))) drop(camera);
        }
        return {};
    }

    void finish(int camera) { finished_[camera] = true; }
    bool finished() const { return finished_[0] && finished_[1]; }
    void cancel() { for (auto& queue : pending_) queue.clear(); }
    const Stats& stats() const { return stats_; }

private:
    double time(int camera) const { return pending_[camera].front().stamp.timestamp_ms; }
    static bool timedOut(const EncodedFrame& frame, double now_ms) {
        return now_ms - frame.stamp.arrival_ms >= max_wait_ms;
    }
    void drop(int camera) {
        pending_[camera].pop_front();
        ++stats_.dropped[camera];
    }

    const double tolerance_ms_;
    std::array<std::deque<EncodedFrame>, 2> pending_;
    std::array<bool, 2> finished_{};
    Stats stats_;
};

}  // namespace yolo::live
