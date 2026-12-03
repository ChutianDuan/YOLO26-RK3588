#include "tracking/person_reid.h"
#include "tracking/assignment.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>

namespace yolo::reid {
namespace {
constexpr float max_cost = 1.F - 0.65F;
constexpr float forbidden = 1e6F;
constexpr double active_ms = 1000;

float matchCost(const Embedding& a, const Embedding& b) {
    const float similarity = std::inner_product(a.begin(), a.end(), b.begin(), 0.F);
    return 1.F - std::clamp(similarity, -1.F, 1.F);
}

std::vector<AssignmentMatch> matchWithUnassigned(std::vector<std::vector<float>> costs) {
    if (costs.empty()) return {};
    const size_t columns = costs.front().size();
    for (auto& row : costs) {
        for (float& cost : row)
            if (cost > max_cost) cost = forbidden;
        // Explicit unassigned alternatives keep gated edges out of the solution.
        row.resize(columns + costs.size(), max_cost + 0.001F);
    }
    return hungarianAssign(costs, max_cost);
}
}

cv::Rect cropRegion(const Detection& d, int width, int height) {
    if (width <= 0 || height <= 0 || !std::isfinite(d.x1) || !std::isfinite(d.y1) ||
        !std::isfinite(d.x2) || !std::isfinite(d.y2) ||
        d.class_id != 0 || !(d.score >= 0.30F) || !(d.visible_fraction >= 0.50F) ||
        !(d.x2 - d.x1 >= 16) || !(d.y2 - d.y1 >= 32)) return {};
    const int left = int(std::floor(std::clamp(d.x1, 0.F, float(width))));
    const int top = int(std::floor(std::clamp(d.y1, 0.F, float(height))));
    const int right = int(std::ceil(std::clamp(d.x2, 0.F, float(width))));
    const int bottom = int(std::ceil(std::clamp(d.y2, 0.F, float(height))));
    if (right - left < 16 || bottom - top < 32) return {};
    return {left, top, right - left, bottom - top};
}

void prepareCrop(const cv::Mat& bgr, const cv::Rect& region, cv::Mat& resized, cv::Mat& rgb) {
    cv::resize(bgr(region), resized, {128, 256}, 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
}

bool normalize(Embedding& values) {
    double sum = 0;
    for (float value : values) sum += double(value) * value;
    if (!std::isfinite(sum) || sum <= 0) return false;
    const double norm = std::sqrt(sum);
    for (auto& value : values) value = static_cast<float>(value / norm);
    return true;
}

void Associator::observe(int camera, int id, double timestamp) {
    locals_[camera][id].seen_ms = timestamp;
}

std::optional<uint64_t> Associator::globalId(int camera, int id, double timestamp) const {
    const auto& locals = locals_[camera];
    const auto it = locals.find(id);
    if (it == locals.end() || !it->second.global_id || timestamp - it->second.seen_ms > match_window_ms)
        return {};
    return it->second.global_id;
}

void Associator::expire(double timestamp) {
    for (size_t camera = 0; camera < locals_.size(); ++camera) {
        auto& locals = locals_[camera];
        for (auto it = locals.begin(); it != locals.end();) {
            if (timestamp - it->second.seen_ms <= match_window_ms) {
                ++it;
                continue;
            }
            const auto global = globals_.find(it->second.global_id);
            if (global != globals_.end()) {
                auto& owners = global->second.owners;
                if (owners[camera] == it->first) owners[camera] = 0;
                if (!owners[0] && !owners[1]) globals_.erase(global);
            }
            it = locals.erase(it);
        }
    }
}

std::vector<Association> Associator::apply(std::vector<Feature> features, double batch_end) {
    expire(batch_end - batch_ms);
    std::sort(features.begin(), features.end(), [](const auto& a, const auto& b) {
        return a.observation.timestamp_ms < b.observation.timestamp_ms;
    });
    std::array<std::vector<size_t>, 2> pending;
    std::vector<Association> result;
    auto bind = [&](const Observation& obs, uint64_t global_id) {
        auto& owner = globals_[global_id].owners[obs.camera_id];
        if (owner && owner != obs.local_id) locals_[obs.camera_id].at(owner).global_id = 0;
        owner = obs.local_id;
        locals_[obs.camera_id].at(obs.local_id).global_id = global_id;
    };
    for (auto& feature : features) {
        const auto& obs = feature.observation;
        auto& locals = locals_[obs.camera_id];
        auto it = locals.find(obs.local_id);
        if (it == locals.end()) continue;
        auto& local = it->second;
        if (!local.recent.empty() && obs.timestamp_ms <= local.recent.back().first) continue;
        local.recent.emplace_back(obs.timestamp_ms, feature.embedding);
        while (local.recent.size() > 3 || obs.timestamp_ms - local.recent.front().first > match_window_ms)
            local.recent.pop_front();
        local.mean.fill(0);
        for (const auto& sample : local.recent)
            for (size_t i = 0; i < local.mean.size(); ++i) local.mean[i] += sample.second[i];
        if (!normalize(local.mean)) local.mean = feature.embedding;
        if (!local.global_id) pending[obs.camera_id].push_back(result.size());
        result.push_back({std::move(feature), local.global_id});
    }

    // Match against the opposite camera's gallery before allocating new identities.
    for (int camera = 0; camera < 2; ++camera) {
        const int other = 1 - camera;
        std::vector<uint64_t> gallery;
        for (const auto& entry : globals_) {
            const auto& owners = entry.second.owners;
            if (!owners[other]) continue;
            if (owners[camera] && batch_end - locals_[camera].at(owners[camera]).seen_ms <= active_ms) continue;
            gallery.push_back(entry.first);
        }
        std::vector<std::vector<float>> costs(pending[camera].size(), std::vector<float>(gallery.size(), forbidden));
        for (size_t r = 0; r < costs.size(); ++r) {
            const auto& obs = result[pending[camera][r]].feature.observation;
            for (size_t c = 0; c < gallery.size(); ++c) {
                const auto& opposite = locals_[other].at(globals_.at(gallery[c]).owners[other]);
                if (!opposite.recent.empty() &&
                    std::abs(obs.timestamp_ms - opposite.seen_ms) <= match_window_ms &&
                    opposite.seen_ms - opposite.recent.back().first <= match_window_ms)
                    costs[r][c] = matchCost(locals_[camera].at(obs.local_id).mean, opposite.mean);
            }
        }
        for (const auto& match : matchWithUnassigned(std::move(costs))) {
            auto& row = result[pending[camera][match.row]];
            row.global_id = gallery[match.col];
            bind(row.feature.observation, row.global_id);
        }
        auto& waiting = pending[camera];
        waiting.erase(std::remove_if(waiting.begin(), waiting.end(), [&](size_t i) { return result[i].global_id; }),
                      waiting.end());
    }

    std::vector<std::vector<float>> peers(pending[0].size(), std::vector<float>(pending[1].size()));
    for (size_t a = 0; a < peers.size(); ++a) {
        const auto& left = result[pending[0][a]].feature.observation;
        for (size_t b = 0; b < pending[1].size(); ++b) {
            const auto& right = result[pending[1][b]].feature.observation;
            peers[a][b] = matchCost(locals_[0].at(left.local_id).mean, locals_[1].at(right.local_id).mean);
        }
    }
    for (const auto& match : matchWithUnassigned(std::move(peers))) {
        auto& left = result[pending[0][match.row]];
        auto& right = result[pending[1][match.col]];
        left.global_id = right.global_id = next_id_++;
        bind(left.feature.observation, left.global_id);
        bind(right.feature.observation, right.global_id);
    }
    for (auto& row : result) {
        if (row.global_id) continue;
        row.global_id = next_id_++;
        bind(row.feature.observation, row.global_id);
    }
    return result;
}
}  // namespace yolo::reid
