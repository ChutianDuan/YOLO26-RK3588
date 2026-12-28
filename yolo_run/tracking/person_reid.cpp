#include "tracking/person_reid.h"
#include "tracking/assignment.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace yolo::reid {
namespace {
constexpr float max_cost = 1.F - 0.65F;
constexpr float forbidden = 1e6F;
constexpr double active_ms = 1000;

float matchCost(const Embedding& a, const Embedding& b) {
    const float similarity = std::inner_product(a.begin(), a.end(), b.begin(), 0.F);
    return 1.F - std::clamp(similarity, -1.F, 1.F);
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

int64_t FeatureBatches::batchKey(double timestamp_ms) const {
    const double index = (timestamp_ms - origin_ms_) / batch_ms;
    if (!(index >= 0 && index < static_cast<double>(std::numeric_limits<int64_t>::max())))
        throw std::invalid_argument("invalid ReID timestamp relative to batch origin");
    // (1000.1 + 100) - 1000.1 略小于 100。用与 take() 相同的绝对边界
    // 判断归属，避免减法舍入把边界帧划到上批，也不提前接纳边界前一帧。
    const auto nearest = static_cast<int64_t>(std::round(index));
    return timestamp_ms < origin_ms_ + nearest * batch_ms ? nearest - 1 : nearest;
}

CropLease FeatureBatches::advance(int camera, double timestamp, bool has_crops) {
    const auto key = batchKey(timestamp);
    auto& last = latest_.at(camera);
    if (key < last) throw std::logic_error("out-of-order ReID tracker batch");
    last = key;
    if (!has_crops || key <= closed_) return {};
    // The coordinator normally wakes every 4 ms. Bound retained state even if
    // the optional display stalls. No frame or DMA lease is stored in the map.
    if (batches_.size() >= 32 && !batches_.count(key)) return {};
    auto& pending = batches_[key].pending;
    auto lease = pending.lock();
    if (!lease) pending = lease = std::make_shared<PendingCrops>();
    return lease;
}

bool FeatureBatches::submit(Feature feature) {
    const auto key = batchKey(feature.observation.timestamp_ms);
    auto it = batches_.find(key);
    if (it == batches_.end()) return false; // already timed out
    it->second.features.push_back(std::move(feature));
    return true;
}

std::optional<FeatureBatches::Ready> FeatureBatches::take(double now, bool flush) {
    if (batches_.empty()) return {};
    auto first = batches_.begin();
    const auto key = first->first;
    const double end = origin_ms_ + (key + 1) * batch_ms;
    // A later tracker observation on BOTH cameras rules out new candidates.
    // The token must also be gone, otherwise a crop can still produce a result.
    const bool settled = std::min(latest_[0], latest_[1]) > key && first->second.pending.expired();
    if (!flush && !settled && now < end + max_sample_age_ms) return {};
    Ready result{end, std::move(first->second.features)};
    closed_ = key;
    batches_.erase(first);
    return result;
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
    auto averageAt = [](const Local& local, double timestamp_ms, Embedding& mean) {
        const Embedding* latest = nullptr;
        mean.fill(0);
        for (const auto& [time, sample] : local.recent) {
            if (std::abs(timestamp_ms - time) > match_window_ms) continue;
            latest = &sample;
            for (size_t i = 0; i < mean.size(); ++i) mean[i] += sample[i];
        }
        if (!latest) return false;
        if (!normalize(mean)) mean = *latest;
        return true;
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
        averageAt(local, obs.timestamp_ms, local.mean);
        if (!local.global_id) pending[obs.camera_id].push_back(result.size());
        result.push_back({std::move(feature), local.global_id, local.global_id ? "retained" : "new"});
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
            const auto& query = locals_[camera].at(obs.local_id).mean;
            for (size_t c = 0; c < gallery.size(); ++c) {
                const auto& owners = globals_.at(gallery[c]).owners;
                // 在批次中途才满 1 秒的所有者，仍须保护早于到期时刻的观测。
                if (owners[camera] &&
                    obs.timestamp_ms - locals_[camera].at(owners[camera]).seen_ms <= active_ms) continue;
                const auto& opposite = locals_[other].at(owners[other]);
                // 结算时对侧跟踪器可能已处理更晚的小框。外观有效期只看本次查询
                // 与样本的源时间，不能由未产生特征的后续观测缩短或延长。
                if (opposite.recent.empty() ||
                    std::abs(obs.timestamp_ms - opposite.recent.back().first) > match_window_ms) continue;
                // 同批查询的源时刻也可能不同。只在部分样本越界时重算，保留对侧缓存。
                if (obs.timestamp_ms - opposite.recent.front().first <= match_window_ms) {
                    costs[r][c] = matchCost(query, opposite.mean);
                } else {
                    Embedding mean;
                    if (averageAt(opposite, obs.timestamp_ms, mean)) costs[r][c] = matchCost(query, mean);
                }
            }
        }
        for (const auto& match : hungarianAssign(costs, max_cost)) {
            auto& row = result[pending[camera][match.row]];
            row.global_id = gallery[match.col];
            row.method = "gallery";
            row.similarity = 1.F - match.cost;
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
    for (const auto& match : hungarianAssign(peers, max_cost)) {
        auto& left = result[pending[0][match.row]];
        auto& right = result[pending[1][match.col]];
        left.global_id = right.global_id = next_id_++;
        left.method = right.method = "peer";
        left.similarity = right.similarity = 1.F - match.cost;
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
