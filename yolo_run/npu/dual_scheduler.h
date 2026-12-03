#pragma once

#include "image/decoded_frame.h"
#include "tracking/person_reid.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <variant>

namespace yolo::live {

// 每路只保留一张待检帧。已派发任务占用名额，直到 ByteTrack 按序完成校正。
template<class Frame, class Result> class DualScheduler {
public:
    struct Crop {
        reid::Observation observation;
        std::shared_ptr<cv::Mat> rgb;
        double queued_ms;
    };
    struct DetectionJob { Frame frame; int camera; uint64_t order; double queued_ms; };
    using Job = std::variant<DetectionJob, Crop>;
    struct Stats { uint64_t replaced = 0, crop_replaced = 0, crop_expired = 0; };

    DualScheduler(bool shared, bool reid) : shared_(shared), reid_(reid) {}

    void putFrame(int camera, Frame frame, double now) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_) return;
        auto& channel = channels_[camera];
        if (channel.waiting) ++channel.stats.replaced;
        channel.waiting.emplace(DetectionJob{std::move(frame), camera, 0, now});
        changed_.notify_all();
    }
    void finishInput(int camera) {
        std::lock_guard<std::mutex> lock(mutex_);
        channels_[camera].input_finished = true;
        changed_.notify_all();
    }
    bool wantsCrop(int camera, int local_id, double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        return wantsCropLocked(camera, local_id, timestamp);
    }
    void putCrop(Crop crop) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& obs = crop.observation;
        auto& channel = channels_[obs.camera_id];
        if (!wantsCropLocked(obs.camera_id, obs.local_id, obs.timestamp_ms)) return;
        if (crop.queued_ms - obs.timestamp_ms > reid::max_sample_age_ms) {
            ++channel.stats.crop_expired;
            return;
        }
        if (channel.crops.size() == 8) {
            channel.crops.pop_front();
            ++channel.stats.crop_replaced;
        }
        channel.crops.push_back(std::move(crop));
        changed_.notify_all();
    }
    void finishCrops() {
        std::lock_guard<std::mutex> lock(mutex_);
        crops_finished_ = true;
        changed_.notify_all();
    }

    std::optional<Job> take(int core) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!cancelled_) {
            const double now = nowMs();
            if (auto job = takeLocked(core, now)) return job;
            const bool active_reid = core == 2 && reid_;
            const bool crop_pending = !channels_[0].crops.empty() || !channels_[1].crops.empty();
            if (detectionFinished(core) && (!active_reid || (crops_finished_ && !crop_pending))) return {};
            if (active_reid && crop_pending && now < next_crop_ms_)
                changed_.wait_for(lock, std::chrono::duration<double, std::milli>(next_crop_ms_ - now));
            else
                changed_.wait(lock);
        }
        return {};
    }
    // 传入确定的时刻，便于测试轮询、限频与过期边界。
    std::optional<Job> tryTake(int core, double now) {
        std::lock_guard<std::mutex> lock(mutex_);
        return cancelled_ ? std::nullopt : takeLocked(core, now);
    }
    void finishCrop() {
        std::lock_guard<std::mutex> lock(mutex_);
        active_crop_.reset();
        changed_.notify_all();
    }
    void complete(int camera, uint64_t order, Result result) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_) return;
        auto& channel = channels_[camera];
        channel.results[order % channel.results.size()].emplace(std::move(result));
        changed_.notify_all();
    }
    std::optional<Result> takeResult(int camera) {
        std::unique_lock<std::mutex> lock(mutex_);
        auto& channel = channels_[camera];
        auto& slot = channel.results[channel.next_result % channel.results.size()];
        changed_.wait(lock, [&] {
            return cancelled_ || slot || (channel.input_finished && !channel.waiting && !channel.outstanding);
        });
        if (cancelled_ || !slot) return {};
        auto result = std::move(slot);
        slot.reset();
        ++channel.next_result;
        return result;
    }
    void finishResult(int camera) {
        std::lock_guard<std::mutex> lock(mutex_);
        --channels_[camera].outstanding;
        changed_.notify_all();
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
        for (auto& channel : channels_) {
            channel.waiting.reset();
            channel.results = {};
            channel.crops.clear();
        }
        changed_.notify_all();
    }
    Stats stats(int camera) {
        std::lock_guard<std::mutex> lock(mutex_);
        return channels_[camera].stats;
    }

private:
    struct Channel {
        std::optional<DetectionJob> waiting;
        std::array<std::optional<Result>, 2> results;
        std::deque<Crop> crops;
        std::map<int, double> last_sample;
        uint64_t next_dispatch = 0, next_result = 0;
        unsigned outstanding = 0;
        bool input_finished = false;
        Stats stats;
    };
    bool handles(int core, int camera) const { return shared_ || core == camera; }
    bool detectionFinished(int core) const {
        for (int camera = 0; camera < 2; ++camera)
            if (handles(core, camera) && (!channels_[camera].input_finished || channels_[camera].waiting)) return false;
        return true;
    }
    bool wantsCropLocked(int camera, int local_id, double timestamp) const {
        if (cancelled_ || crops_finished_ || (active_crop_ && *active_crop_ == std::pair{camera, local_id})) return false;
        const auto& channel = channels_[camera];
        const auto last = channel.last_sample.find(local_id);
        if (last != channel.last_sample.end() && timestamp - last->second < reid::sample_interval_ms) return false;
        return std::none_of(channel.crops.begin(), channel.crops.end(), [=](const auto& c) {
            return c.observation.local_id == local_id;
        });
    }
    std::optional<Job> takeLocked(int core, double now) {
        int detection = -1;
        bool old_detection = false;
        for (int i = 0; i < 2; ++i) {
            const int camera = (next_detection_ + i) % 2;
            const auto& channel = channels_[camera];
            if (!handles(core, camera) || !channel.waiting || channel.outstanding == channel.results.size()) continue;
            if (detection < 0) detection = camera;
            old_detection |= now - channel.waiting->queued_ms >= 33;
        }
        // 只有 Core 2 会取裁剪。33 ms 门槛只检查此刻有空闲名额的检测帧。
        if (core == 2 && reid_) {
            for (int i = 0; i < 2; ++i) {
                const int camera = (next_crop_ + i) % 2;
                auto& channel = channels_[camera];
                while (!channel.crops.empty() && now - channel.crops.front().observation.timestamp_ms > reid::max_sample_age_ms) {
                    channel.crops.pop_front();
                    ++channel.stats.crop_expired;
                }
                if (old_detection || now < next_crop_ms_ || channel.crops.empty()) continue;
                auto crop = std::move(channel.crops.front());
                channel.crops.pop_front();
                for (auto it = channel.last_sample.begin(); it != channel.last_sample.end();) {
                    if (now - it->second > reid::match_window_ms) it = channel.last_sample.erase(it);
                    else ++it;
                }
                channel.last_sample[crop.observation.local_id] = crop.observation.timestamp_ms;
                active_crop_ = {camera, crop.observation.local_id};
                next_crop_ = (camera + 1) % 2;
                // 两路裁剪共用一个 OSNet 派发间隔。
                next_crop_ms_ = now + reid::batch_ms;
                return Job(std::move(crop));
            }
        }
        if (detection < 0) return {};
        auto& channel = channels_[detection];
        auto job = std::move(*channel.waiting);
        channel.waiting.reset();
        job.order = channel.next_dispatch++;
        ++channel.outstanding;
        next_detection_ = (detection + 1) % 2;
        return Job(std::move(job));
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<Channel, 2> channels_;
    std::optional<std::pair<int, int>> active_crop_;
    int next_detection_ = 0, next_crop_ = 0;
    double next_crop_ms_ = 0;
    bool shared_, reid_, cancelled_ = false, crops_finished_ = false;
};
}  // namespace yolo::live
