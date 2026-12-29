#pragma once

#include "image/decoded_frame.h"
#include "npu/dual_schedule_options.h"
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
        reid::CropLease pending{};
    };
    struct DetectionJob { Frame frame; int camera; uint64_t order; double queued_ms; };
    using Job = std::variant<DetectionJob, Crop>;
    struct Stats { uint64_t replaced = 0, crop_replaced = 0, crop_expired = 0; };
    struct Snapshot {
        Stats stats;
        size_t waiting, outstanding, crops;
        size_t crop_capacity = 0;
    };

    DualScheduler(bool shared, bool reid, unsigned osnet_interval_ms = default_osnet_interval_ms,
                  unsigned osnet_queue_depth = default_osnet_queue_depth)
        : osnet_interval_ms_(checkedOsnetIntervalMs(osnet_interval_ms)),
          osnet_queue_depth_(checkedOsnetQueueDepth(osnet_queue_depth)), shared_(shared), reid_(reid) {}

    void putFrame(int camera, Frame frame, double now) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_) return;
        auto& channel = channels_[camera];
        if (channel.waiting) ++channel.stats.replaced;
        channel.waiting.emplace(DetectionJob{std::move(frame), camera, 0, now});
        // 名额占满时由 finishResult 唤醒 Worker，末帧也能在 EOF 后派发。
        if (channel.outstanding < channel.results.size()) work_ready_.notify_all();
    }
    void finishInput(int camera) {
        std::lock_guard<std::mutex> lock(mutex_);
        channels_[camera].input_finished = true;
        channels_[camera].result_ready.notify_one();
        work_ready_.notify_all();
    }
    bool wantsCrop(int camera, int local_id, double timestamp) {
        // 未提供调度时刻时，仅用本帧源时间作下界，避免混入其他时钟。
        return wantsCrop(camera, local_id, timestamp, timestamp);
    }
    bool wantsCrop(int camera, int local_id, double timestamp, double now) {
        std::lock_guard<std::mutex> lock(mutex_);
        expireCropsLocked(channels_[camera], now);
        return wantsCropLocked(camera, local_id, timestamp);
    }
    void putCrop(Crop crop) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& obs = crop.observation;
        auto& channel = channels_[obs.camera_id];
        expireCropsLocked(channel, crop.queued_ms);
        if (!wantsCropLocked(obs.camera_id, obs.local_id, obs.timestamp_ms)) return;
        if (crop.queued_ms - obs.timestamp_ms > reid::max_sample_age_ms) {
            ++channel.stats.crop_expired;
            return;
        }
        if (channel.crops.size() == osnet_queue_depth_) {
            channel.crops.pop_front();
            ++channel.stats.crop_replaced;
        }
        channel.crops.push_back(std::move(crop));
        work_ready_.notify_all();
    }
    void finishCrops() {
        std::lock_guard<std::mutex> lock(mutex_);
        crops_finished_ = true;
        work_ready_.notify_all();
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
                work_ready_.wait_for(lock, std::chrono::duration<double, std::milli>(next_crop_ms_ - now));
            else
                work_ready_.wait(lock);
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
    }
    void complete(int camera, uint64_t order, Result result) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancelled_) return;
        auto& channel = channels_[camera];
        channel.results[order % channel.results.size()].emplace(std::move(result));
        // 每路只有一个按序校正线程。后帧先完成时，等前帧入槽再唤醒它。
        if (order == channel.next_result) channel.result_ready.notify_one();
    }
    std::optional<Result> takeResult(int camera) {
        std::unique_lock<std::mutex> lock(mutex_);
        auto& channel = channels_[camera];
        auto& slot = channel.results[channel.next_result % channel.results.size()];
        channel.result_ready.wait(lock, [&] {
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
        auto& channel = channels_[camera];
        --channel.outstanding;
        if (channel.waiting) work_ready_.notify_all();
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
        for (auto& channel : channels_) {
            channel.waiting.reset();
            channel.results = {};
            channel.crops.clear();
            channel.result_ready.notify_one();
        }
        work_ready_.notify_all();
    }
    Stats stats(int camera) {
        return snapshot(camera).stats;
    }
    Snapshot snapshot(int camera) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& channel = channels_[camera];
        return {channel.stats, channel.waiting ? 1U : 0U, channel.outstanding,
                channel.crops.size(), reid_ ? osnet_queue_depth_ : 0U};
    }

private:
    struct Channel {
        std::condition_variable result_ready;
        std::optional<DetectionJob> waiting;  // 本路 YOLO 待检槽。putFrame 写入最新帧，takeLocked 移走后清空。
        std::array<std::optional<Result>, 2> results;  // 按派发序号存放已完成、待校正的结果。
        std::deque<Crop> crops;  // 本路 OSNet 裁剪队列，仅 Core 2 领取。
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
    // 每路由一个裁剪线程按源时序入队。去重和满队替换前也要清除过期项并归还批次租约。
    static void expireCropsLocked(Channel& channel, double now) {
        while (!channel.crops.empty() &&
               now - channel.crops.front().observation.timestamp_ms > reid::max_sample_age_ms) {
            channel.crops.pop_front();
            ++channel.stats.crop_expired;
        }
    }
    bool wantsCropLocked(int camera, int local_id, double timestamp) const {
        if (!reid_ || cancelled_ || crops_finished_ || (active_crop_ && *active_crop_ == std::pair{camera, local_id}))
            return false;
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
                expireCropsLocked(channel, now);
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
                // 以实际派发时刻限频。两路共享此间隔，不改变单个目标的采样间隔或特征批次。
                next_crop_ms_ = now + osnet_interval_ms_;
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
    // Worker 可领取的任务不同，独占模式按路绑定，且只有 Core 2 能取裁剪。
    std::condition_variable work_ready_;
    std::array<Channel, 2> channels_;
    std::optional<std::pair<int, int>> active_crop_;
    int next_detection_ = 0, next_crop_ = 0;
    double next_crop_ms_ = 0;
    const unsigned osnet_interval_ms_, osnet_queue_depth_;
    bool shared_, reid_, cancelled_ = false, crops_finished_ = false;
};
}  // namespace yolo::live
