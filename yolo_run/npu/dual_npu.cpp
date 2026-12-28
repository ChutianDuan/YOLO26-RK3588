#include "npu/dual_npu.h"
#include "model/osnet_engine.h"
#include "model/yolo_engine.h"
#include <pthread.h>
#include <utility>

namespace yolo::live {

DualNpu::DualNpu(const AppConfig& config, const std::filesystem::path& osnet_model, bool shared,
                 bool enable_reid, unsigned osnet_interval_ms, unsigned osnet_queue_depth)
    : reid_enabled_(enable_reid), core_count_(shared || enable_reid ? 3 : 2),
      scheduler_(shared, enable_reid, osnet_interval_ms, osnet_queue_depth) {
    const int detector_count = shared ? 3 : 2;
    for (int core = 0; core < detector_count; ++core) {
        engines_[core] = std::make_unique<YoloEngine>(config, 1 << core);
        preprocessors_[core] = std::make_unique<ImagePreprocessor>(config, engines_[core]->inputMemoryLayout());
    }
    if (enable_reid) osnet_ = std::make_unique<reid::OsnetEngine>(osnet_model, config.inference_timeout_ms);
    workers_.reserve(core_count_);
}

DualNpu::~DualNpu() {
    scheduler_.cancel();
    join();
}

void DualNpu::start(Callbacks callbacks) {
    if (!workers_.empty()) throw std::logic_error("dual NPU workers already started");
    workers_left_ = core_count_;
    try {
        for (int core = 0; core < core_count_; ++core) {
            workers_.emplace_back([this, core, callbacks] {
                runWorker(core, callbacks);
                --workers_left_;
            });
        }
    } catch (...) {
        scheduler_.cancel();
        join();
        workers_left_ = 0;
        throw;
    }
}

void DualNpu::join() {
    for (auto& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
}

void DualNpu::runWorker(int core, const Callbacks& callbacks) {
    try {
        pthread_setname_np(pthread_self(), ("dual-npu" + std::to_string(core)).c_str());
        // Core 2 在同一个线程轮流执行两个独立 Context。任务执行和回调都在调度锁外。
        while (auto job = scheduler_.take(core)) {
            const double dispatched_ms = nowMs();
            if (auto* detection = std::get_if<DualFrameScheduler::DetectionJob>(&*job)) {
                auto& frame = detection->frame;
                auto input = preprocessors_[core]->prepareNv12(frame.image);
                const double prepared_ms = nowMs();
                // RGA 已读完原图。开启 ReID 时保留租约，供校正线程选择同帧裁剪。
                if (!reid_enabled_) frame.image = {};
                auto result = engines_[core]->infer(input, frame.stamp.sequence);
                const double detected_ms = nowMs();
                result.preprocess_ms = prepared_ms - dispatched_ms;
                result.queue_wait_ms = dispatched_ms - detection->queued_ms;
                frame.stamp.dispatch = detection->order;
                ++counters_[core].detections;
                callbacks.on_detection(detection->camera, frame.stamp);
                scheduler_.complete(detection->camera, detection->order,
                                    {std::move(frame), std::move(result), detected_ms, core,
                                     detection->queued_ms, dispatched_ms});
            } else {
                auto& crop = std::get<DualFrameScheduler::Crop>(*job);
                auto embedding = osnet_->infer(crop.rgb);
                const double completed_ms = nowMs();
                ++counters_[core].osnet_runs;
                callbacks.on_osnet({crop.observation, std::move(embedding), dispatched_ms - crop.queued_ms,
                                    completed_ms - dispatched_ms, completed_ms});
                scheduler_.finishCrop();
            }
        }
    } catch (const std::exception& error) {
        callbacks.on_error("core " + std::to_string(core) + ": " + error.what());
    }
}

}  // namespace yolo::live
