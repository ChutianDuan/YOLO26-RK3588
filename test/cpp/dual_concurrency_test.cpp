// Exercise the real scheduler and frame leases under contention. No SDK calls.
#include "image/reusable_slot.h"
#include "npu/dual_scheduler.h"
#include <array>
#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using yolo::live::nowMs;
struct Packet {
    unsigned sequence;
    std::shared_ptr<std::pair<int, unsigned>> buffer;
};
struct Result {
    uint64_t dispatch;
    Packet frame;
};
using Scheduler = yolo::live::DualScheduler<Packet, Result>;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void exercise(bool shared, bool reid, bool interrupt) {
    constexpr unsigned count = 4096;
    Scheduler scheduler(shared, reid, 20, 2);
    std::array<std::array<yolo::ReusableSlot<std::pair<int, unsigned>>, 8>, 2> pool;
    auto pending = std::make_shared<const yolo::reid::PendingCrops>();
    std::array<uint64_t, 2> corrected{}, crops{};
    std::array<unsigned, 2> last{};
    std::atomic<int> trackers{2};
    auto submit = [&](int id, unsigned sequence) {
        for (auto& slot : pool[id]) {
            auto item = slot.tryAcquire();
            if (!item) continue;
            *item = {id, sequence};
            scheduler.putFrame(id, {sequence, std::move(item)}, nowMs());
            return;
        }
        throw std::runtime_error("unbounded surface retention");
    };
    std::vector<std::future<void>> threads;
    auto launch = [&](auto task) {
        threads.push_back(std::async(std::launch::async, [&, task] {
            try {
                task();
            } catch (...) {
                scheduler.cancel();
                throw;
            }
        }));
    };
    for (int id : {0, 1}) {
        for (auto& slot : pool[id]) slot.initialize();
        submit(id, 0);
        submit(id, 1);  // force one replacement before any worker starts
    }
    for (int core = 0; core < (shared || reid ? 3 : 2); ++core) launch([&, core] {
        while (auto job = scheduler.take(core)) {
            if (auto* detection = std::get_if<Scheduler::DetectionJob>(&*job)) {
                const int id = detection->camera;
                require(shared || core == id, "dedicated worker crossed input channels");
                if (detection->order % 2 == 0) std::this_thread::yield();
                scheduler.complete(id, detection->order, {detection->order, std::move(detection->frame)});
            } else {
                const auto& crop = std::get<Scheduler::Crop>(*job);
                require(reid && core == 2 && crop.pending == pending, "misrouted or unleased crop");
                ++crops[crop.observation.camera_id];
                scheduler.finishCrop();
            }
        }
    });
    for (int id : {0, 1}) {
        launch([&, id] {
            while (auto result = scheduler.takeResult(id)) {
                const auto& frame = result->frame;
                require(result->dispatch == corrected[id]++ && frame.sequence > last[id], "correction order");
                require(*frame.buffer == std::pair{id, frame.sequence}, "surface reused before correction");
                last[id] = frame.sequence;
                if (reid) {
                    const double now = nowMs();
                    const int seq = static_cast<int>(frame.sequence);
                    scheduler.putCrop({{id, seq, frame.sequence, seq, now, 0, {}}, {}, now, pending});
                }
                scheduler.finishResult(id);
                if (interrupt && id == 0 && frame.sequence >= count / 2) scheduler.cancel();
            }
            if (--trackers == 0) scheduler.finishCrops();
        });
        launch([&, id] {
            for (unsigned seq = 2; seq < count; ++seq) {
                submit(id, seq);
                if (seq % 8 == 0) std::this_thread::yield();
                const auto state = scheduler.snapshot(id);
                require(state.outstanding <= 2 && state.waiting <= 1 && state.crops <= 2, "queue overflow");
            }
            scheduler.finishInput(id);
        });
    }
    for (auto& thread : threads) thread.get();
    require(pending.use_count() == 1, "retained crop lease");
    for (int id : {0, 1}) {
        for (auto& slot : pool[id]) require(slot.available(), "retained frame lease");
        const auto state = scheduler.snapshot(id);
        require(!state.waiting && !state.crops, "undrained queue");
        if (interrupt) continue;
        require(!state.outstanding && last[id] == count - 1 && state.stats.replaced &&
                corrected[id] + state.stats.replaced == count, "lost frame on normal drain");
        require(!reid || crops[id] + state.stats.crop_replaced + state.stats.crop_expired == corrected[id],
                "lost crop on normal drain");
    }
}
}  // namespace

int main() {
    try {
        for (bool shared : {false, true})
            for (bool reid : {false, true})
                for (bool cancel : {false, true}) exercise(shared, reid, cancel);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
