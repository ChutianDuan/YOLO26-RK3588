#include "camera/common/live_media.h"
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <mpp_frame.h>
#include <rk_mpi.h>

namespace {
MppApi original{}, injected{};
enum class Fault { none, no_output, wrong_pts } fault;
int reset_count = 0;

MPP_RET receive(MppCtx ctx, MppFrame* output) {
    const auto rc = original.decode_get_frame(ctx, output);
    if (rc != MPP_OK || !*output) return rc;
    // The real decoder has finished. Inject only the API result, never a real DMA timeout.
    if (fault == Fault::wrong_pts) mpp_frame_set_pts(*output, mpp_frame_get_pts(*output) + 1);
    if (fault == Fault::no_output) *output = nullptr;
    return rc;
}
MPP_RET reset(MppCtx ctx) {
    ++reset_count;
    return original.reset(ctx);
}
}  // namespace

extern "C" MPP_RET __real_mpp_create(MppCtx*, MppApi**);
extern "C" MPP_RET __wrap_mpp_create(MppCtx* ctx, MppApi** api) {
    const auto result = __real_mpp_create(ctx, api);
    if (result == MPP_OK) {
        original = injected = **api;
        injected.reset = reset;
        injected.decode_get_frame = receive;
        *api = &injected;
    }
    return result;
}

int main() {
    const auto file = std::getenv("YOLO_TEST_MJPEG");
    if (!file || !*file) {
        std::cout << "set YOLO_TEST_MJPEG to an 800x600 replay manifest\n";
        return 77;
    }
    using namespace yolo::live;
    try {
        std::atomic<bool> cancelled{false};
        auto input = replaySource(file, false);
        auto packet = input->next(cancelled);
        if (!packet) throw std::runtime_error("no replay packet");
        for (auto scenario : {Fault::wrong_pts, Fault::no_output, Fault::none}) {
            MjpegDecoder decoder;
            fault = scenario;
            const int previous = reset_count;
            bool rejected = false;
            try {
                if (!decoder.decode(*packet)) throw std::runtime_error("no free surface");
            } catch (const std::runtime_error& e) {
                std::cerr << e.what() << '\n';
                rejected = true;
            }
            if (rejected != (fault != Fault::none) || reset_count != previous + int(rejected))
                throw std::runtime_error("unconfirmed completion must reset before returning a lease");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
