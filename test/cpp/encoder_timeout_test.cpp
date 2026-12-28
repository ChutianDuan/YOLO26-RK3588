#include "camera/single/stream_output.h"
#include "image/dma_buffer.h"
#include <iostream>
#include <string_view>
#include <rk_mpi.h>
#include <mpp_frame.h>
#include <mpp_meta.h>
#include <mpp_task.h>
using namespace yolo::live;
namespace {
MppApi api_copy{};
MppApi* real_api = nullptr;
MppCtx recorded = nullptr;
int resets = 0, destroys = 0;
bool fail_reset = false;
enum class Failure { Configure, Output, BeforeSubmit, AfterSubmit, Reset };
Failure failure = Failure::Output;
int submissions = 0, returned_inputs = 0;
MPP_RET timeout(MppCtx, MppPacket*) { return MPP_ERR_TIMEOUT; }
MPP_RET configure(MppCtx ctx, MpiCmd cmd, MppParam param) {
    return failure == Failure::Configure ? MPP_ERR_VALUE : real_api->control(ctx, cmd, param);
}
MPP_RET reset(MppCtx ctx) {
    ++resets;
    return fail_reset ? MPP_NOK : real_api->reset(ctx);
}
void require(bool ok, const char* text) {
    if (!ok)
        throw std::runtime_error(text);
}
MPP_RET dequeue(MppCtx ctx, MppPortType port, MppTask* task) {
    const auto rc = real_api->dequeue(ctx, port, task);
    if (rc == MPP_OK && port == MPP_PORT_INPUT && *task)
        ++returned_inputs;
    return rc;
}
MPP_RET submit(MppCtx ctx, MppFrame frame) {
    ++submissions;
    if (failure == Failure::Output || failure == Failure::Reset)
        return real_api->encode_put_frame(ctx, frame);
    if (failure == Failure::BeforeSubmit)
        return MPP_ERR_TIMEOUT;
    // Use the same synchronous MPP task port as encode_put_frame. Simulate
    // expiration just before it dequeues the completed input task.
    MppTask task = nullptr;
    MppPacket packet = nullptr;
    constexpr auto wait = static_cast<MppPollType>(1000);
    if (real_api->poll(ctx, MPP_PORT_INPUT, wait) != MPP_OK ||
        real_api->dequeue(ctx, MPP_PORT_INPUT, &task) != MPP_OK || !task ||
        mpp_meta_get_packet(mpp_frame_get_meta(frame), KEY_OUTPUT_PACKET, &packet) != MPP_OK ||
        mpp_task_meta_set_frame(task, KEY_INPUT_FRAME, frame) != MPP_OK ||
        mpp_task_meta_set_packet(task, KEY_OUTPUT_PACKET, packet) != MPP_OK ||
        real_api->enqueue(ctx, MPP_PORT_INPUT, task) != MPP_OK ||
        real_api->poll(ctx, MPP_PORT_INPUT, wait) != MPP_OK)
        return MPP_NOK;
    return MPP_ERR_TIMEOUT;
}
} // namespace
extern "C" MPP_RET __real_mpp_create(MppCtx*, MppApi**);
extern "C" MPP_RET __real_mpp_destroy(MppCtx);
extern "C" MPP_RET __wrap_mpp_create(MppCtx* ctx, MppApi** api) {
    auto rc = __real_mpp_create(ctx, api);
    if (rc == MPP_OK) {
        recorded = *ctx;
        real_api = *api;
        api_copy = **api;
        api_copy.encode_get_packet = timeout;
        api_copy.control = configure;
        api_copy.reset = reset;
        api_copy.encode_put_frame = submit;
        api_copy.dequeue = dequeue;
        *api = &api_copy;
    }
    return rc;
}
extern "C" MPP_RET __wrap_mpp_destroy(MppCtx ctx) {
    ++destroys;
    return __real_mpp_destroy(ctx);
}
int main(int argc, char** argv) {
    try {
        const std::string_view option = argc == 2 ? argv[1] : "";
        require(argc <= 2 && (option.empty() || option == "--confirmed" || option == "--quarantine"),
                "expected --confirmed or --quarantine");
        failure = Failure::Configure;
        for (auto limit : {MPP_POLL_MAX + 1, static_cast<int>(MPP_POLL_MAX)}) {
            bool rejected = false;
            try {
                MppH264Encoder invalid(2000000, limit);
            } catch (const std::runtime_error& e) {
                rejected = std::string_view(e.what()).find(limit > MPP_POLL_MAX ? "invalid encoder" :
                                                            "encoder input timeout") != std::string_view::npos;
            }
            require(rejected && !resets && destroys == (limit == MPP_POLL_MAX ? 1 : 0),
                    "timeout range or pre-init cleanup incorrect");
        }
        for (auto mode : {Failure::BeforeSubmit, Failure::AfterSubmit, Failure::Output, Failure::Reset}) {
            const bool quarantine = mode == Failure::Reset;
            if ((quarantine && option == "--confirmed") || (!quarantine && option == "--quarantine"))
                continue;
            failure = mode;
            submissions = returned_inputs = 0;
            EncodeFramePool pool;
            auto encoder = std::make_unique<MppH264Encoder>();
            auto image = pool.acquire();
            bool threw = false;
            try {
                encoder->encode(StreamFrame{*image, {1, 1000, 0, 0, "test"}});
            } catch (const std::exception&) {
                threw = true;
            }
            require(threw, "timeout not propagated");
            image.reset();
            auto a = pool.acquire(), b = pool.acquire();
            require(a && b && !pool.acquire(), "in-flight input reused before encoder reset");
            bool retry_rejected = false;
            try {
                encoder->encode(StreamFrame{*a, {2, 1033, 0, 0, "test"}});
            } catch (const std::exception& e) {
                retry_rejected =
                    std::string_view(e.what()).find("encoder unusable") != std::string_view::npos;
            }
            require(retry_rejected && submissions == 1 && !pool.acquire(),
                    "retry submitted a frame or discarded the unconfirmed input lease");
            const int old_reset = resets, old_destroy = destroys;
            fail_reset = quarantine;
            encoder.reset();
            require(resets == old_reset + 1, "reset not attempted");
            require(returned_inputs == (mode == Failure::AfterSubmit ? 1 : 0), "wrong returned input count");
            if (quarantine) {
                require(destroys == old_destroy && !pool.acquire(), "uncertain DMA slot not quarantined");
                // Test-only cleanup of the real device. The intentionally retained
                // Impl/leases remain quarantined until this short-lived test exits.
                fail_reset = false;
                require(real_api->reset(recorded) == MPP_OK, "real reset failed");
                require(__real_mpp_destroy(recorded) == MPP_OK, "real destroy failed");
                bool rejected = false;
                try {
                    MppH264Encoder next;
                } catch (const std::runtime_error& e) {
                    rejected = std::string_view(e.what()).find("encoder quarantined") != std::string_view::npos;
                }
                require(rejected, "reopening an encoder could accumulate unconfirmed DMA leases");
            } else {
                require(destroys == old_destroy + 1 && pool.acquire().has_value(),
                        "confirmed cleanup did not release input");
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
