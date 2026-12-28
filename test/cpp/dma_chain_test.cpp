// Observe real calls from the application to the SDKs. No driver fault injection or frame export.
#include "camera/common/live_media.h"
#include "image/dma_buffer.h"
#include "model/yolo_engine.h"
#include "../support/equivalent.h"
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdlib>
#include <iostream>
#include <linux/videodev2.h>
#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_packet.h>
#include <rknn_api.h>
#include <sys/ioctl.h>
#include <sys/stat.h>

namespace {
// Single-threaded probe. Wrapping only affects calls linked into this test executable.
struct Observation {
    int dequeued = -1, packet = -1, surface = -1;
    rga_buffer_handle_t source = 0, destination = 0;
    int cpu_reads = 0, read_ends = 0, binds = 0, uploads = 0, sync_transforms = 0;
    uint32_t upload_bytes = 0;
    rknn_tensor_mem* bound = nullptr;
} frame;
std::array<int, 4> queued{-1, -1, -1, -1};
bool observing_pixels = false;
int imports = 0, releases = 0, imported_fd = -1;
rknn_tensor_mem* imported = nullptr;

bool sameDma(int a, int b) {
    // MPP can duplicate an imported FD. Compare live dma-buf objects, not FD numbers alone.
    struct stat x{}, y{};
    return fstat(a, &x) == 0 && fstat(b, &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
}  // namespace

extern "C" {
int __real_ioctl(int, unsigned long, ...);
int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    auto* arg = va_arg(args, void*);
    va_end(args);
    const int rc = __real_ioctl(fd, request, arg);
    if (rc) return rc;
    if (request == VIDIOC_QBUF || request == VIDIOC_DQBUF) {
        const auto& buffer = *static_cast<v4l2_buffer*>(arg);
        if (buffer.index < queued.size() && buffer.memory == V4L2_MEMORY_DMABUF) {
            if (request == VIDIOC_QBUF) queued[buffer.index] = buffer.m.fd;
            else frame.dequeued = queued[buffer.index];
        }
    } else if (request == DMA_BUF_IOCTL_SYNC && observing_pixels) {
        const auto flags = static_cast<dma_buf_sync*>(arg)->flags;
        if (flags & DMA_BUF_SYNC_READ) {
            if (flags & DMA_BUF_SYNC_END) ++frame.read_ends;
            else ++frame.cpu_reads;
        }
    }
    return rc;
}
MPP_RET __real_mpp_packet_init_with_buffer(MppPacket*, MppBuffer);
MPP_RET __wrap_mpp_packet_init_with_buffer(MppPacket* packet, MppBuffer buffer) {
    frame.packet = mpp_buffer_get_fd(buffer);
    return __real_mpp_packet_init_with_buffer(packet, buffer);
}
MppBuffer __real_mpp_frame_get_buffer(MppFrame);
MppBuffer __wrap_mpp_frame_get_buffer(MppFrame output) {
    auto buffer = __real_mpp_frame_get_buffer(output);
    if (buffer) frame.surface = mpp_buffer_get_fd(buffer);
    return buffer;
}
// Observe the actual submission, including completion and the formats on both ends.
using Process = IM_STATUS(rga_buffer_t, rga_buffer_t, rga_buffer_t, im_rect, im_rect, im_rect,
                          int, int*, im_opt_t*, int);
Process submit __asm__("__real_" RGA_SYNC_SYMBOL);
Process observeSubmit __asm__("__wrap_" RGA_SYNC_SYMBOL);
IM_STATUS observeSubmit(rga_buffer_t src, rga_buffer_t dst, rga_buffer_t pat,
                        im_rect sr, im_rect dr, im_rect pr, int acquire, int* release,
                        im_opt_t* options, int usage) {
    const auto result = submit(src, dst, pat, sr, dr, pr, acquire, release, options, usage);
    if (usage == IM_SYNC && src.format == RK_FORMAT_YCbCr_420_SP && dst.format == RK_FORMAT_RGB_888 &&
        (result == IM_STATUS_SUCCESS || result == IM_STATUS_NOERROR)) {
        frame.source = src.handle;
        frame.destination = dst.handle;
        ++frame.sync_transforms;
    }
    return result;
}
rknn_tensor_mem* __real_rknn_create_mem_from_fd(rknn_context, int32_t, void*, uint32_t, int32_t);
rknn_tensor_mem* __wrap_rknn_create_mem_from_fd(rknn_context ctx, int32_t fd, void* data,
                                                uint32_t size, int32_t offset) {
    imported = __real_rknn_create_mem_from_fd(ctx, fd, data, size, offset);
    imported_fd = fd;
    ++imports;
    return imported;
}
int __real_rknn_set_io_mem(rknn_context, rknn_tensor_mem*, rknn_tensor_attr*);
int __wrap_rknn_set_io_mem(rknn_context ctx, rknn_tensor_mem* mem, rknn_tensor_attr* attr) {
    frame.bound = mem;
    ++frame.binds;
    return __real_rknn_set_io_mem(ctx, mem, attr);
}
int __real_rknn_destroy_mem(rknn_context, rknn_tensor_mem*);
int __wrap_rknn_destroy_mem(rknn_context ctx, rknn_tensor_mem* mem) {
    const bool tracked = mem == imported;
    const int result = __real_rknn_destroy_mem(ctx, mem);
    if (tracked && result == RKNN_SUCC) ++releases;
    return result;
}
int __real_rknn_inputs_set(rknn_context, uint32_t, rknn_input*);
int __wrap_rknn_inputs_set(rknn_context ctx, uint32_t count, rknn_input* inputs) {
    ++frame.uploads;
    if (count == 1) frame.upload_bytes = inputs[0].size;
    return __real_rknn_inputs_set(ctx, count, inputs);
}
}

int main(int argc, char** argv) {
    using namespace yolo;
    using namespace yolo::live;
    const bool camera = argc == 2 && std::string(argv[1]) == "--camera";
    const auto input = std::getenv(camera ? "YOLO_TEST_CAMERA" : "YOLO_TEST_MJPEG");
    if (!input || !*input) return 77;
    constexpr int frames = 24;
    try {
        const auto root = std::filesystem::path(YOLO_SOURCE_DIR);
        auto cfg = loadAppConfig((root / "config/camera_coco640.yaml").string());
        cfg.model_path = (root.parent_path() / "yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn").string();
        uint64_t bytes = 0, boxes = 0;
        {
            YoloEngine direct(cfg, RKNN_NPU_CORE_0);
            YoloEngine copy(cfg, RKNN_NPU_CORE_0, false, true);
            ImagePreprocessor preprocess(cfg, direct.inputMemoryLayout());
            MjpegDecoder decoder(cfg.inference_timeout_ms, 2);
            std::atomic<bool> stop{false};
            auto source = camera ? cameraSource(input) : replaySource(input, false);
            for (int i = 0; i < frames; ++i) {
                frame = {};
                const auto packet = source->next(stop);
                require(packet.has_value(), "need at least 24 valid MJPEG frames");
                // Exclude the JPEG header/tail checks. Start before decode, then run FD inference
                // first so a CPU read cannot hide a missing RGA-to-RKNN synchronization.
                observing_pixels = true;
                const auto decoded = decoder.decode(*packet);
                require(decoded.has_value(), "decode surface exhausted");
                if (camera) {
                    require(sameDma(frame.dequeued, frame.packet), "MPP did not import the dequeued DMA-BUF");
                    for (int fd : queued)
                        require(!sameDma(fd, frame.packet), "V4L2 requeued an in-flight packet");
                }
                const auto& nv12 = decoded->image;
                require(sameDma(frame.surface, nv12.dma->fd), "MPP output DMA-BUF changed");
                const auto tensor = preprocess.prepareNv12(nv12);
                const auto rgb = std::static_pointer_cast<DmaBuffer>(tensor.dma.allocation);
                require(frame.sync_transforms == 1 && !sameDma(nv12.dma->fd, rgb->fd) &&
                        tensor.dma.fd == rgb->fd &&
                        frame.source == nv12.dma->handle && frame.destination == rgb->handle,
                        "RGA input/output handle mismatch");
                const auto result = direct.infer(tensor, i);
                require(imports == 1 && imported && frame.binds == 1 && frame.bound == imported &&
                        imported_fd == rgb->fd, "RKNN did not bind the RGA destination");
                require(!frame.cpu_reads && !frame.read_ends && !frame.uploads,
                        "unexpected application CPU read or upload in the direct path");
                // Positive control on the very same RGA output. No other writer may reuse it yet.
                const auto baseline = copy.infer(tensor, i);
                observing_pixels = false;
                require(frame.binds == 1 && frame.cpu_reads == 1 && frame.read_ends == 1 &&
                        frame.uploads == 1 && frame.upload_bytes == 640 * 640 * 3,
                        "expected exactly one synchronized CPU upload in the control");
                test::equivalent(result, baseline);
                boxes += result.detections.size();
                bytes += frame.upload_bytes;
            }
            source->stop(); // A failing VIDIOC_STREAMOFF must also fail the camera test.
        }
        require(releases == 1, "RKNN input registration survived context destruction");
        std::cout << nlohmann::json{{"source", camera ? "UVC" : "MJPEG replay"},
            {"model", "yolo26s_coco_int8"}, {"compared_frames", frames}, {"detections", boxes},
            {"rga_sync_nv12_rgb", frames}, {"rknn_fd_imports", imports}, {"rknn_fd_bindings", frames}, {"rknn_fd_releases", releases},
            {"direct_pixel_cpu_read_windows", 0}, {"direct_inputs_set_calls", 0},
            {"control_inputs_set_calls", frames}, {"control_rgb_bytes", bytes}}.dump() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "DMA chain: " << error.what() << '\n';
        return 1;
    }
}
