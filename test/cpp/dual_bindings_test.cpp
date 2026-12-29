// Audit the real two-source scheduler. The linker intercepts only calls made by this executable.
// Never hold the audit mutex during SDK execution: the three NPU workers must remain concurrent.
#include "camera/common/live_media.h"
#include "camera/dual/dual_live.h"
#include "image/dma_buffer.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_meta.h>
#include <mutex>
#include <pthread.h>
#include <rknn_api.h>
#include <set>
#include <sys/stat.h>
#include <thread>

namespace {
using Dma = std::pair<dev_t, ino_t>;
using Thread = std::thread::id;
using Json = nlohmann::json;
struct Surface {
    Thread decoder;
    int camera = -1;
    unsigned readers = 0;
    bool decoding = false, yolo_read = false;
};
struct Context {
    int mask = 0;
    Dma rgb{};
    rknn_tensor_mem* registration = nullptr;
    unsigned binds = 0, uploads = 0, runs = 0, completed = 0;
    bool released = false, destroyed = false;
};

std::mutex mutex;
std::map<rga_buffer_handle_t, Dma> handles;
std::map<Dma, Surface> surfaces;
std::map<rknn_context, Context> contexts;
std::map<int, Thread> workers;
std::set<int> running;
std::set<Thread> decoders;
std::set<Dma> inputs;
thread_local Dma prepared{};
thread_local int prepared_camera = -1;
std::array<std::array<unsigned, 3>, 2> bindings_by_camera{};
unsigned transforms = 0, bgr_reads = 0;
const char* failure = nullptr;

// Called under mutex, or after all workers have stopped. Do not unwind through a C API.
void expect(bool condition, const char* message) {
    if (!condition && !failure) failure = message;
}

Dma object(int fd) {
    struct stat info{};
    expect(fstat(fd, &info) == 0, "cannot identify DMA-BUF");
    return {info.st_dev, info.st_ino};
}

// dual_live names the two source threads before entering MjpegDecoder::decode.
// The arrival order of the first two frames is not a camera identifier.
int decoderCamera() {
    char name[16]{};
    if (pthread_getname_np(pthread_self(), name, sizeof(name)) != 0) return -1;
    if (std::strcmp(name, "dual-decode0") == 0) return 0;
    if (std::strcmp(name, "dual-decode1") == 0) return 1;
    return -1;
}

void checkSummary(const Json& summary, bool shared) {
    const unsigned detectors = shared ? 3 : 2;
    expect(summary.at("status") == "completed" && summary.at("stop_reason") == "eof", "incomplete replay");
    expect(decoders.size() == 2 && handles.empty(), "missing decoder or retained RGA handle");
    expect(running.empty() && bgr_reads, "unfinished NPU work or no crop conversion");
    for (const auto& entry : surfaces)
        expect(!entry.second.decoding && !entry.second.readers, "NV12 access left in flight");
    for (size_t camera = 0; camera < bindings_by_camera.size(); ++camera) {
        const auto& counts = bindings_by_camera[camera];
        const auto total = counts[0] + counts[1] + counts[2];
        expect(total && summary.at("channels").at(camera).at("inferred") == total,
               "camera source and inference counts differ");
        expect(shared || counts[camera] == total, "dedicated YOLO core handled another camera");
    }
    expect(contexts.size() == detectors + 1 && inputs.size() == detectors, "wrong context or RGB buffer count");
    std::set<Thread> active;
    for (const auto& item : workers) active.insert(item.second);
    expect(workers.size() == 3 && active.size() == 3, "expected three distinct workers");

    unsigned bindings = 0, features = 0;
    std::set<int> masks;
    const auto& cores = summary.at("cores");
    for (const auto& entry : contexts) {
        const auto& c = entry.second;
        expect(c.destroyed && c.runs && c.completed == c.runs, "unused, leaked or incomplete context");
        if (c.binds) {
            const int core = c.mask == 1 ? 0 : c.mask == 2 ? 1 : 2;
            expect(c.released && !c.uploads && c.binds == c.runs && masks.insert(c.mask).second &&
                   cores.at(core).at("detections") == c.binds, "YOLO input mismatch or CPU upload");
            bindings += c.binds;
        } else {
            expect(c.mask == 4 && !c.registration && c.uploads == c.runs &&
                   cores.at(2).at("osnet_runs") == c.uploads, "OSNet worker mismatch");
            features += c.uploads;
        }
    }
    expect(features > 0 && masks.size() == detectors && bindings == transforms &&
           (shared || (!masks.count(4) && cores.at(2).at("detections") == 0)), "unmatched RGA or Core 2 work");
    if (failure) throw std::runtime_error(failure);
    std::cout << Json{{"schedule", shared ? "shared" : "dedicated"},
        {"cores", cores}, {"mpp_decoder_threads", decoders.size()}, {"npu_worker_threads", active.size()},
        {"rga_sync_nv12_rgb", transforms}, {"rga_sync_nv12_bgr", bgr_reads},
        {"yolo_bindings_by_camera_core", bindings_by_camera}, {"yolo_registered_buffers", inputs.size()},
        {"yolo_fd_bindings", bindings}, {"yolo_inputs_set", 0}, {"osnet_inputs_set", features},
        {"destroyed_contexts", contexts.size()}}.dump() << '\n';
}
}  // namespace

extern "C" {
using Import = rga_buffer_handle_t(int, int);
Import importFd __asm__("__real_" RGA_IMPORT_SYMBOL);
Import observeFd __asm__("__wrap_" RGA_IMPORT_SYMBOL);
rga_buffer_handle_t observeFd(int fd, int bytes) {
    const auto handle = importFd(fd, bytes);
    std::lock_guard<std::mutex> lock(mutex);
    expect(handle && handles.emplace(handle, object(fd)).second, "duplicate RGA registration");
    return handle;
}
IM_STATUS __real_releasebuffer_handle(rga_buffer_handle_t);
IM_STATUS __wrap_releasebuffer_handle(rga_buffer_handle_t handle) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = handles.find(handle);
        expect(it != handles.end(), "unregistered RGA handle released");
        if (it != handles.end()) {
            const auto surface = surfaces.find(it->second);
            if (surface != surfaces.end())
                expect(!surface->second.decoding && !surface->second.readers, "active NV12 handle released");
            handles.erase(it);  // a concurrent import may reuse the number after the SDK releases it
        }
    }
    const auto result = __real_releasebuffer_handle(handle);
    std::lock_guard<std::mutex> lock(mutex);
    expect(result == IM_STATUS_SUCCESS || result == IM_STATUS_NOERROR, "RGA release failed");
    return result;
}
MppBuffer __real_mpp_frame_get_buffer(MppFrame);
MPP_RET __real_mpp_meta_set_frame(MppMeta, MppMetaKey, MppFrame);
MPP_RET __wrap_mpp_meta_set_frame(MppMeta meta, MppMetaKey key, MppFrame frame) {
    // Binding KEY_OUTPUT_FRAME precedes decode_put_packet. Use the real getter so
    // this lookup cannot itself be confused with checking a completed output.
    if (key == KEY_OUTPUT_FRAME) {
        auto buffer = __real_mpp_frame_get_buffer(frame);
        const int fd = buffer ? mpp_buffer_get_fd(buffer) : -1;
        thread_local const int camera = decoderCamera();
        std::lock_guard<std::mutex> lock(mutex);
        auto& surface = surfaces[object(fd)];
        const auto thread = std::this_thread::get_id();
        expect(camera >= 0 && (surface.camera < 0 || (surface.camera == camera && surface.decoder == thread)),
               "unexpected decoder or shared camera surface");
        expect(!surface.decoding && !surface.readers, "MPP reused an active NV12 surface");
        surface = {thread, camera, 0, true, false};
    }
    return __real_mpp_meta_set_frame(meta, key, frame);
}
MppBuffer __wrap_mpp_frame_get_buffer(MppFrame frame) {
    auto buffer = __real_mpp_frame_get_buffer(frame);
    const int fd = buffer ? mpp_buffer_get_fd(buffer) : -1;
    std::lock_guard<std::mutex> lock(mutex);
    auto& surface = surfaces[object(fd)];
    expect(surface.decoding && !surface.readers && surface.decoder == std::this_thread::get_id(),
           "unexpected MPP surface completion");
    surface.decoding = false;
    return buffer;
}

using Process = IM_STATUS(rga_buffer_t, rga_buffer_t, rga_buffer_t, im_rect, im_rect, im_rect,
                          int, int*, im_opt_t*, int);
Process submit __asm__("__real_" RGA_SYNC_SYMBOL);
Process observeSubmit __asm__("__wrap_" RGA_SYNC_SYMBOL);
IM_STATUS observeSubmit(rga_buffer_t src, rga_buffer_t dst, rga_buffer_t pat, im_rect sr, im_rect dr,
                        im_rect pr, int acquire, int* release, im_opt_t* opts, int usage) {
    const bool yolo = dst.format == RK_FORMAT_RGB_888;
    const bool tracked = src.format == RK_FORMAT_YCbCr_420_SP && (yolo || dst.format == RK_FORMAT_BGR_888);
    Dma rgb{};
    Surface* source = nullptr;  // entries are never erased and accessed only under mutex
    if (tracked) {
        std::lock_guard<std::mutex> lock(mutex);
        source = &surfaces[handles[src.handle]];
        expect(usage == IM_SYNC && source->camera >= 0 && !source->decoding, "RGA input is not a decoded surface");
        ++source->readers;
        if (yolo) {
            expect(!source->yolo_read && prepared == Dma{}, "repeated YOLO transform without new decode or bind");
            source->yolo_read = true;
            decoders.insert(source->decoder);
            rgb = handles[dst.handle];
            expect(rgb != Dma{} && rgb != handles[src.handle], "invalid RGB destination");
            for (const auto& item : contexts) {
                const auto& c = item.second;
                if (c.rgb == rgb) expect(!c.released && c.binds == c.completed, "RGB reuse before RKNN release");
            }
        } else {
            // Preview is disabled. Only the post-detection crop worker requests BGR.
            expect(source->yolo_read, "crop conversion no longer references a detected surface");
        }
    }
    const auto rc = submit(src, dst, pat, sr, dr, pr, acquire, release, opts, usage);
    if (source) {
        std::lock_guard<std::mutex> lock(mutex);
        expect(rc == IM_STATUS_SUCCESS || rc == IM_STATUS_NOERROR, "RGA conversion failed");
        expect(!source->decoding && source->readers, "NV12 reused while RGA was active");
        if (source->readers) --source->readers;
        if (yolo) {
            prepared = rgb;
            prepared_camera = source->camera;
            ++transforms;
        } else ++bgr_reads;
    }
    return rc;
}

int __real_rknn_set_core_mask(rknn_context, rknn_core_mask);
int __wrap_rknn_set_core_mask(rknn_context ctx, rknn_core_mask mask) {
    const auto rc = __real_rknn_set_core_mask(ctx, mask);
    std::lock_guard<std::mutex> lock(mutex);
    expect(rc == RKNN_SUCC && !contexts.count(ctx) && (mask == 1 || mask == 2 || mask == 4), "invalid RKNN mask");
    contexts[ctx].mask = mask;
    return rc;
}
rknn_tensor_mem* __real_rknn_create_mem_from_fd(rknn_context, int32_t, void*, uint32_t, int32_t);
rknn_tensor_mem* __wrap_rknn_create_mem_from_fd(rknn_context ctx, int32_t fd, void* data,
                                               uint32_t size, int32_t offset) {
    auto* result = __real_rknn_create_mem_from_fd(ctx, fd, data, size, offset);
    std::lock_guard<std::mutex> lock(mutex);
    auto& c = contexts[ctx];
    c.rgb = object(fd);
    expect(result && !c.registration && !offset && inputs.insert(c.rgb).second, "repeated or shared input registration");
    c.registration = result;
    return result;
}
int __real_rknn_set_io_mem(rknn_context, rknn_tensor_mem*, rknn_tensor_attr*);
int __wrap_rknn_set_io_mem(rknn_context ctx, rknn_tensor_mem* mem, rknn_tensor_attr* attr) {
    const int rc = __real_rknn_set_io_mem(ctx, mem, attr);
    std::lock_guard<std::mutex> lock(mutex);
    auto& c = contexts[ctx];
    expect(rc == RKNN_SUCC && attr && prepared != Dma{} && c.rgb == prepared && mem == c.registration &&
           !c.released && attr->index == 0, "RGA destination and RKNN input differ");
    if (prepared_camera >= 0 && prepared_camera <= 1)
        ++bindings_by_camera[prepared_camera][c.mask == 1 ? 0 : c.mask == 2 ? 1 : 2];
    else expect(false, "missing camera for YOLO input");
    prepared = {};
    prepared_camera = -1;
    ++c.binds;
    return rc;
}
int __real_rknn_inputs_set(rknn_context, uint32_t, rknn_input*);
int __wrap_rknn_inputs_set(rknn_context ctx, uint32_t n, rknn_input* data) {
    const int rc = __real_rknn_inputs_set(ctx, n, data);
    std::lock_guard<std::mutex> lock(mutex);
    expect(rc == RKNN_SUCC && n == 1 && data && data->size == 128 * 256 * 3, "only OSNet may upload RGB");
    ++contexts[ctx].uploads;
    return rc;
}
int __real_rknn_run(rknn_context, rknn_run_extend*);
int __wrap_rknn_run(rknn_context ctx, rknn_run_extend* options) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto& c = contexts[ctx];
        const auto thread = std::this_thread::get_id();
        expect(workers.emplace(c.mask, thread).first->second == thread, "contexts on a core used different workers");
        expect(running.insert(c.mask).second, "overlapping runs across contexts on one core");
        expect(!c.destroyed && c.completed == c.runs && c.binds + c.uploads == c.runs + 1,
               "overlapping runs or missing input");
        ++c.runs;
    }
    return __real_rknn_run(ctx, options);
}
int __real_rknn_outputs_release(rknn_context, uint32_t, rknn_output*);
int __wrap_rknn_outputs_release(rknn_context ctx, uint32_t n, rknn_output* output) {
    // 本探针固定使用 COCO640 INT8。释放前核实真实取回类型，不依赖模型输出顺序。
    bool boxes = false, scores = false;
    for (uint32_t i = 0; output && i < n; ++i) {
        const auto& out = output[i];
        if (!out.is_prealloc || !out.buf) continue;
        boxes |= out.want_float && out.size == 4 * 8400 * sizeof(float);
        scores |= !out.want_float && out.size == 80 * 8400 * sizeof(int8_t);
    }
    const int rc = __real_rknn_outputs_release(ctx, n, output);
    std::lock_guard<std::mutex> lock(mutex);
    auto& c = contexts[ctx];
    if (c.binds) expect(n == 2 && boxes && scores, "expected preallocated FP32 boxes and INT8 scores");
    expect(rc == RKNN_SUCC && c.completed + 1 == c.runs, "invalid output release");
    expect(running.erase(c.mask) == 1, "output release without a matching core task");
    ++c.completed;
    return rc;
}
int __real_rknn_destroy_mem(rknn_context, rknn_tensor_mem*);
int __wrap_rknn_destroy_mem(rknn_context ctx, rknn_tensor_mem* mem) {
    const int rc = __real_rknn_destroy_mem(ctx, mem);
    std::lock_guard<std::mutex> lock(mutex);
    auto& c = contexts[ctx];
    expect(rc == RKNN_SUCC && mem == c.registration && !c.released && c.completed == c.binds,
           "early or repeated RKNN input release");
    c.released = true;
    return rc;
}
int __real_rknn_destroy(rknn_context);
int __wrap_rknn_destroy(rknn_context ctx) {
    const int rc = __real_rknn_destroy(ctx);
    std::lock_guard<std::mutex> lock(mutex);
    auto& c = contexts[ctx];
    expect(rc == RKNN_SUCC && !c.destroyed && (!c.registration || c.released), "invalid context destruction");
    c.destroyed = true;
    return rc;
}
}

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    if (argc != 2 || (std::string(argv[1]) != "shared" && std::string(argv[1]) != "dedicated")) return 2;
    const char* input = std::getenv("YOLO_TEST_HANDOFF");
    if (!input || !*input) return 77;
    char temporary[] = "/tmp/yolo-dual-bindings-XXXXXX";
    if (!mkdtemp(temporary)) return 1;
    int code = 1;
    try {
        const fs::path root(YOLO_SOURCE_DIR), models = root.parent_path() / "yolo_model_rknn";
        auto cfg = yolo::loadAppConfig((root / "config/camera_coco640.yaml").string());
        cfg.model_path = (models / "yolo26s_coco/yolo26s_coco_int8.rknn").string();
        yolo::live::DualLiveOptions options;
        options.shared = std::string(argv[1]) == "shared";
        options.replay = true;
        options.inputs = {fs::path(input) / "a/manifest.jsonl", fs::path(input) / "b/manifest.jsonl"};
        options.osnet_model = models / "osnet_x0_25/osnet_x0_25_fp16.rknn";
        options.output_dir = fs::path(temporary) / "audit";
        const auto summary = yolo::live::runDualLive(cfg, options, nullptr);
        checkSummary(summary, options.shared);
        code = 0;
    } catch (const std::exception& error) {
        std::cerr << "dual bindings: " << error.what() << '\n';
    }
    std::error_code ec;
    fs::remove_all(temporary, ec);
    return ec ? 1 : code;
}
