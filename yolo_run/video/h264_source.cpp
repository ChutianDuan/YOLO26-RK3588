#include "video/h264_source.h"
#include "image/dma_buffer.h"
#include "image/reusable_slot.h"

extern "C" {
#include <libavcodec/bsf.h>
#include <libavcodec/defs.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/mem.h>
}
#include <mpp_frame.h>
#include <mpp_packet.h>
#include <rk_mpi.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace yolo::multi {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int max_packet = 10 * 1024 * 1024;  // 当前 MPP H.264 parser 的 MAX_STREM_IN_SIZE
constexpr auto heap = "/dev/dma_heap/system-uncached";

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("MPP AVC1: " + message + " (try --decoder opencv)");
}
void checkAv(int rc, const char* op) {
    if (rc >= 0) return;
    char reason[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(rc, reason, sizeof(reason));
    fail(std::string(op) + ": " + reason);
}
void checkMpp(MPP_RET rc, const char* op) {
    if (rc != MPP_OK) fail(std::string(op) + ": " + std::to_string(rc));
}

// 只接受刚性直角旋转，允许 MOV 的原点平移或省略平移。RGA 常量按顺时针命名。
int displayRotation(const AVCodecParameters& p) {
    const auto* data = av_packet_side_data_get(p.coded_side_data, p.nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
    if (!data) return 0;
    int32_t m[9];
    if (!data->data || data->size != sizeof(m)) fail("invalid display matrix");
    std::memcpy(m, data->data, sizeof(m));
    constexpr int unit = 1 << 16;
    const int a = m[0], b = m[1];
    const bool straight = !b && (a == unit || a == -unit);
    const bool swapped = !a && (b == unit || b == -unit);
    if ((!straight && !swapped) || m[2] || m[5] || m[8] != (1 << 30) || m[3] != -b || m[4] != a)
        fail("mirrored, scaled or non-orthogonal display matrix");
    const int x = a < 0 ? p.width : b > 0 ? p.height : 0;
    const int y = b < 0 ? p.width : a < 0 ? p.height : 0;
    if ((m[6] || m[7]) && (m[6] != x * unit || m[7] != y * unit)) fail("unsupported display offset");
    if (swapped) return b < 0 ? IM_HAL_TRANSFORM_ROT_270 : IM_HAL_TRANSFORM_ROT_90;
    return a < 0 ? IM_HAL_TRANSFORM_ROT_180 : 0;
}

// 通过已验证的同一个文件描述符读、定位。FFmpeg 不解析用户传入的 URL，
// 也不能经 MOV 的外部数据引用或嵌套容器另开资源。
struct Movie {
    int fd = -1;
    int64_t length = 0;
    AVIOContext* io = nullptr;
    AVFormatContext* format = nullptr;
    AVBSFContext* filter = nullptr;
    AVPacket* packet = nullptr;
    AVStream* video = nullptr;
    bool drained = false;

    // libavformat may call the custom AVIO several times during a single probe or read.
    // Bind the caller's flags only for the synchronous operation, including exception paths.
    struct Read {
        Movie& movie;
        const volatile sig_atomic_t* signal;
        const std::atomic<bool>* stop;
        const Clock::time_point deadline = Clock::now() + std::chrono::seconds(5);
        Read(Movie& source, const volatile sig_atomic_t* startup, const std::atomic<bool>* cancel)
            : movie(source), signal(startup), stop(cancel) { movie.active = this; }
        Read(const Read&) = delete;
        Read& operator=(const Read&) = delete;
        ~Read() { movie.active = nullptr; }
        bool cancelled() const noexcept { return (signal && *signal) || (stop && stop->load()); }
        void check() const {
            StartupCancelled::check(signal);
            if (Clock::now() >= deadline) fail("decoder stalled or video I/O timed out");
        }
    };
    const Read* active = nullptr;
    static int interrupt(void* opaque) noexcept {
        const auto* read = static_cast<Movie*>(opaque)->active;
        return read && (read->cancelled() || Clock::now() >= read->deadline);
    }

    ~Movie() {
        av_packet_free(&packet);
        av_bsf_free(&filter);
        avformat_close_input(&format);
        if (io) {
            av_freep(&io->buffer);
            avio_context_free(&io);
        }
        if (fd >= 0) close(fd);
    }
    static int readLocal(void* opaque, uint8_t* dst, int bytes) {
        auto& file = *static_cast<Movie*>(opaque);
        ssize_t n;
        do {
            if (interrupt(opaque)) return AVERROR_EXIT;
            n = read(file.fd, dst, bytes);
        } while (n < 0 && errno == EINTR);
        return n > 0 ? static_cast<int>(n) : n == 0 ? AVERROR_EOF : AVERROR(errno);
    }
    static int64_t seekLocal(void* opaque, int64_t offset, int whence) {
        auto& file = *static_cast<Movie*>(opaque);
        if (interrupt(opaque)) return AVERROR_EXIT;
        whence &= ~AVSEEK_FORCE;
        if (whence == AVSEEK_SIZE) return file.length;
        const auto pos = lseek(file.fd, offset, whence);
        return pos < 0 ? AVERROR(errno) : pos;
    }
    void openFile(const std::filesystem::path& path, const Read& operation) {
        operation.check();
        const auto* mov = av_find_input_format("mov");
        const auto* bsf = av_bsf_get_by_name("h264_mp4toannexb");
        if (!mov || !bsf) fail("FFmpeg MOV demuxer or AVC filter unavailable");
        if (path.native().find('\0') != std::string::npos || !std::filesystem::is_regular_file(path))
            fail("input must be a local regular file");
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
            fail("cannot open local video " + path.string());
        length = st.st_size;
        constexpr int capacity = 64 * 1024;
        auto* buffer = static_cast<uint8_t*>(av_malloc(capacity));
        if (!buffer) throw std::bad_alloc();
        io = avio_alloc_context(buffer, capacity, 0, this, readLocal, nullptr, seekLocal);
        if (!io) { av_free(buffer); throw std::bad_alloc(); }
        format = avformat_alloc_context();
        if (!format) throw std::bad_alloc();
        format->pb = io;
        format->flags |= AVFMT_FLAG_CUSTOM_IO;
        format->interrupt_callback = {interrupt, this};
        format->io_open = [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) {
            return AVERROR(EPERM);
        };
        const int opened = avformat_open_input(&format, nullptr, mov, nullptr);
        operation.check();
        checkAv(opened, "open MOV/MP4");
        for (unsigned i = 0; i < format->nb_streams; ++i) {
            auto* stream = format->streams[i];
            const auto& p = *stream->codecpar;
            if (p.codec_type != AVMEDIA_TYPE_VIDEO) { stream->discard = AVDISCARD_ALL; continue; }
            if (video || (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) || p.codec_id != AV_CODEC_ID_H264 ||
                p.codec_tag != MKTAG('a', 'v', 'c', '1') || p.extradata_size < 7 || !p.extradata || p.extradata[0] != 1)
                fail("expected one AVC1 video track with AVC configuration");
            video = stream;
        }
        if (!video) fail("no AVC1 video track");
        const int probed = avformat_find_stream_info(format, nullptr);
        operation.check();
        checkAv(probed, "read stream information");
        checkAv(av_bsf_alloc(bsf, &filter), "create AVC filter");
        checkAv(avcodec_parameters_copy(filter->par_in, video->codecpar), "copy AVC parameters");
        filter->time_base_in = video->time_base;
        checkAv(av_bsf_init(filter), "initialize AVC filter");
        packet = av_packet_alloc();
        if (!packet) throw std::bad_alloc();
    }

    // MP4 每个视频样本为一份完整访问单元。送入成功后 BSF 接管 packet 引用并清空它。
    bool readUnit(const Read& operation) {
        while (!operation.cancelled()) {
            operation.check();
            int rc = av_bsf_receive_packet(filter, packet);
            if (rc == AVERROR_EOF) return false;
            if (rc != AVERROR(EAGAIN)) {
                checkAv(rc, "convert AVC to Annex B");
                if (!packet->data || packet->size < 4 || packet->size > max_packet) fail("invalid AVC access unit");
                return true;
            }
            if (drained) fail("AVC filter stalled at EOF");
            rc = av_read_frame(format, packet);
            if (operation.cancelled()) return false;
            operation.check();
            if (rc == AVERROR_EOF) {
                if (io->error != AVERROR_EOF) checkAv(io->error, "read video file");
                drained = true;
                checkAv(av_bsf_send_packet(filter, nullptr), "flush AVC filter");
                continue;
            }
            checkAv(rc, "demux video");
            if (packet->stream_index != video->index) { av_packet_unref(packet); continue; }
            if (packet->size <= 0 || packet->size > max_packet || (packet->flags & AV_PKT_FLAG_CORRUPT))
                fail("invalid or corrupt video sample");
            // MOV 的 edit list 可能要求解码预滚帧供后续参考，但禁止显示。
            // 目前按显示序号计时，不能丢掉参考包，也不能让它占据可见时隙。
            if (packet->flags & AV_PKT_FLAG_DISCARD)
                fail("discard-only AVC sample (edit list or preroll) is unsupported");
            if (av_packet_get_side_data(packet, AV_PKT_DATA_NEW_EXTRADATA, nullptr) ||
                av_packet_get_side_data(packet, AV_PKT_DATA_PARAM_CHANGE, nullptr) ||
                av_packet_get_side_data(packet, AV_PKT_DATA_DISPLAYMATRIX, nullptr))
                fail("video parameters changed mid-stream");
            checkAv(av_bsf_send_packet(filter, packet), "submit AVC sample");
        }
        return false;
    }
};

using Identity = std::pair<dev_t, ino_t>;
Identity dmaIdentity(int fd) {
    struct stat st{};
    if (fd < 0 || fstat(fd, &st)) fail("invalid decoded DMA-BUF descriptor");
    return {st.st_dev, st.st_ino};
}

// 无旋转时返回的 owner 还持有这个对象。最后一帧归还后才停止解码器、
// 撤销 MPP 的 EXT_DMA 借用，最后关闭 DmaBuffer 自己的 FD 和 RGA 句柄。
struct Decoder {
    MppCtx context = nullptr;
    MppApi* api = nullptr;
    MppBufferGroup group = nullptr;
    bool initialized = false;
    std::map<Identity, std::shared_ptr<DmaBuffer>> surfaces;

    ~Decoder() {
        if (initialized && api->reset(context) != MPP_OK)
            std::cerr << "MPP AVC1 reset failed, stopping decoder before releasing buffers\n";
        if ((context && mpp_destroy(context) != MPP_OK) || (group && mpp_buffer_group_put(group) != MPP_OK)) {
            std::cerr << "fatal: MPP AVC1 cleanup unconfirmed before DMA release\n";
            std::terminate();
        }
    }
    void start() {
        checkMpp(mpp_create(&context, &api), "mpp_create");
        RK_U32 off = 0;
        // 访问单元已经分包。保留 H.264 DPB 的显示顺序，不能按输入 DTS 输出。
        checkMpp(api->control(context, MPP_DEC_SET_PARSER_SPLIT_MODE, &off), "disable split parser");
        checkMpp(api->control(context, MPP_DEC_SET_ENABLE_DEINTERLACE, &off), "disable deinterlacing");
        checkMpp(mpp_init(context, MPP_CTX_DEC, MPP_VIDEO_CodingAVC), "initialize H.264 decoder");
        initialized = true;
        RK_S64 timeout = MPP_POLL_NON_BLOCK;
        checkMpp(api->control(context, MPP_SET_INPUT_TIMEOUT, &timeout), "set input nonblocking");
        checkMpp(api->control(context, MPP_SET_OUTPUT_TIMEOUT, &timeout), "set output nonblocking");
    }
    void configure(size_t bytes, const volatile sig_atomic_t* signal) {
        if (group) fail("resolution or output layout changed");
        if (!bytes || bytes > 24 * 1024 * 1024) fail("unsupported MPP surface capacity");
        checkMpp(mpp_buffer_group_get_external(&group, MPP_BUFFER_TYPE_EXT_DMA), "create external group");
        // 与 mpi_dec_test 一致的固定上限，覆盖解码参考帧、重排与下游持有的输出面。
        for (std::size_t i = 0; i < H264Source::decode_capacity; ++i) {
            StartupCancelled::check(signal);
            auto dma = std::make_shared<DmaBuffer>(bytes, heap);
            if (!surfaces.emplace(dmaIdentity(dma->fd), dma).second) fail("duplicate DMA-BUF allocation");
            MppBufferInfo info{};
            info.type = MPP_BUFFER_TYPE_EXT_DMA;
            info.index = static_cast<int>(i);
            info.size = bytes;
            info.fd = dma->fd;
            checkMpp(mpp_buffer_commit(group, &info), "commit decoder surface");
        }
        checkMpp(api->control(context, MPP_DEC_SET_EXT_BUF_GROUP, group), "bind external surfaces");
        checkMpp(api->control(context, MPP_DEC_SET_INFO_CHANGE_READY, nullptr), "acknowledge decoder layout");
    }
};
}  // namespace

struct H264Source::Impl {
    Movie movie;
    std::shared_ptr<Decoder> decoder = std::make_shared<Decoder>();
    MppPacket pending = nullptr;
    bool eos_sent = false, finished = false, full_range = false;
    uint64_t submitted = 0, received = 0;
    double rate = 0;
    cv::Size coded, display;
    int rotation = 0;
    std::array<ReusableSlot<DmaBuffer>, rotation_capacity> rotated;

    ~Impl() {
        if (pending) mpp_packet_deinit(&pending);
    }
    void initialize(const std::filesystem::path& path, const volatile sig_atomic_t* signal) {
        const Movie::Read operation(movie, signal, nullptr);
        movie.openFile(path, operation);
        const auto& stream = *movie.video;
        const auto& p = *stream.codecpar;
        if ((p.profile != AV_PROFILE_H264_BASELINE && p.profile != AV_PROFILE_H264_CONSTRAINED_BASELINE &&
             p.profile != AV_PROFILE_H264_MAIN && p.profile != AV_PROFILE_H264_HIGH) ||
            (p.format != AV_PIX_FMT_YUV420P && p.format != AV_PIX_FMT_YUVJ420P) ||
            (p.field_order != AV_FIELD_PROGRESSIVE && p.field_order != AV_FIELD_UNKNOWN))
            fail("expected progressive 8-bit H.264 4:2:0");
        for (const auto sar : {stream.sample_aspect_ratio, p.sample_aspect_ratio})
            if (sar.num && (sar.num <= 0 || sar.num != sar.den)) fail("unsupported pixel aspect ratio");
        if (p.width < 68 || p.height < 68 || p.width > 4096 || p.height > 4096 ||
            ((p.width | p.height) & 1) || p.width * p.height > 4096 * 2160)
            fail("unsupported or unaligned video dimensions");
        if ((p.color_space != AVCOL_SPC_SMPTE170M && p.color_space != AVCOL_SPC_BT470BG) ||
            (p.color_range != AVCOL_RANGE_MPEG && p.color_range != AVCOL_RANGE_JPEG) ||
            p.color_trc == AVCOL_TRC_SMPTE2084 || p.color_trc == AVCOL_TRC_ARIB_STD_B67)
            fail("expected explicit BT.601 colour matrix and TV or full range SDR");
        full_range = p.color_range == AVCOL_RANGE_JPEG;
        coded = {p.width, p.height};
        rotation = displayRotation(p);
        display = rotation == IM_HAL_TRANSFORM_ROT_90 || rotation == IM_HAL_TRANSFORM_ROT_270
            ? cv::Size(p.height, p.width) : coded;
        rate = av_q2d(stream.avg_frame_rate);
        if (!std::isfinite(rate) || rate <= 0) rate = av_q2d(stream.r_frame_rate);
        if (!std::isfinite(rate) || rate <= 0 || rate > 240) fail("invalid frame rate");
        operation.check();
        decoder->start();
        StartupCancelled::check(signal);
    }

    bool send(const Movie::Read& operation) {
        if (!pending) {
            const bool data = movie.readUnit(operation);
            if (operation.cancelled()) return false;
            auto* packet = movie.packet;
            checkMpp(mpp_packet_init(&pending, packet->data, data ? packet->size : 0), "prepare AVC packet");
            if (data) {
                mpp_packet_set_pts(pending, packet->pts);
                mpp_packet_set_dts(pending, packet->dts);
            } else {
                checkMpp(mpp_packet_set_eos(pending), "prepare decoder EOS");
            }
        }
        const bool eos = mpp_packet_get_eos(pending);
        const auto rc = decoder->api->decode_put_packet(decoder->context, pending);
        if (rc == MPP_ERR_BUFFER_FULL || rc == MPP_ERR_TIMEOUT) return false;
        checkMpp(rc, "decode_put_packet");
        // 本机 mpp_put_packet 对普通压缩输入做内部复制。背压时仍需同时持有
        // AVPacket 和借用其字节的 MppPacket，成功接收后才可以释放。
        if (mpp_packet_get_length(pending)) fail("MPP did not consume a complete access unit");
        mpp_packet_deinit(&pending);
        av_packet_unref(movie.packet);
        eos_sent = eos;
        if (!eos) ++submitted;
        return true;
    }

    Nv12FrameView orient(Nv12FrameView frame) {
        if (!rotation) return frame;
        const int ws = (display.width + 15) & ~15, hs = (display.height + 15) & ~15;
        std::shared_ptr<DmaBuffer> dest;
        for (auto& slot : rotated) {
            dest = slot.tryAcquire();
            if (dest) break;
        }
        if (!dest) fail("all six rotated surfaces are still leased");
        auto src = wrapbuffer_handle(frame.dma->handle, frame.width, frame.height, RK_FORMAT_YCbCr_420_SP,
                                     frame.width_stride, frame.height_stride);
        auto dst = wrapbuffer_handle(dest->handle, display.width, display.height, RK_FORMAT_YCbCr_420_SP, ws, hs);
        const auto layout = imcheck(src, dst, {}, {}, rotation);
        if (layout != IM_STATUS_SUCCESS && layout != IM_STATUS_NOERROR)
            fail(std::string("NV12 rotation unsupported: ") + imStrError(layout));
        im_opt_t options{};
        options.core = IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1;
        const auto rc = improcess(src, dst, {}, {}, {}, {}, -1, nullptr, &options, IM_SYNC | rotation);
        if (rc != IM_STATUS_SUCCESS && rc != IM_STATUS_NOERROR) {
            std::cerr << "fatal: NV12 rotation completion uncertain: " << imStrError(rc) << '\n';
            std::terminate();
        }
        // IM_SYNC 返回后原 MppFrame 即可归还；输出槽等最后一位读者释放后复用。
        return {dest, dest, display.width, display.height, ws, hs, full_range};
    }

    std::optional<Nv12FrameView> next(const Movie::Read& operation) {
        while (!finished && !operation.cancelled()) {
            operation.check();
            MppFrame frame = nullptr;
            const auto rc = decoder->api->decode_get_frame(decoder->context, &frame);
            if (rc != MPP_ERR_TIMEOUT) checkMpp(rc, "decode_get_frame");
            if (!frame) {
                if (!eos_sent && send(operation)) continue;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            std::shared_ptr<void> owner(frame, [hold = decoder](MppFrame f) { mpp_frame_deinit(&f); });
            if (mpp_frame_get_errinfo(frame) || mpp_frame_get_discard(frame)) fail("corrupt or discarded output");
            const bool change = mpp_frame_get_info_change(frame);
            if (mpp_frame_get_eos(frame)) {
                if (!eos_sent || change) fail("unexpected decoder EOS");
                finished = true;
            }
            const auto buffer = mpp_frame_get_buffer(frame);
            if (!change && !buffer && !finished) fail("missing output surface");
            if (!change && buffer) ++received;
            if (finished && (!received || received != submitted)) fail("incomplete AVC drain");
            if (finished && !buffer) return {};

            const int ws = mpp_frame_get_hor_stride(frame), hs = mpp_frame_get_ver_stride(frame);
            if (mpp_frame_get_fmt(frame) != MPP_FMT_YUV420SP || mpp_frame_get_mode(frame) != MPP_FRAME_FLAG_FRAME ||
                mpp_frame_get_offset_x(frame) || mpp_frame_get_offset_y(frame) ||
                int(mpp_frame_get_width(frame)) != coded.width || int(mpp_frame_get_height(frame)) != coded.height ||
                ws < coded.width || hs < coded.height || ws > 8192 || hs > 8192 || ((ws | hs) & 1))
                fail("invalid or changed progressive NV12 geometry");
            const size_t visible = size_t(ws) * hs * 3 / 2;
            if (change) {
                const auto capacity = mpp_frame_get_buf_size(frame);
                if (capacity < visible) fail("decoder capacity smaller than NV12 layout");
                decoder->configure(capacity, operation.signal);
                if (rotation) {
                    const size_t bytes = size_t((display.width + 15) & ~15) * ((display.height + 15) & ~15) * 3 / 2;
                    for (auto& slot : rotated) {
                        StartupCancelled::check(operation.signal);
                        slot.initialize(bytes, heap);
                    }
                }
                continue;
            }
            const auto range = mpp_frame_get_color_range(frame);
            const auto matrix = mpp_frame_get_colorspace(frame);
            if ((range != MPP_FRAME_RANGE_UNSPECIFIED && range != (full_range ? MPP_FRAME_RANGE_JPEG : MPP_FRAME_RANGE_MPEG)) ||
                (matrix != MPP_FRAME_SPC_UNSPECIFIED && matrix != MPP_FRAME_SPC_SMPTE170M && matrix != MPP_FRAME_SPC_BT470BG))
                fail("decoded colour matrix or range mismatch");
            const auto it = decoder->surfaces.find(dmaIdentity(mpp_buffer_get_fd(buffer)));
            if (it == decoder->surfaces.end() || mpp_buffer_get_offset(buffer) ||
                mpp_buffer_get_size(buffer) < visible || mpp_buffer_get_size(buffer) > it->second->size)
                fail("unexpected decoder DMA-BUF or stride");
            return orient({std::move(owner), it->second, coded.width, coded.height, ws, hs, full_range});
        }
        return {};
    }
};

H264Source::H264Source(const std::filesystem::path& path) : H264Source(path, nullptr) {}
H264Source::H264Source(const std::filesystem::path& path, const volatile sig_atomic_t* signal)
    : impl_(std::make_unique<Impl>()) {
    impl_->initialize(path, signal);
}
H264Source::~H264Source() = default;
double H264Source::fps() const { return impl_->rate; }
double H264Source::expectedFrames() const {
    const auto n = impl_->movie.video->nb_frames;
    return n > 0 ? static_cast<double>(n) : 0;
}
cv::Size H264Source::size() const { return impl_->display; }
std::size_t H264Source::rotationSlots() const { return impl_->rotation ? impl_->rotated.size() : 0; }
std::optional<Nv12FrameView> H264Source::next(const std::atomic<bool>& stop) {
    return impl_->next(Movie::Read(impl_->movie, nullptr, &stop));
}
std::optional<Nv12FrameView> H264Source::firstFrame(const volatile sig_atomic_t* signal) {
    auto frame = impl_->next(Movie::Read(impl_->movie, signal, nullptr));
    StartupCancelled::check(signal);
    return frame;
}

}  // namespace yolo::multi
