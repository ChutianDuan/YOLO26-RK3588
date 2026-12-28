#include "camera/common/live_media.h"
#include "camera/common/v4l2_sequence.h"
#include "metrics/source_stats.h"
#include "image/dma_buffer.h"
#include "image/mpp_dma_buffer.h"
#include "metrics/trace.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <linux/videodev2.h>
#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_meta.h>
#include <mpp_packet.h>
#include <opencv2/imgproc.hpp>
#include <poll.h>
#include <rk_mpi.h>
#include <mpp_task.h>
#include <sys/ioctl.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace yolo::live {
using Json = nlohmann::json;
namespace {
void check(MPP_RET rc, const char* operation) {
    if (rc != MPP_OK) throw std::runtime_error(std::string(operation) + ": " + std::to_string(rc));
}
void rgaCheck(IM_STATUS rc, const char* operation) {
    if (rc != IM_STATUS_SUCCESS && rc != IM_STATUS_NOERROR)
        throw std::runtime_error(std::string(operation) + ": " + imStrError(rc));
}
int call(int fd, unsigned long request, void* arg) {
    int rc; do { rc = ioctl(fd, request, arg); } while (rc < 0 && errno == EINTR); return rc;
}
void io(int fd, unsigned long request, void* arg, const char* operation) {
    if (call(fd, request, arg) < 0) throw std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}
// 解码输出池的一个槽：allocation、MPP 导入和输出帧包装一起存活。
// 外部 Nv12FrameView::owner 持有整个 Surface，才能阻止下一次解码覆盖它。
struct Surface {
    std::shared_ptr<DmaBuffer> dma;
    MppDmaBuffer buffer;
    MppFrame frame = nullptr;
    // 按官方示例预留每对齐像素 4 字节；这是容量预留，实际格式仍是 NV12。
    // 真正的可见尺寸、水平/垂直 stride 在每次 MPP 返回后单独检查。
    Surface()
        : dma(std::make_shared<DmaBuffer>(800U * 608U * 4, "/dev/dma_heap/system-uncached")),
          buffer(dma) {
        check(mpp_frame_init(&frame), "mpp_frame_init");
        mpp_frame_set_buffer(frame, buffer.get());
    }
    // 先清理 MPP 包装，再由成员 shared_ptr 归还底层分配；不能手动提前 close FD。
    ~Surface() {
        if (frame) mpp_frame_deinit(&frame);
        // 成员逆序析构：buffer 撤销 MPP 注册，最后 dma 释放分配引用。
    }
};
Stamp parseStamp(const Json& j) {
    const auto& seq = j.at("sequence");
    if (!seq.is_number_integer() || (seq.is_number_unsigned() && seq.get<uint64_t>() >
        uint64_t(std::numeric_limits<int64_t>::max())) || !j.at("timestamp_ms").is_number())
        throw std::runtime_error("fixture requires an integer sequence and a numeric timestamp_ms");
    Stamp s;
    s.sequence = j.at("sequence"); s.timestamp_ms = j.at("timestamp_ms");
    s.raw_timestamp_ms = j.value("raw_timestamp_ms", s.timestamp_ms);
    s.flags = j.value("timestamp_flags", 0U); s.clock = j.value("timestamp_clock", "fixture"); return s;
}
}
struct PacketStorage {
    uint32_t index = 0;
    std::shared_ptr<DmaBuffer> dma;
    MppDmaBuffer buffer;
    // 末尾额外保留 256 字节并逐包清零；MppPacket 有效长度仍由 bytes 字段限定。
    PacketStorage(size_t capacity, uint32_t slot)
        : index(slot), dma(std::make_shared<DmaBuffer>(capacity + 256, "/dev/dma_heap/system-uncached")),
          buffer(dma) {}
    // buffer 先于 dma 析构；压缩包的最后一份租约归还时槽才可重新取得。
};

bool hasMjpegLayout(const unsigned char* data, size_t bytes) {
    if (!data || bytes < 8 || data[0] != 0xff || data[1] != 0xd8) return false;
    // UVC 包允许 EOI 后的 00 / FF 对齐字节。不要把包尾预留的 256 字节计入检查。
    while (bytes > 2 && (data[bytes - 1] == 0 || data[bytes - 1] == 0xff)) --bytes;
    if (bytes < 8 || data[bytes - 2] != 0xff || data[bytes - 1] != 0xd9) return false;
    const size_t end = bytes - 2;
    const auto word = [data](size_t pos) { return (unsigned(data[pos]) << 8) | data[pos + 1]; };
    size_t position = 2;
    bool baseline = false;
    while (position < end) {
        if (data[position++] != 0xff) return false;
        while (position < end && data[position] == 0xff) ++position;
        if (end - position < 3) return false;
        const auto marker = data[position++];
        const size_t length = word(position);
        if (length < 2 || length > end - position) return false;
        // MPP 当前 JPEG 解码器只接受 8 位 SOF0。提交前验证真实尺寸，
        // 防止仅凭清单宽高把不兼容的输入交给固定容量的 Surface。
        if (marker == 0xc0) {
            if (baseline || length < 8 || data[position + 2] != 8 ||
                word(position + 3) != 600 || word(position + 5) != 800) return false;
            const auto components = data[position + 7];
            if ((components != 1 && components != 3) || length != 8U + 3U * components) return false;
            // 对齐本机 MPP jpeg_judge_yuv_mode。UVC 常见 4:2:2 同样可转 NV12，
            // 省略 DHT 时由解码器补默认表。
            const auto sampling = data[position + 9];
            if (components == 1) {
                if (!sampling || (sampling >> 4) != (sampling & 15)) return false;
            } else if ((sampling != 0x22 && sampling != 0x21 && sampling != 0x12 &&
                        sampling != 0x11 && sampling != 0x41) ||
                       data[position + 12] != 0x11 || data[position + 15] != 0x11) return false;
            baseline = true;
        } else if (marker > 0xc0 && marker <= 0xcf && marker != 0xc4) {
            return false;
        } else if (marker == 0xda) {
            if (!baseline || length < 6 || length == end - position) return false;
            const auto components = data[position + 2];
            if ((components != 1 && components != 3) || length != 6U + 2U * components) return false;
            const size_t scan = position + length;
            // MPP 遇到 SOS 后紧跟 SOI 会重新解头，不能让内层图像绕过外层尺寸检查。
            return data[scan - 3] == 0 && data[scan - 2] == 63 && data[scan - 1] == 0 &&
                   !(data[scan] == 0xff && data[scan + 1] == 0xd8);
        }
        position += length;
    }
    return false;
}

const unsigned char* EncodedFrame::data() const {
    return storage ? static_cast<const unsigned char*>(storage->dma->data) : nullptr;
}
void EncodedFrame::withCpuRead(const std::function<void(const unsigned char*, size_t)>& reader) const {
    if (!storage || !storage->dma || bytes > storage->dma->size)
        throw std::runtime_error("invalid encoded frame CPU read");
    auto retained = storage;
    CpuAccess read(retained->dma, DMA_BUF_SYNC_READ);
    reader(data(), bytes);
    read.finish();
}
PacketPool::PacketPool(size_t capacity, size_t slots) : slots_(slots) {
    if (!capacity || capacity > 64 * 1024 * 1024) throw std::runtime_error("invalid MJPEG packet capacity");
    for (size_t i = 0; i < slots_.size(); ++i) {
        slots_[i].initialize(capacity, i);
    }
}
std::shared_ptr<PacketStorage> PacketPool::acquire(uint64_t frame_id) {
    // 同一个槽的所有消费者（含 Web 线程）归还后才可写下一包。
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (auto slot = slots_[i].tryAcquire())
            return trace::lease(slot, trace::PacketPool, i, frame_id);
    }
    return {};
}

namespace {
class CameraSource final : public FrameSource {
public:
    ~CameraSource() override {
        if (const int code = shutdown())
            std::cerr << "MJPEG stop: VIDIOC_STREAMOFF: " << std::strerror(code) << '\n';
    }
    void stop() override {
        // 与采集中途断流分开报告，避免执行器重跑已采完的时段。
        if (const int code = shutdown())
            throw CaptureIoError(std::string("MJPEG stop: VIDIOC_STREAMOFF: ") + std::strerror(code));
    }
private:
    int shutdown() noexcept {
        // 必须先确认驱动停止写入，再释放排队中的 DMA-BUF。
        int code = 0;
        if (streaming_) {
            streaming_ = false;
            auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (call(fd_, VIDIOC_STREAMOFF, &type) < 0) code = errno;
        }
        // 拔出 USB 后 STREAMOFF 可能报 ENODEV。唯一视频 FD 的 close 会终止
        // 在途 I/O，至此 buffers_ 与 pool_ 仍然持有全部排队内存。
        if (fd_ >= 0 && close(std::exchange(fd_, -1)) < 0 && code) {
            std::cerr << "fatal: V4L2 close failed after STREAMOFF failure\n";
            std::terminate();
        }
        return code;
    }
public:
    void initialize(const std::string& device, size_t extra_packet_slots) {
        fd_ = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("open camera " + device + ": " + std::strerror(errno));
        v4l2_capability caps{}; io(fd_, VIDIOC_QUERYCAP, &caps, "QUERYCAP");
        const auto cap = caps.capabilities & V4L2_CAP_DEVICE_CAPS ? caps.device_caps : caps.capabilities;
        if (!(cap & V4L2_CAP_VIDEO_CAPTURE) || !(cap & V4L2_CAP_STREAMING))
            throw std::runtime_error("MJPEG requires single-planar streaming capture");
        v4l2_format f{}; f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        f.fmt.pix.width = 800; f.fmt.pix.height = 600;
        f.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG; f.fmt.pix.field = V4L2_FIELD_NONE;
        io(fd_, VIDIOC_S_FMT, &f, "S_FMT MJPEG"); io(fd_, VIDIOC_G_FMT, &f, "G_FMT MJPEG");
        const auto& p = f.fmt.pix;
        const auto enc = p.ycbcr_enc ? p.ycbcr_enc : uint32_t(V4L2_MAP_YCBCR_ENC_DEFAULT(p.colorspace));
        // UVC reports sRGB + DEFAULT for MJPG. JPEG is full range, unlike raw
        // YUYV; v4l2-ctl also interprets this compressed format as full range.
        const auto range = p.quantization ? p.quantization : uint32_t(V4L2_QUANTIZATION_FULL_RANGE);
        if (p.width != 800 || p.height != 600 || p.pixelformat != V4L2_PIX_FMT_MJPEG ||
            p.field != V4L2_FIELD_NONE || enc != V4L2_YCBCR_ENC_601 || range != V4L2_QUANTIZATION_FULL_RANGE ||
            !p.sizeimage || p.sizeimage > 64 * 1024 * 1024)
            throw std::runtime_error("camera requires progressive 800x600 MJPEG BT.601 full range");
        v4l2_streamparm parm{}; parm.type = f.type;
        parm.parm.capture.timeperframe.numerator = 1; parm.parm.capture.timeperframe.denominator = 30;
        io(fd_, VIDIOC_S_PARM, &parm, "S_PARM 30 FPS"); io(fd_, VIDIOC_G_PARM, &parm, "G_PARM");
        const auto t = parm.parm.capture.timeperframe;
        if (!t.numerator || !t.denominator) throw std::runtime_error("invalid camera FPS");
        const double fps = double(t.denominator) / t.numerator;
        v4l2_requestbuffers req{}; req.type = f.type; req.memory = V4L2_MEMORY_DMABUF; req.count = 4;
        io(fd_, VIDIOC_REQBUFS, &req, "REQBUFS DMABUF");
        if (req.count != 4) throw std::runtime_error("camera_live requires four DMA-BUF queue slots");
        // 四个槽交给 V4L2，其余槽供出队、等待解码和 MPP 在途包轮换；没有逐帧分配。
        const size_t packet_slots = 8 + extra_packet_slots;
        trace::emit(trace::Counter, trace::PoolCapacity, 0, 0, packet_slots, trace::PacketPool);
        pool_ = std::make_unique<PacketPool>(p.sizeimage, packet_slots);
        size_image_ = p.sizeimage;
        for (unsigned i = 0; i < buffers_.size(); ++i) {
            buffers_[i] = pool_->acquire();
            auto b = buffer(i);
            io(fd_, VIDIOC_QBUF, &b, "initial QBUF DMABUF");
        }
        auto type = f.type; io(fd_, VIDIOC_STREAMON, &type, "STREAMON"); streaming_ = true;
        metadata_ = CameraSourceStats::metadata(device, fps, p.sizeimage, p.colorspace, p.quantization, p.ycbcr_enc);
        metadata_["packet_pool_buffers"] = packet_slots;
    }
    std::optional<EncodedFrame> next(const std::atomic<bool>& stop) override {
        if (!streaming_) return {};
        unsigned timeouts = 0;
        while (!stop.load()) {
            const auto poll_attempt = trace::emit(trace::Begin, trace::Poll);
            pollfd p{fd_, POLLIN, 0}; const int rc = poll(&p, 1, 1000);
            const int poll_errno = errno;
            trace::emit(trace::End, trace::Poll, 0, poll_attempt, rc > 0 ? 1 : 0);
            errno = poll_errno;
            if (stop.load()) return {};
            if (rc < 0) {
                if (errno == EINTR) continue;
                throw CaptureIoError(std::string("camera poll failed: ") + std::strerror(errno));
            }
            if (!rc) { if (++timeouts == 3) throw CaptureIoError("camera three one-second timeouts"); continue; }
            if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) throw CaptureIoError("camera disconnected/poll error");
            timeouts = 0;
            v4l2_buffer b{}; b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE; b.memory = V4L2_MEMORY_DMABUF;
            const auto attempt = trace::emit(trace::Begin, trace::Dqbuf);
            const int dq = call(fd_, VIDIOC_DQBUF, &b);
            const auto saved_errno = errno;
            const uint64_t id = dq == 0 ? dequeued_ + 1 : 0;
            trace::emit(trace::End, trace::Dqbuf, id, attempt, dq == 0 ? 0 : saved_errno);
            if (dq < 0) {
                errno = saved_errno;
                if (errno == EAGAIN) continue;
                throw CaptureIoError(std::string("camera DQBUF failed: ") + std::strerror(errno));
            }
            if (b.index >= 4) throw std::runtime_error("camera invalid buffer index");
            // QBUF 始终在采集线程执行。正常帧换入空闲 DMA，丢帧则归还原 DMA。
            // 运行期 QBUF 失败应通知上层停止和排空。异常路径由 STREAMOFF/close 清理，
            // 不从析构函数内抛出或终止整个进程。
            auto requeue = [&] {
                auto next = buffer(b.index);
                if (call(fd_, VIDIOC_QBUF, &next) < 0)
                    throw CaptureIoError(std::string("camera QBUF failed: ") + std::strerror(errno));
            };
            ++dequeued_;
            const double arrival = nowMs();
            trace::emit(trace::Instant, trace::Capture, id, 0, b.sequence);
            trace::emit(trace::Instant, trace::SourceRawSequence, id, 0, b.sequence);
            trace::emit(trace::Instant, trace::SourceTime, id, 0,
                        uint64_t(b.timestamp.tv_sec) * 1000000000 + b.timestamp.tv_usec * 1000);
            trace::emit(trace::Instant, trace::SourceFlags, id, 0, b.flags);
            trace::emit(trace::Instant, trace::CaptureSlot, id, 0, b.index);
            trace::emit(trace::Instant, trace::PacketPool, id, 0, 0, buffers_[b.index]->index);
            const auto delta = sequence_.advance(b.sequence);
            if (!delta) {
                trace::emit(trace::Drop, trace::Rejected, id, 0, 3);
                ++stats_.sequence_dropped;
                if (++bad_run_ >= 12)
                    throw CaptureIoError("12 consecutive corrupt MJPEG frames: invalid sequence");
                requeue();
                continue;
            }
            if (delta > 1) {
                stats_.gaps += delta - 1;
                trace::emit(trace::Instant, trace::SourceGap, id, 0, delta - 1);
            }
            bool valid = !(b.flags & V4L2_BUF_FLAG_ERROR) && b.bytesused >= 4 && b.bytesused <= size_image_;
            if (valid) {
                // DQBUF 后由采集线程独占同一块 DMA。头尾校验与包尾清零共用一次
                // CPU 访问，END 成功后才能重新排队或交给 MPP / Web。
                const auto& dma = buffers_[b.index]->dma;
                CpuAccess access(dma, DMA_BUF_SYNC_RW);
                auto* data = static_cast<unsigned char*>(dma->data);
                valid = hasMjpegLayout(data, b.bytesused);
                if (valid) std::memset(data + b.bytesused, 0, 256);
                access.finish();
            }
            if (!valid) {
                trace::emit(trace::Drop, trace::Rejected, id, 0, 1);
                ++stats_.corrupt;
                if (++bad_run_ >= 12)
                    throw CaptureIoError("12 consecutive corrupt MJPEG frames");
                requeue();
                continue;
            }
            const bool mono = (b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
            const double raw = b.timestamp.tv_sec * 1000.0 + b.timestamp.tv_usec / 1000.0;
            // 只接受主机单调时钟范围内的驱动时间。跳到未来的异常帧不能
            // 推高水位，否则后续正常帧会被拒收，双路还可能误判已到截止时间。
            const double timestamp = mono ? raw : arrival;
            if (!stats_.observeTimestamp(dequeued_, timestamp, arrival)) {
                trace::emit(trace::Drop, trace::Rejected, id, 0, 2);
                if (++bad_run_ >= 12)
                    throw CaptureIoError("12 consecutive corrupt MJPEG frames: invalid timestamps");
                requeue();
                continue;
            }
            bad_run_ = 0;
            trace::Scope search(trace::BufferSearch, id, trace::PacketPool);
            auto spare = pool_->acquire();
            search.end();
            if (!spare) {
                trace::emit(trace::Drop, trace::Decode, id, 0, 3);
                ++stats_.pool_dropped;
                requeue();
                continue;
            }
            auto storage = std::exchange(buffers_[b.index], std::move(spare));
            requeue();
            trace::emit(trace::Instant, trace::Valid, id, 0, sequence_.value());
            return EncodedFrame{storage,
                                b.bytesused,
                                {sequence_.value(), timestamp, raw, b.flags,
                                 mono ? "v4l2_monotonic" : "host_monotonic", id, 0, arrival}};
        }
        return {};
    }
    Json info() const override { return metadata_; }
    Json counters() const override {
        return stats_.counters(dequeued_);
    }
private:
    v4l2_buffer buffer(unsigned index) const {
        v4l2_buffer b{};
        b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE; b.memory = V4L2_MEMORY_DMABUF; b.index = index;
        b.m.fd = buffers_[index]->dma->fd; b.length = buffers_[index]->dma->size;
        return b;
    }
    int fd_ = -1; bool streaming_ = false;
    std::array<std::shared_ptr<PacketStorage>, 4> buffers_;
    std::unique_ptr<PacketPool> pool_;
    Json metadata_;
    size_t size_image_ = 0;
    V4l2Sequence sequence_;
    uint64_t dequeued_ = 0;
    CameraSourceStats stats_;
    unsigned bad_run_ = 0;
};
class ReplaySource final : public FrameSource {
public:
    ReplaySource(const std::filesystem::path& path, bool paced, std::optional<ReplayClock> clock,
                 size_t extra_packet_slots)
        : directory_(path.parent_path()), stream_(path), paced_(paced), clock_(clock) {
        std::string line;
        if (!std::getline(stream_, line)) throw std::runtime_error("empty replay manifest");
        metadata_ = Json::parse(line);
        if (metadata_.value("type", "") != "mjpeg_fixture" || metadata_.at("width") != 800 || metadata_.at("height") != 600)
            throw std::runtime_error("unsupported MJPEG fixture metadata");
        const size_t packet_slots = 4 + extra_packet_slots;
        const auto max_bytes = metadata_.value("max_packet_bytes", Json(800U * 600U * 2U));
        if (!max_bytes.is_number_integer() || max_bytes < 4 || max_bytes > 64 * 1024 * 1024)
            throw std::runtime_error("invalid fixture max_packet_bytes");
        pool_ = std::make_unique<PacketPool>(max_bytes.get<size_t>(), packet_slots);
        metadata_["source"] = paced_ ? "paced_replay" : "unpaced_replay";
        metadata_["packet_pool_buffers"] = packet_slots;
        trace::emit(trace::Counter, trace::PoolCapacity, 0, 0, packet_slots, trace::PacketPool);
    }
    std::optional<EncodedFrame> next(const std::atomic<bool>& stop) override {
        std::string line;
        if (stop.load() || !std::getline(stream_, line)) return {};
        const auto row = Json::parse(line);
        auto stamp = parseStamp(row);
        if (!std::isfinite(stamp.timestamp_ms) || stamp.timestamp_ms < 0 || stamp.sequence < 0 ||
            (count_ && (stamp.timestamp_ms <= last_original_ || stamp.sequence <= last_sequence_)))
            throw std::runtime_error("fixture timestamps/sequences must strictly increase");
        if (!count_) { base_ = stamp.timestamp_ms; start_ = nowMs(); }
        const double original_ms = stamp.timestamp_ms;
        // 将夹具相对时间平移到本机 CLOCK_MONOTONIC，保留源帧间隔，模拟实时到达。
        stamp.timestamp_ms = clock_ ? clock_->host_start_ms + (stamp.timestamp_ms - clock_->source_origin_ms)
                                    : start_ + (stamp.timestamp_ms - base_);
        stamp.clock = "replay_monotonic";
        if (paced_) while (!stop.load() && nowMs() < stamp.timestamp_ms)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (stop.load()) return {};
        auto storage = pool_->acquire(count_ + 1);
        if (!storage) throw std::runtime_error("replay packet pool exhausted");
        const std::filesystem::path filename(row.at("file").get<std::string>());
        if (filename.empty() || filename.has_parent_path() || filename.is_absolute() ||
            filename.native().find('\0') != std::string::npos)
            throw std::runtime_error("fixture file must be a basename");
        const auto path = directory_ / filename;
        if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("fixture JPEG unavailable: " + path.string());
        const auto bytes = std::filesystem::file_size(path);
        if (bytes < 4 || bytes > storage->dma->size - 256) throw std::runtime_error("invalid replay packet size");
        CpuAccess write(storage->dma, DMA_BUF_SYNC_RW);
        std::ifstream file(path, std::ios::binary);
        if (!file.read(static_cast<char*>(storage->dma->data), bytes)) throw std::runtime_error("cannot read fixture JPEG");
        const auto* data = static_cast<const unsigned char*>(storage->dma->data);
        if (!hasMjpegLayout(data, bytes))
            throw std::runtime_error("expected complete 800x600 baseline JPEG: " + path.string());
        std::memset(static_cast<unsigned char*>(storage->dma->data) + bytes, 0, 256); write.finish();
        // 限速等待途中可能到达截止时间。只有实际交付的帧才能延长源时间轴。
        last_original_ = original_ms; last_sequence_ = stamp.sequence;
        ++count_; stats_.bytes += bytes;
        stamp.frame_id = count_;
        stamp.arrival_ms = nowMs();
        trace::emit(trace::Instant, trace::Capture, count_, 0, stamp.sequence);
        if (trace::enabled()) {
            const double raw_ns = stamp.raw_timestamp_ms * 1e6;
            if (raw_ns >= 0 && raw_ns < std::ldexp(1.0, 64))
                trace::emit(trace::Instant, trace::SourceTime, count_, 0, static_cast<uint64_t>(raw_ns));
        }
        trace::emit(trace::Instant, trace::Valid, count_, 0, stamp.sequence);
        return EncodedFrame{storage, bytes, stamp};
    }
    Json info() const override { return metadata_; }
    Json counters() const override { return stats_.counters(count_, base_, last_original_); }
private:
    std::filesystem::path directory_;
    std::ifstream stream_;
    std::unique_ptr<PacketPool> pool_;
    Json metadata_;
    bool paced_;
    std::optional<ReplayClock> clock_;
    double base_ = 0, start_ = 0, last_original_ = 0;
    int64_t last_sequence_ = -1;
    uint64_t count_ = 0;
    ReplaySourceStats stats_;
};
}
std::unique_ptr<FrameSource> cameraSource(const std::string& device, size_t extra_packet_slots) {
    auto source = std::make_unique<CameraSource>(); source->initialize(device, extra_packet_slots); return source;
}
std::unique_ptr<FrameSource> replaySource(const std::filesystem::path& manifest, bool paced,
                                         std::optional<ReplayClock> clock, size_t extra_packet_slots) {
    return std::make_unique<ReplaySource>(manifest, paced, clock, extra_packet_slots);
}

class MjpegDecoder::Impl {
public:
    explicit Impl(int timeout, size_t pool_size) : surfaces(pool_size) {
        trace::emit(trace::Counter, trace::PoolCapacity, 0, 0, pool_size, trace::SurfacePool);
        try {
            check(mpp_check_support_format(MPP_CTX_DEC, MPP_VIDEO_CodingMJPEG), "MPP MJPEG support");
            // 启动时分配整个 Surface 池。稳态只取已归还所有租约的槽。
            for (auto& slot : surfaces)
                slot.initialize();
            check(mpp_create(&ctx, &api), "mpp_create");
            check(mpp_init(ctx, MPP_CTX_DEC, MPP_VIDEO_CodingMJPEG), "mpp_init MJPEG");
            RK_S64 timeout_ms = timeout;
            check(api->control(ctx, MPP_SET_OUTPUT_TIMEOUT, &timeout_ms), "MPP output timeout");
            MppFrameFormat format = MPP_FMT_YUV420SP;
            check(api->control(ctx, MPP_DEC_SET_OUTPUT_FORMAT, &format), "MPP output NV12");
        } catch (...) {
            if (ctx) mpp_destroy(ctx);
            throw;
        }
    }
    ~Impl() {
        if (ctx) {
            // 先结束 MPP 访问，再销毁数组持有的 Surface；外部帧仍可保留自己的引用。
            if (api->reset(ctx) != MPP_OK || mpp_destroy(ctx) != MPP_OK) {
                std::cerr << "fatal: MPP cleanup failed before surface release\n"; std::terminate();
            }
        }
    }
    [[noreturn]] void resetUnconfirmed(const char* reason) {
        // reset 成功后 MPP 已丢弃队列内的帧和包，此时才允许释放当前两个租约。
        if (api->reset(ctx) != MPP_OK) {
            std::cerr << "fatal: " << reason << ", MPP reset failed before DMA release\n";
            std::terminate();
        }
        throw std::runtime_error(reason);
    }
    std::optional<DecodedFrame> decode(const EncodedFrame& packet) {
        const auto start = nowMs();
        if (!packet.storage || packet.bytes < 4 || packet.bytes > packet.storage->dma->size - 256)
            throw std::runtime_error("invalid MJPEG packet lease/capacity");
        std::shared_ptr<Surface> surface;
        // 任何一方仍持有 Surface 租约都不复用，耗尽时由流水线决定等待或丢帧。
        trace::Scope search(trace::BufferSearch, packet.stamp.frame_id, trace::SurfacePool);
        for (size_t i = 0; i < surfaces.size(); ++i) {
            if (auto slot = surfaces[i].tryAcquire()) {
                surface = trace::lease(slot, trace::SurfacePool, i, packet.stamp.frame_id);
                break;
            }
        }
        search.end();
        if (!surface) return {};
        // Decode 只覆盖成功取得输出面后的 MPP 调用与校验。池查询、等待单独计时。
        trace::Scope decode(trace::Decode, packet.stamp.frame_id);
        MppPacket input = nullptr;
        check(mpp_packet_init_with_buffer(&input, packet.storage->buffer.get()), "mpp_packet_init_with_buffer");
        struct PacketEnd { MppPacket* p; ~PacketEnd() { mpp_packet_deinit(p); } } end{&input};
        mpp_packet_set_length(input, packet.bytes); mpp_packet_set_pts(input, packet.stamp.sequence);
        // 把本次输出明确绑定到选中的外部 Surface；提交成功尚不能归还输入和输出。
        check(mpp_meta_set_frame(mpp_packet_get_meta(input), KEY_OUTPUT_FRAME, surface->frame),
              "MPP bind JPEG output surface");
        trace::Scope submit(trace::Submit, packet.stamp.frame_id);
        check(api->decode_put_packet(ctx, input), "MPP JPEG submit");
        submit.end();
        trace::Scope receive(trace::GetFrame, packet.stamp.frame_id);
        MppFrame output = nullptr;
        const auto rc = api->decode_get_frame(ctx, &output);
        receive.end();
        if (rc != MPP_OK || !output) resetUnconfirmed("MPP JPEG completion uncertain");
        // 完成通知还要对应本包、本帧、本 buffer 和源序号；不能仅凭非空就向下游发布。
        MppPacket consumed = nullptr;
        if (output != surface->frame || mpp_frame_get_buffer(output) != surface->buffer.get() ||
            mpp_meta_get_packet(mpp_frame_get_meta(output), KEY_INPUT_PACKET, &consumed) != MPP_OK ||
            consumed != input || mpp_frame_get_pts(output) != packet.stamp.sequence)
            resetUnconfirmed("MPP JPEG returned frame, buffer, input packet or PTS mismatch");
        if (mpp_frame_get_errinfo(output) || mpp_frame_get_discard(output) || mpp_frame_get_info_change(output) ||
            mpp_frame_get_width(output) != 800 || mpp_frame_get_height(output) != 600 ||
            mpp_frame_get_fmt(output) != MPP_FMT_YUV420SP)
            throw std::runtime_error("MPP JPEG output NV12, dimensions or error validation failed");
        // NV12 UV 起点是 ws*hs，不是可见宽高 800*600；描述和容量必须同时满足。
        const int ws = mpp_frame_get_hor_stride(output), hs = mpp_frame_get_ver_stride(output);
        if (ws < 800 || hs < 600 || ws > 16384 || hs > 16384 || ws % 2 || hs % 2 ||
            size_t(ws) * hs * 3 / 2 > surface->dma->size)
            throw std::runtime_error("MPP JPEG invalid output stride/capacity");
        // 本版本 JPEG 解码器不填 color_range；按已用 CPU 夹具核验的 JPEG BT.601 full 契约。
        // owner=surface 保住帧占用，dma=surface->dma 保住分配，二者职责不同。
        return DecodedFrame{{surface, surface->dma, 800, 600, ws, hs, true}, packet.stamp, nowMs() - start, {}};
    }
    MppCtx ctx = nullptr;
    MppApi* api = nullptr;
    std::vector<ReusableSlot<Surface>> surfaces;
};
MjpegDecoder::MjpegDecoder(int timeout, size_t pool_size) {
    if (timeout < 1 || timeout > MPP_POLL_MAX || !pool_size)
        throw std::invalid_argument("invalid MJPEG decoder timeout or empty surface pool");
    impl_ = std::make_unique<Impl>(timeout, pool_size);
}
MjpegDecoder::~MjpegDecoder() = default;
bool MjpegDecoder::surfaceAvailable() const {
    return std::any_of(impl_->surfaces.begin(), impl_->surfaces.end(),
                       [](const auto& slot) { return slot.available(); });
}
std::optional<DecodedFrame> MjpegDecoder::decode(const EncodedFrame& p) { return impl_->decode(p); }

// CPU 画框既读取也写入 BGR，用 RW 区间覆盖；它不代替前面的 RGA 设备完成同步。
class RenderAccess {
public:
    explicit RenderAccess(std::shared_ptr<DmaBuffer> buffer) : access(std::move(buffer), DMA_BUF_SYNC_RW) {}
    CpuAccess access;
};
Renderer::Renderer() = default;
Renderer::~Renderer() = default;
void Renderer::finish() { if (access_) { access_->access.finish(); access_.reset(); } }
void Renderer::convertForEncode(const Nv12FrameView& f) {
    if (access_ || !next_ || !f.owner || !f.dma || f.full_range || f.width != 800 || f.height != 600 ||
        f.width_stride != 800 || f.height_stride != 608 || f.dma->size < 800U * 608U * 3 / 2)
        throw std::runtime_error("invalid encode conversion/lifetime");
    const auto& bgr = buffers_[(next_ - 1) % 2];
    if (!bgr || !bgr->healthy || !f.dma->healthy) throw std::runtime_error("encode conversion requires DMA BGR");
    auto src = wrapbuffer_handle(bgr->handle, 800, 600, RK_FORMAT_BGR_888);
    auto dst = wrapbuffer_handle(f.dma->handle, 800, 600, RK_FORMAT_YCbCr_420_SP, 800, 608);
    dst.color_space_mode = IM_RGB_TO_YUV_BT601_LIMIT;
    rgaCheck(imcheck(src, dst, {}, {}, 0), "encode NV12 layout");
    im_opt_t options{}; options.core = IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1;
    trace::Scope rga_call(trace::Rga);
    const auto rc = improcess(src, dst, {}, {}, {}, {}, -1, nullptr, &options, IM_SYNC);
    rga_call.end();
    if (rc != IM_STATUS_SUCCESS && rc != IM_STATUS_NOERROR) {
        std::cerr << "fatal: encode conversion RGA completion uncertain\n"; std::terminate();
    }
}
cv::Mat Renderer::convert(const DecodedFrame& frame) {
    if (access_) throw std::runtime_error("previous render CPU access still active");
    const auto& f = frame.image;
    const auto roi=nv12SourceRegion(f,frame.stabilization.roi);
    if (f.width != 800 || f.height != 600) throw std::runtime_error("invalid render frame dimensions");
    // 输出目标是独立 BGR 双缓冲。NV12 只读源仍由调用方 frame.owner 保持占用。
    auto& buffer = buffers_[next_++ % 2];
    if (!buffer) buffer = std::make_shared<DmaBuffer>(800U * 600U * 3, "/dev/dma_heap/system-uncached");
    auto src = wrapbuffer_handle(f.dma->handle, f.width, f.height, RK_FORMAT_YCbCr_420_SP, f.width_stride, f.height_stride);
    auto dst = wrapbuffer_handle(buffer->handle, 800, 600, RK_FORMAT_BGR_888);
    dst.color_space_mode = f.full_range ? IM_YUV_TO_RGB_BT601_FULL : IM_YUV_TO_RGB_BT601_LIMIT;
    const im_rect sr{roi.x,roi.y,roi.width,roi.height}, dr{0,0,800,600};
    rgaCheck(imcheck(src, dst, sr, dr, 0), "render NV12 layout");
    im_opt_t options{}; options.core = IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1;
    trace::Scope rga_call(trace::Rga);
    const auto rc = improcess(src, dst, {}, sr, dr, {}, -1, nullptr, &options, IM_SYNC);
    rga_call.end();
    if (rc != IM_STATUS_SUCCESS && rc != IM_STATUS_NOERROR) {
        std::cerr << "fatal: render RGA completion uncertain\n"; std::terminate();
    }
    // IM_SYNC 成功后才能 CPU 访问目标；返回 Mat 不拥有这块外部像素内存，
    // 调用者须在 finish() 前完成当前 CPU 访问，不将视图交给异步消费者后立即复用。
    access_ = std::make_unique<RenderAccess>(buffer);
    return cv::Mat(600, 800, CV_8UC3, buffer->data);
}
} // namespace yolo::live
