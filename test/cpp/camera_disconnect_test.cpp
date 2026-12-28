#ifdef YOLO_TEST_YUYV
#include "camera/single/v4l2_camera.h"
#include "image/dma_buffer.h"
#else
#include "camera/common/live_media.h"
#endif

#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <linux/videodev2.h>
#include <stdexcept>
#include <sys/ioctl.h>

namespace {
bool reject_next_queue = false;
bool reject_stop = false;
uint32_t last_sequence = 0;
unsigned repeat_sequence = 0;
bool future_timestamp = false;
#ifndef YOLO_TEST_YUYV
unsigned truncate_mjpeg = 0;
#endif

size_t openFiles() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

#ifdef YOLO_TEST_YUYV
void expectStopFailure(yolo::V4l2Camera& camera, const char* operation) {
    bool caught = false;
    try {
        camera.stop();
    } catch (const yolo::live::CaptureIoError& error) {
        caught = std::string(error.what()).find(operation) != std::string::npos;
    }
    require(caught, "explicit stop lost the first capture I/O error");
    camera.stop(); // 已经关闭的 FD 不得重复 STREAMOFF 或再次抛出。
}

void verifyYuyv(const char* device) {
    using yolo::V4l2Camera;
    {
        V4l2Camera camera(device);
        require(camera.next().has_value(), "missing initial YUYV frame");
        camera.stop();
    }
    const auto baseline = openFiles();
    {
        V4l2Camera video(device);
        const auto first = video.next().value().sequence;
        repeat_sequence = 1;
        const auto after = video.next().value().sequence;
        require(after > first && !repeat_sequence && video.counters().sequence_dropped == 1,
                "invalid YUYV sequence passed to inference");
        future_timestamp = true;
        require(video.next().has_value() && !future_timestamp && video.counters().timestamp_dropped >= 1,
                "YUYV future timestamp set a false watermark");
    }
    require(openFiles() == baseline, "YUYV clock error retained descriptors");
    {
        V4l2Camera camera(device);
        auto frame = camera.next();
        require(frame.has_value(), "missing last YUYV frame");
        reject_next_queue = true;
        frame.reset();
        require(!reject_next_queue, "last lease did not attempt QBUF");
        // 模拟达到 --max-frames 后直接退出，不会再有 next() 发现延迟错误。
        reject_stop = true;
        expectStopFailure(camera, "VIDIOC_QBUF release");
    }
    require(!reject_stop && openFiles() == baseline, "YUYV final QBUF failure leaked descriptors");
    std::optional<yolo::CameraFrame> retained;
    {
        V4l2Camera camera(device);
        retained = camera.next();
        require(retained.has_value(), "missing retained YUYV frame");
        reject_stop = true;
        expectStopFailure(camera, "VIDIOC_STREAMOFF");
    }
    require(!reject_stop, "STREAMOFF was not attempted");
    {
        // 视频 FD 已关闭，但消费者仍然持有出队帧与 DMA 分配。
        const auto& image = retained->image;
        yolo::CpuAccess read(image.dma, DMA_BUF_SYNC_READ);
        require(image.owner && image.dma->fd >= 0 && image.data == image.dma->data,
                "outstanding YUYV lease died with the capture FD");
        read.finish();
    }
    reject_next_queue = true;
    retained.reset();
    require(reject_next_queue && openFiles() == baseline, "release after stop requeued or leaked a frame");
    reject_next_queue = false;
    {
        V4l2Camera reopened(device);
        require(reopened.next().has_value(), "cannot resume YUYV capture after disconnect");
        reject_stop = true; // 析构兜底同样须安全关闭，不从析构函数抛出。
    }
    require(!reject_stop && openFiles() == baseline, "YUYV destructor retained descriptors");
}
#endif
}  // namespace

// 只替换本测试中指定的 ioctl 返回值，设备权限、内核和真实驱动均不修改。
extern "C" int __real_ioctl(int, unsigned long, ...);
extern "C" int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list arguments;
    va_start(arguments, request);
    void* arg = va_arg(arguments, void*);
    va_end(arguments);
    if (request == VIDIOC_QBUF && reject_next_queue) {
        reject_next_queue = false;
        errno = ENODEV;
        return -1;
    }
    if (request == VIDIOC_STREAMOFF && reject_stop) {
        reject_stop = false;
        errno = ENODEV;
        return -1;
    }
    const int result = __real_ioctl(fd, request, arg);
    if (result == 0 && request == VIDIOC_DQBUF) {
        auto& buffer = *static_cast<v4l2_buffer*>(arg);
        if (repeat_sequence) {
            buffer.sequence = last_sequence;
            --repeat_sequence;
        } else {
            last_sequence = buffer.sequence;
        }
        if (future_timestamp) {
            buffer.flags = (buffer.flags & ~V4L2_BUF_FLAG_TIMESTAMP_MASK) | V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
            buffer.timestamp.tv_sec = INT32_MAX;
            future_timestamp = false;
        }
    }
#ifndef YOLO_TEST_YUYV
    if (result == 0 && request == VIDIOC_DQBUF && truncate_mjpeg) {
        // 保持驱动写入的 DMA、序号、时间戳不变，仅向采集代码交付截断包。
        auto& buffer = *static_cast<v4l2_buffer*>(arg);
        if (!(buffer.flags & V4L2_BUF_FLAG_ERROR) && buffer.bytesused > 8) {
            buffer.bytesused = 8;
            --truncate_mjpeg;
        }
    }
#endif
    return result;
}

int main(int argc, char** argv) {
    using namespace yolo::live;
    const char* device = argc == 2 ? argv[1] : std::getenv("YOLO_TEST_CAMERA");
    if (argc > 2 || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::cerr << "Usage: " << argv[0] << " [UVC_DEVICE] (or set YOLO_TEST_CAMERA)\n";
        return argc == 2 ? 0 : 1;
    }
    if (!device || !*device) {
        std::cerr << "SKIP: select an idle UVC capture device with YOLO_TEST_CAMERA\n";
        return 77;
    }
    try {
#ifdef YOLO_TEST_YUYV
        verifyYuyv(device);
        std::cout << "PASS: YUYV final QBUF and STREAMOFF ENODEV, retained lease, stable FD count, reopen\n";
#else
        std::atomic<bool> stop{false};
        {
            // 先允许 MPP/RGA 初始化一次，建立稳定的进程 FD 基线。
            auto warmup = cameraSource(device);
            require(warmup->next(stop).has_value(), "no initial camera packet");
        }
        const auto baseline = openFiles();
        {
            auto camera = cameraSource(device);
            reject_next_queue = true;
            bool caught = false;
            try {
                camera->next(stop);
            } catch (const CaptureIoError& error) {
                caught = std::string(error.what()).find("QBUF") != std::string::npos;
            }
            require(caught && !reject_next_queue, "running QBUF failure was not propagated");
            reject_stop = true;
            // STREAMOFF 故障迫使析构使用唯一视频 FD 的 close 来终止采集。
        }
        require(!reject_stop && openFiles() == baseline, "disconnect cleanup retained descriptors");
        {
            // 最后一帧与 QBUF 均成功，仅显式停流返回 ENODEV。
            auto camera = cameraSource(device);
            auto retained = camera->next(stop);
            require(retained.has_value(), "missing retained MJPEG packet");
            reject_stop = true;
            bool caught = false;
            try {
                camera->stop();
            } catch (const CaptureIoError& error) {
                caught = std::string(error.what()).find("MJPEG stop: VIDIOC_STREAMOFF:") == 0;
            }
            require(caught && !reject_stop, "explicit stop hid the MJPEG STREAMOFF failure");
            reject_stop = true;
            camera->stop();
            require(!camera->next(stop), "stopped MJPEG source resumed capture");
            camera.reset();
            require(reject_stop, "repeated stop touched the closed video FD");
            reject_stop = false;
            retained->withCpuRead([](const unsigned char* data, size_t size) {
                require(hasMjpegLayout(data, size), "retained MJPEG packet died with its capture FD");
            });
        }
        require(openFiles() == baseline, "standalone MJPEG STREAMOFF failure leaked descriptors");
        {
            auto reopened = cameraSource(device);
            auto packet = reopened->next(stop);
            require(packet && packet->bytes >= 4, "UVC could not resume after close");
            const auto first = packet->stamp.sequence;
            packet.reset();
            repeat_sequence = 1;
            const auto after = reopened->next(stop).value().stamp.sequence;
            require(!repeat_sequence && after > first &&
                    reopened->counters().at("sequence_dropped") == 1, "duplicate MJPEG sequence accepted");
            future_timestamp = true;
            require(reopened->next(stop).has_value() && !future_timestamp &&
                    reopened->counters().at("timestamp_dropped") >= 1, "bad MJPEG timestamp stopped recovery");
            for (unsigned burst : {1U, 11U}) {
                const auto before = reopened->counters().at("corrupt_dropped").get<uint64_t>();
                truncate_mjpeg = burst;
                const auto recovered = reopened->next(stop);
                require(!truncate_mjpeg && recovered && recovered->bytes > 8,
                        "truncated MJPEG reached a consumer or capture did not resume");
                require(reopened->counters().at("corrupt_dropped").get<uint64_t>() >= before + burst,
                        "missing corrupt MJPEG drop count");
            }
            truncate_mjpeg = 12;
            bool caught = false;
            try {
                reopened->next(stop);
            } catch (const CaptureIoError& error) {
                caught = std::string(error.what()).find("12 consecutive corrupt MJPEG frames") != std::string::npos;
            }
            require(caught && !truncate_mjpeg, "consecutive corrupt MJPEG packets did not stop capture");
        }
        {
            auto camera = cameraSource(device);
            require(camera->next(stop).has_value(), "no MJPEG sequence baseline");
            repeat_sequence = 12;
            bool caught = false;
            try {
                camera->next(stop);
            } catch (const CaptureIoError& error) {
                caught = std::string(error.what()).find("invalid sequence") != std::string::npos;
            }
            require(caught && !repeat_sequence, "stuck MJPEG source was not retryable");
        }
        require(openFiles() == baseline, "reopened camera leaked descriptors");
        std::cout << "PASS: QBUF/STREAMOFF ENODEV, stable FD count, UVC reopen and corrupt MJPEG handling\n";
#endif
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
