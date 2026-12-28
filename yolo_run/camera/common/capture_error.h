#pragma once

#include <stdexcept>

namespace yolo::live {
// 采集截止时允许 V4L2 完成三次 1 秒轮询，外加少量调度余量。
inline constexpr double camera_grace_ms = 3500;

// 采集 I/O 故障按调用阶段分类。运行中断流可重试，仅在停流时发现的故障不重试。
class CaptureIoError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
}  // namespace yolo::live
