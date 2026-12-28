#pragma once

#include <cstdint>
#include <limits>

namespace yolo::live {

// V4L2 的 32 位序号可自然回绕。仅前向半区可无歧义地接在当前帧后面。
// 返回跨过的源帧周期数，首帧为 1。重复或后退返回 0，不移动水位。
class V4l2Sequence {
public:
    uint32_t advance(uint32_t raw) {
        if (value_ < 0) {
            value_ = raw;
            return 1;
        }
        const uint32_t delta = raw - static_cast<uint32_t>(value_);
        if (!delta || delta >= 0x80000000U || value_ > std::numeric_limits<int64_t>::max() - delta)
            return 0;
        value_ += delta;
        return delta;
    }

    int64_t value() const { return value_; }

private:
    int64_t value_ = -1;
};

} // namespace yolo::live
