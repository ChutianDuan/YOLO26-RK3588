#pragma once
#include <atomic>
#include <memory>
#include <utility>

namespace yolo {

// 池初始化后不再更换 State。租约可复制并比池活得更久。
// 最后一个读者归还租约后，下一位写者才能覆盖像素。shared_ptr 的引用计数
// 只负责延长寿命，跨线程交接由这里的 release/acquire 明确同步。
template <class T>
class ReusableSlot {
    struct State {
        std::atomic<bool> busy{false};
        T value;
        template <class... Args>
        explicit State(Args&&... args) : value(std::forward<Args>(args)...) {}
    };
    std::shared_ptr<State> state_;

public:
    template <class... Args>
    void initialize(Args&&... args) {
        state_ = std::make_shared<State>(std::forward<Args>(args)...);
    }

    // 仅用于等待谓词。即使观察到可用，写入前也必须通过 tryAcquire 取得租约。
    bool available() const {
        return state_ && !state_->busy.load(std::memory_order_acquire);
    }

    std::shared_ptr<T> tryAcquire() const {
        bool free = false;
        if (!state_ || !state_->busy.compare_exchange_strong(free, true, std::memory_order_acquire))
            return {};
        // 只创建一份小型租约控制块。图像、FD、MPP 注册与映射均原地复用。
        return {&state_->value, [state = state_](T*) noexcept {
            state->busy.store(false, std::memory_order_release);
        }};
    }
};

}  // namespace yolo
