#pragma once

#include <cstdio>
#include <cstdlib>
#include <opencv2/highgui.hpp>

namespace yolo {

// 只在应用主线程上调用。无预览时不初始化 HighGUI，也不关闭别人的窗口。
class PreviewWindow {
public:
    explicit PreviewWindow(const char* name) : name_(name) {}
    PreviewWindow(const PreviewWindow&) = delete;
    PreviewWindow& operator=(const PreviewWindow&) = delete;

    static bool hasDisplay() {
        const char* x = std::getenv("DISPLAY");
        const char* wayland = std::getenv("WAYLAND_DISPLAY");
        return (x && *x) || (wayland && *wayland);
    }

    ~PreviewWindow() {
        if (!opened_) return;
        try {
            cv::destroyWindow(name_);
        } catch (const cv::Exception& e) {
            // Qt 已经处理了窗口关闭事件时，第二次销毁可能找不到窗口。
            if (e.code != cv::Error::StsNullPtr)
                std::fprintf(stderr, "preview cleanup: %s\n", e.what());
        }
    }

    void open() {
        cv::namedWindow(name_, cv::WINDOW_AUTOSIZE);
        opened_ = true;
    }
    bool opened() const { return opened_; }

    void show(const cv::Mat& image) {
        if (!opened_) open();
        cv::imshow(name_, image);
        if (!seen_) seen_ = visible();
    }

    bool closeRequested() {
        if (!opened_) return false;
        const int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') return true;
        // 不支持可见性查询的后端可能一直返回 0/-1。只把可见到不可见
        // 的变化当作关闭，下一轮禁止再用 imshow 把用户关闭的窗口打开。
        const bool shown = visible();
        if (seen_ && !shown) return true;
        seen_ |= shown;
        return false;
    }

private:
    bool visible() const {
        try {
            return cv::getWindowProperty(name_, cv::WND_PROP_VISIBLE) >= 1;
        } catch (const cv::Exception& e) {
            if (e.code != cv::Error::StsNullPtr) throw;
            return false;
        }
    }

    cv::String name_;
    bool opened_ = false, seen_ = false;
};
}  // namespace yolo
