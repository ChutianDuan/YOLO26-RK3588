#include "image/preview_window.h"
#include <cstdlib>
#include <iostream>
#include <string>

int main() {
    const auto* platform = std::getenv("QT_QPA_PLATFORM");
    if (!platform || std::string(platform) != "offscreen" ||
        cv::getBuildInformation().find("QT") == std::string::npos) return 77;

    constexpr auto other = "other";
    cv::namedWindow(other, cv::WINDOW_AUTOSIZE);
    const cv::Mat frame(72, 96, CV_8UC3, cv::Scalar(40, 110, 80));
    cv::imshow(other, frame);
    cv::waitKey(1);
    if (cv::getWindowProperty(other, cv::WND_PROP_VISIBLE) < 1) return 77;

    for (int i = 0; i < 3; ++i) {
        yolo::PreviewWindow preview("preview");
        if (preview.opened() || preview.closeRequested()) return 1;
        preview.show(frame);
        if (!preview.opened() || preview.closeRequested()) return 2;
        if (i == 1) {
            // Simulate the window manager removing the actual Qt window.
            cv::destroyWindow("preview");
            if (!preview.closeRequested()) return 3;
        }
    }
    if (cv::getWindowProperty(other, cv::WND_PROP_VISIBLE) < 1) return 4;
    cv::destroyWindow(other);
    std::cout << "Offscreen preview reopen, external close and window isolation OK\n";
}
