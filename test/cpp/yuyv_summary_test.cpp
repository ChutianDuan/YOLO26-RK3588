#include "camera/single/v4l2_camera.h"
#include "metrics/camera_stats.h"
#include <iostream>
#include <nlohmann/json.hpp>

int main() {
    yolo::CameraStats stats;
    stats.finishTiming();
    const auto complete = stats.summary({}, {}, {}, false, "");
    const auto interrupted = stats.summary({}, {}, {}, true, "");
    const auto disconnected = stats.summary({}, {}, {}, true, "VIDIOC_QBUF release", true);
    const auto downstream = stats.summary({}, {}, {}, false, "RGA failed");
    if (complete.at("status") != "completed" || !complete.at("error_kind").is_null() ||
        complete.at("retryable_capture_error") || interrupted.at("status") != "interrupted" ||
        interrupted.at("retryable_capture_error") || disconnected.at("status") != "error" ||
        disconnected.at("error_kind") != "capture_io" || !disconnected.at("retryable_capture_error") ||
        downstream.at("error_kind") != "pipeline" || downstream.at("retryable_capture_error")) {
        std::cerr << "YUYV shutdown, interruption or retry classification is inconsistent\n";
        return 1;
    }
    for (const char* fault : {"YUYV stop: VIDIOC_STREAMOFF: ENODEV", "YUYV stop: VIDIOC_QBUF release: ENODEV"}) {
        for (bool interrupted_run : {false, true}) {
            const auto stopped = stats.summary({}, {}, {}, interrupted_run, "", false, fault);
            if (stopped.at("status") != "error" || stopped.at("error_kind") != "capture_shutdown" ||
                stopped.at("error") != fault || stopped.at("shutdown_error") != fault ||
                stopped.at("retryable_capture_error")) {
                std::cerr << "YUYV shutdown would restart a finished capture\n";
                return 1;
            }
        }
        for (bool capture : {false, true}) {
            const char* first = capture ? "camera disconnected" : "RGA failed";
            const auto both = stats.summary({}, {}, {}, false, first, capture, fault);
            if (both.at("error") != first || both.at("shutdown_error") != fault ||
                both.at("error_kind") != (capture ? "capture_io" : "pipeline") ||
                both.at("retryable_capture_error") != capture) {
                std::cerr << "YUYV shutdown hid the first failure\n";
                return 1;
            }
        }
    }
}
