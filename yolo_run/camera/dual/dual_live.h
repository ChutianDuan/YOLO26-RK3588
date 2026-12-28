#pragma once

#include "config/app_config.h"
#include "npu/dual_schedule_options.h"
#include <array>
#include <csignal>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>

namespace yolo::live {
struct DualLiveOptions {
    std::array<std::filesystem::path, 2> inputs;
    std::filesystem::path output_dir, osnet_model;
    bool replay = false, shared = true, reid = true, preview = false;
    double warmup_seconds = 0, benchmark_seconds = 0;
    static constexpr double default_sync_tolerance_ms = 20;
    double sync_tolerance_ms = default_sync_tolerance_ms;
    unsigned web_fps = 0;
    unsigned osnet_interval_ms = default_osnet_interval_ms;
    unsigned osnet_queue_depth = default_osnet_queue_depth;
};

nlohmann::json runDualLive(const AppConfig& config, const DualLiveOptions& options,
                           const volatile sig_atomic_t* signal_stop);
}  // namespace yolo::live
