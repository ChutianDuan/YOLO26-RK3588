#pragma once

#include "config/app_config.h"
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
};

nlohmann::json runDualLive(const AppConfig& config, const DualLiveOptions& options,
                           const volatile sig_atomic_t* signal_stop);
}  // namespace yolo::live
