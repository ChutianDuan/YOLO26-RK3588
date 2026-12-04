#pragma once

#include <nlohmann/json_fwd.hpp>

namespace yolo {
struct AppConfig;
struct FrameResult;
struct RunStats;

nlohmann::json fileFrameEvent(const AppConfig& config, const FrameResult& result);
nlohmann::json fileSummary(const AppConfig& config, const RunStats& stats, bool video);
} // namespace yolo
