#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <utility>
#include <vector>

namespace yolo {

// 按指定分辨率向上取整，末桶只记录溢出次数，不把上界当作实际分位值。
template <size_t MaxMs, size_t BinsPerMs = 1> struct MillisecondHistogram {
    static_assert(MaxMs > 0 && BinsPerMs > 0);
    // 只在初始化时分配固定容量。数个大直方图叠在 ARM64 栈上会导致异常展开失败。
    MillisecondHistogram() : bins(MaxMs * BinsPerMs + 2) {}

    void add(double ms) {
        if (!std::isfinite(ms) || ms < 0) return;
        const auto index = std::min(std::ceil(ms * BinsPerMs), double(bins.size() - 1));
        ++bins[static_cast<size_t>(index)];
    }
    nlohmann::json summary() const {
        uint64_t total = 0;
        for (auto count : bins) total += count;
        nlohmann::json out = {{"count", total}, {"resolution_ms", 1.0 / BinsPerMs},
                              {"overflow", bins.back()}, {"limit_ms", MaxMs}};
        for (auto [name, q] : {std::pair{"p50", 0.50}, {"p95", 0.95}, {"p99", 0.99}}) {
            out[name] = nullptr;
            if (!total) continue;
            const auto rank = static_cast<uint64_t>(std::ceil(q * total));
            uint64_t seen = 0;
            for (size_t bin = 0; bin + 1 < bins.size(); ++bin) {
                seen += bins[bin];
                if (seen >= rank) {
                    if constexpr (BinsPerMs == 1) out[name] = bin;
                    else out[name] = double(bin) / BinsPerMs;
                    break;
                }
            }
        }
        return out;
    }

    // 文件和 V4L2 应用沿用带单位的原生 JSON 字段。
    nlohmann::json timing() const {
        const auto q = summary();
        return {{"count", q.at("count")}, {"p50_ms", q.at("p50")}, {"p95_ms", q.at("p95")},
                {"p99_ms", q.at("p99")}, {"quantile_resolution_ms", q.at("resolution_ms")},
                {"limit_ms", MaxMs}, {"overflow", q.at("overflow")}};
    }

private:
    std::vector<uint64_t> bins;
};
}  // namespace yolo
