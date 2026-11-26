#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "config.hpp"

// Config selection, SMEM accounting, and automatic stage computation for SM120 (`sm_120a`, e.g., NVIDIA RTX 6000D:
// 156 SMs, 112 MB L2, 100 KiB SMEM/SM, 99 KiB opt-in SMEM/CTA).
// Mirrors `layout::sm120_auto_num_stages` and `layout::Sm120Storage` in `include/tensorbridge/layout/sm120.cuh`.

namespace tensorbridge::sm120 {

constexpr int64_t kSmemPerSm = 102400;
constexpr int64_t kOptinSmem = 101376;
constexpr int64_t kDriverReserve = 1024;
constexpr int64_t kMaxAutoStages = 8;

inline int64_t output_rows_for(int64_t block_m) {
    return block_m > 64 ? (block_m / 2) : block_m;
}

inline int64_t auto_num_stages(int64_t block_m, int64_t block_n, int64_t ctas_per_sm,
                               GroupedLayout layout = GroupedLayout::Dense, int64_t num_experts = 0,
                               int64_t smem_optin = kOptinSmem) {
    const int64_t tiles_n = block_n / 128;
    const int64_t out_rows = output_rows_for(block_m);
    const int64_t stage_bytes = block_m * 128 + tiles_n * (128 * 64 + 8 * 128) + block_m * 4;
    const int64_t d_bytes = tiles_n * out_rows * 128 * 2;
    const int64_t routing_bytes =
        layout == GroupedLayout::Dense ? 0
        : (layout == GroupedLayout::Indexed ? (16 * block_m + 128) : (12 * num_experts + 256));
    const int64_t smem_per_sm = smem_optin + kDriverReserve;
    const int64_t per_cta_cap = std::max<int64_t>(0, smem_per_sm / std::max<int64_t>(1, ctas_per_sm) - kDriverReserve);
    const int64_t budget = std::min<int64_t>(per_cta_cap, smem_optin);
    const int64_t fixed_bytes = d_bytes + routing_bytes + 1024;
    if (budget <= fixed_bytes) return 0;
    const int64_t raw = (budget - fixed_bytes) / stage_bytes;
    return std::min<int64_t>(raw, kMaxAutoStages);
}

inline int64_t get_smem_bytes(const GemmConfig &config, int64_t num_experts = 0,
                              GroupedLayout layout = GroupedLayout::Dense, int64_t smem_optin = kOptinSmem) {
    const int64_t stages = config.num_stages > 0
                               ? config.num_stages
                               : auto_num_stages(config.block_m, config.block_n, config.ctas_per_sm, layout,
                                                 num_experts, smem_optin);
    const int64_t tiles_n = config.block_n / 128;
    const int64_t out_rows = output_rows_for(config.block_m);
    const int64_t stage_bytes = config.block_m * 128 + tiles_n * (128 * 64 + 8 * 128) + config.block_m * 4;
    const int64_t data = stages * stage_bytes + tiles_n * out_rows * 128 * 2;
    const int64_t ring = ceil_div(data, 128) * 128 + ceil_div(2 * stages * 8, 128) * 128;
    if (layout == GroupedLayout::Dense) return ceil_div(ring, 1024) * 1024;
    const int64_t routing = layout == GroupedLayout::Indexed ? 16 * config.block_m + 32 : 12 * num_experts + 144;
    return ceil_div(ring + ceil_div(routing, 128) * 128, 1024) * 1024;
}

inline const char *illegal_reason(const GemmConfig &config, const GemmDesc &desc) {
    if (desc.num_experts && config.use_stream_k) return "grouped GEMM does not support Stream-K";
    if (config.use_stream_k && desc.k < 256) return "Stream-K needs at least two K blocks per tile";
    if (config.block_k != 128) return "SM120 kernel uses block_k=128";
    if (config.block_n != 128 && config.block_n != 256) return "SM120 kernel uses block_n in {128, 256}";
    if (desc.n % config.block_n != 0 || desc.k % 128 != 0) return "block must divide N and K";
    if (config.block_m < 8 || config.block_m > 128 || config.block_m % 8 != 0) return "invalid SM120 block_m";
    if (config.block_m > 64 && (config.block_m / 2) % 8 != 0) return "SM120 block_m > 64 must be a multiple of 16";
    if (config.math_warpgroups != 1 && config.math_warpgroups != 2) return "math_warpgroups must be 1 (4w) or 2 (8w)";
    const int64_t max_ctas = config.math_warpgroups == 2 ? 2 : 4;
    if (config.ctas_per_sm < 1 || config.ctas_per_sm > max_ctas) return "invalid ctas_per_sm for math_warpgroups";
    const int64_t optin = desc.smem_bytes > 0 ? desc.smem_bytes : kOptinSmem;
    const int64_t stages = config.num_stages > 0
                               ? config.num_stages
                               : auto_num_stages(config.block_m, config.block_n, config.ctas_per_sm, desc.layout,
                                                 desc.num_experts, optin);
    if (stages < 2 || stages > 16) return "insufficient SMEM for >=2 stages";
    const int64_t smem = get_smem_bytes(config, desc.num_experts, desc.layout, optin);
    if (smem > optin) return "shared memory exceeds opt-in limit";
    if (config.ctas_per_sm * (smem + kDriverReserve) > optin + kDriverReserve)
        return "shared memory exceeds multi-CTA per-SM capacity";
    return nullptr;
}

inline GemmConfig select_config(const GemmDesc &desc, int64_t stream_k_override = -1) {
    const int64_t optin = desc.smem_bytes > 0 ? desc.smem_bytes : kOptinSmem;
    const bool grouped = desc.layout != GroupedLayout::Dense;
    const int64_t m_eff = grouped && desc.num_experts > 0
                              ? std::max<int64_t>(1, ceil_div(desc.m, desc.num_experts))
                              : std::max<int64_t>(1, desc.m);

    // Choose BM to fit m_eff tightly while maximizing 156-SM wave parallelism on RTX 6000D.
    int64_t block_m = 64;
    if (m_eff <= 8) block_m = 8;
    else if (m_eff <= 16) block_m = 16;
    else if (m_eff <= 24) block_m = 24;
    else if (m_eff <= 32) block_m = 32;
    else if (m_eff <= 48) block_m = 48;
    else if (m_eff <= 96) block_m = 64;
    else block_m = 128;

    // On 156 SMs + 99 KiB SMEM, BN=128 gives 2x wave parallelism over BN=256 and leaves room for >=3 stages.
    const int64_t block_n = 128;

    // 4 math warps (math_warpgroups=1, 160 threads) at small/medium M allows 2 CTAs/SM without register spill;
    // 8 math warps (math_warpgroups=2, 288 threads) at large M maximizes MMA issue throughput.
    int64_t math_wg = (block_m <= 32) ? 1 : 2;
    int64_t ctas_per_sm = (block_m <= 32) ? 2 : 1;

    // Verify auto stages fits >=2; if not, drop to 1 CTA/SM.
    int64_t stages = auto_num_stages(block_m, block_n, ctas_per_sm, desc.layout, desc.num_experts, optin);
    if (stages < 2 && ctas_per_sm > 1) {
        ctas_per_sm = 1;
        stages = auto_num_stages(block_m, block_n, ctas_per_sm, desc.layout, desc.num_experts, optin);
    }
    if (stages < 2 && block_m > 64) {
        block_m = 64;
        stages = auto_num_stages(block_m, block_n, ctas_per_sm, desc.layout, desc.num_experts, optin);
    }

    bool use_stream_k = false;
    if (!grouped && desc.k >= 256) {
        if (stream_k_override == 1) {
            use_stream_k = true;
        } else if (stream_k_override < 0) {
            const int64_t tiles = ceil_div(desc.m, block_m) * (desc.n / block_n);
            const int64_t total_ctas = desc.num_sms * ctas_per_sm;
            // Split K when DP tiles underfill the 156-SM wave.
            use_stream_k = tiles < total_ctas || (tiles % total_ctas != 0 && tiles < 4 * total_ctas);
        }
    }

    GemmConfig cfg;
    cfg.block_m = block_m;
    cfg.num_stages = stages;  // explicit auto-computed stage count matching layout::sm120_auto_num_stages
    cfg.use_stream_k = use_stream_k;
    cfg.m_fast_tile_order = false;
    cfg.block_k = 128;
    cfg.block_n = block_n;
    cfg.ctas_per_sm = ctas_per_sm;
    cfg.stream_k_aligned = false;
    cfg.math_warpgroups = math_wg;
    return cfg;
}

inline std::vector<GemmConfig> all_legal_configs(const GemmDesc &desc) {
    std::vector<GemmConfig> out;
    const int64_t optin = desc.smem_bytes > 0 ? desc.smem_bytes : kOptinSmem;
    const int64_t bms[] = {8, 16, 24, 32, 48, 64, 96, 128};
    const int64_t bns[] = {128, 256};
    for (int64_t bn : bns) {
        if (desc.n % bn != 0) continue;
        for (int64_t bm : bms) {
            for (int64_t wg : {1, 2}) {
                const int64_t max_ctas = (wg == 2) ? 2 : 3;
                for (int64_t ctas = 1; ctas <= max_ctas; ctas++) {
                    const int64_t stages = auto_num_stages(bm, bn, ctas, desc.layout, desc.num_experts, optin);
                    if (stages < 2) continue;
                    for (bool sk : {false, true}) {
                        if (sk && (desc.layout != GroupedLayout::Dense || desc.k < 256)) continue;
                        GemmConfig cfg{bm, stages, sk, false, 128, bn, ctas, false, wg};
                        if (!illegal_reason(cfg, desc)) out.push_back(cfg);
                    }
                }
            }
        }
    }
    return out;
}

inline std::vector<GemmConfig> autotune_candidates(const GemmDesc &desc, int64_t count) {
    std::vector<GemmConfig> result;
    const GemmConfig base = select_config(desc, -1);
    result.push_back(base);
    for (const GemmConfig &cand : all_legal_configs(desc)) {
        if (static_cast<int64_t>(result.size()) >= count) break;
        if (cand.block_m == base.block_m && cand.block_n == base.block_n &&
            cand.ctas_per_sm == base.ctas_per_sm && cand.math_warpgroups == base.math_warpgroups &&
            cand.use_stream_k == base.use_stream_k && cand.num_stages == base.num_stages) {
            continue;
        }
        // Prioritize neighbors near base.block_m and same/adjacent ctas/wg.
        if (std::abs(cand.block_m - base.block_m) <= 32 || cand.block_n != base.block_n) {
            result.push_back(cand);
        }
    }
    return result;
}

}  // namespace tensorbridge::sm120
