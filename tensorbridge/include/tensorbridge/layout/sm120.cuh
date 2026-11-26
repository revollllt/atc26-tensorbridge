#pragma once

#include <tensorbridge/layout/sm90.cuh>

// Shared memory layout and automatic SMEM-budget stage calculation for SM120 (`sm_120a`, 100 KB SMEM/SM, 99 KB opt-in).
// Mirrored by `get_smem_bytes` and `auto_num_stages` in `csrc/heuristics/sm120.hpp`.

namespace tensorbridge::layout {

constexpr uint32_t kSm120SmemPerSm = 102400;     // 100 KiB per SM on RTX 6000D / SM120
constexpr uint32_t kSm120OptinSmem = 101376;     // 99 KiB max dynamic SMEM per CTA on SM120
constexpr uint32_t kSm120DriverReserve = 1024;   // 1 KiB driver reserve per resident CTA
constexpr uint32_t kSm120MaxAutoStages = 8;

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumCtasPerSm,
          GroupedLayout kLayout = GroupedLayout::kDense, uint32_t kNumExperts = 0,
          uint32_t kSmemPerSm = kSm120SmemPerSm, uint32_t kMaxStages = kSm120MaxAutoStages>
constexpr uint32_t sm120_auto_num_stages() {
    constexpr uint32_t kTilesN = BLOCK_N / 128;
    // Cap epilogue staging to <=64 rows while evenly dividing BLOCK_M (80->40, 96->48, 112->56, 128->64).
    constexpr uint32_t kOutputRows = BLOCK_M > 64 ? (BLOCK_M / 2) : BLOCK_M;
    // Per-stage bytes: A (BM*128) + B (tilesN*128*64) + SFB (tilesN*8*128) + SFA (BM*4).
    // Both MXFP8 (4x uint8 UE8M0) and g128 FP8 (1x float32) use exactly 4 bytes per token per K=128 block.
    constexpr uint32_t kStageBytes = BLOCK_M * 128 + kTilesN * (128 * 64 + 8 * 128) + BLOCK_M * 4;
    constexpr uint32_t kDBytes = kTilesN * kOutputRows * 128 * sizeof(nv_bfloat16);
    constexpr uint32_t kRoutingBytes =
        kLayout == GroupedLayout::kDense
            ? 0
            : (kLayout == GroupedLayout::kIndexed ? (16 * BLOCK_M + 128) : (12 * kNumExperts + 256));
    constexpr uint32_t kPerCtaCap =
        (kSmemPerSm / kNumCtasPerSm > kSm120DriverReserve) ? (kSmemPerSm / kNumCtasPerSm - kSm120DriverReserve) : 0;
    constexpr uint32_t kBudget = kPerCtaCap < kSm120OptinSmem ? kPerCtaCap : kSm120OptinSmem;
    // Account for 1024B alignment of `a`, 128B alignment of barriers, and routing tail padding.
    constexpr uint32_t kFixedBytes = kDBytes + kRoutingBytes + 1024;
    if constexpr (kBudget <= kFixedBytes) {
        return 0;
    } else {
        constexpr uint32_t kRaw = (kBudget - kFixedBytes) / kStageBytes;
        return kRaw > kMaxStages ? kMaxStages : kRaw;
    }
}

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages_>
struct Sm120Ring {
    static constexpr uint32_t kBlockM = BLOCK_M;
    static constexpr uint32_t kBlockN = BLOCK_N;
    static constexpr uint32_t kBlockK = 128;
    static constexpr uint32_t kNumStages = kNumStages_;
    static constexpr bool kBlockScales = true;
    static constexpr uint32_t kKBlocks = 1;
    static constexpr uint32_t kTilesN = BLOCK_N / 128;
    static constexpr uint32_t kOutputRows = BLOCK_M > 64 ? (BLOCK_M / 2) : BLOCK_M;
    static constexpr uint32_t kKBlockBytesA = BLOCK_M * 128;
    static constexpr uint32_t kTileBytesB = 128 * 64;
    static constexpr uint32_t kTileBytesSFB = 8 * 128;

    // 1024B alignment guarantees `(smem_a_stage / 128) % 8 == 0` for 128B-swizzled TMA & ldmatrix,
    // and keeps `d` 1024B-aligned for `stmatrix` + 128B-swizzled TMA store.
    alignas(1024) uint8_t a[kNumStages][BLOCK_M * 128];
    uint8_t b[kNumStages][kTilesN * kTileBytesB];
    uint8_t sfb[kNumStages][kTilesN * kTileBytesSFB];
    uint8_t d[kTilesN][kOutputRows * 128 * sizeof(nv_bfloat16)];
    // Holds either 4x uint8 UE8M0 packed in uint32_t (MXFP8) or float32 (g128 FP8), 4 B per token per stage.
    uint32_t sfa[kNumStages][BLOCK_M];

    alignas(128) BarrierWord full_barriers[kNumStages];
    BarrierWord empty_barriers[kNumStages];
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStagesArg, uint32_t kNumCtasPerSm,
          GroupedLayout kLayout = GroupedLayout::kDense, uint32_t kNumExperts = 0,
          uint32_t kSmemPerSm = kSm120SmemPerSm>
struct Sm120Storage
    : Sm120Ring<BLOCK_M, BLOCK_N,
                (kNumStagesArg > 0
                     ? kNumStagesArg
                     : sm120_auto_num_stages<BLOCK_M, BLOCK_N, kNumCtasPerSm, kLayout, kNumExperts, kSmemPerSm>())>,
      Routing<kLayout, BLOCK_M, kNumExperts> {};

}  // namespace tensorbridge::layout
