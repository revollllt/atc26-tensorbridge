#pragma once

#include <cuda_device_runtime_api.h>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cutlass/arch/barrier.h>

#include <tensorbridge/common/params.h>
#include <tensorbridge/common/ptx.cuh>
#include <tensorbridge/common/utils.cuh>
#include <tensorbridge/dequant/fpma.cuh>
#include <tensorbridge/epilogue/sm120.cuh>
#include <tensorbridge/layout/sm120.cuh>
#include <tensorbridge/memory/g2s.cuh>
#include <tensorbridge/mma/sm120.cuh>
#include <tensorbridge/scheduler/sm90.cuh>

namespace tensorbridge {

// SM120 (`sm_120a`) W4A8 GEMM & Grouped MoE kernel:
//   - Weight: NVFP4 (E2M1 + per-16 E4M3 scale + FP32 global scale), dequantized in registers via TensorBridge
//     (`exact` or `fpma`) directly into SM120 `m16n8k32` operand A.
//   - Activation:
//       * `kIsMXFP8 == true`:  MXFP8 (FP8 E4M3 + per-32 UE8M0 scale, ModelOpt convention), scaled natively in
//                              hardware via `mma.sync.aligned.kind::mxf8f6f4.block_scale` (single FP32 accum!).
//       * `kIsMXFP8 == false`: g128 FP8 (FP8 E4M3 + per-128 FP32 scale), using the same full-rate
//                              `kind::mxf8f6f4.block_scale` instruction with unit scale (0x7F) + K=128 FP32 promotion.
//   - SMEM stage count: pass `kNumStagesArg == 0` to auto-compute from SM120 SMEM budget (`layout::sm120_auto_num_stages`),
//     or pass an explicit positive integer for autotuning.
template <uint32_t SHAPE_N, uint32_t SHAPE_K, uint32_t OUTPUT_N, uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t kNumStagesArg, uint32_t kNumCtasPerSm, uint32_t kNumMathWarps, bool kUseStreamK,
          bool kMFastTileOrder, bool kScaleMMajor, bool kExactBridge, bool kIsMXFP8,
          GroupedLayout kLayout = GroupedLayout::kDense, uint32_t kNumExperts = 0,
          bool kFuseSwiGlu = false, uint32_t kSmemPerSm = layout::kSm120SmemPerSm>
__global__ __launch_bounds__(
    32 * (kNumMathWarps + (kLayout == GroupedLayout::kIndexed ? 4 : (kUseStreamK ? 2 : 1))),
    kNumCtasPerSm)
void sm120_w4a8(const __grid_constant__ GemmParams params) {
    static_assert(BLOCK_M % 8 == 0 && BLOCK_M >= 8 && BLOCK_M <= 128, "Invalid SM120 token tile");
    static_assert(BLOCK_N == 128 || BLOCK_N == 256, "A CTA computes one or two 128-channel tiles");
    static_assert(SHAPE_N % BLOCK_N == 0 && SHAPE_K % 128 == 0, "N and K must be multiples of the tile");
    static_assert(OUTPUT_N % 8 == 0 && OUTPUT_N <= SHAPE_N && SHAPE_N - OUTPUT_N < 128, "D has the weight's N columns");
    static_assert(kLayout == GroupedLayout::kDense || OUTPUT_N == SHAPE_N, "Grouped weights are multiples of 128");
    static_assert(kNumMathWarps == 4 || kNumMathWarps == 8, "4 or 8 math warps per CTA");
    static_assert(kNumCtasPerSm >= 1 && kNumCtasPerSm <= (kNumMathWarps == 8 ? 2 : 4), "Invalid CTAs per SM");

    constexpr bool kIndexed = kLayout == GroupedLayout::kIndexed;
    constexpr bool kGrouped = kLayout != GroupedLayout::kDense;
    static_assert(!kGrouped || !kUseStreamK, "Grouped kernels do not split K");
    static_assert(!kFuseSwiGlu || (!kIndexed && !kUseStreamK && OUTPUT_N % BLOCK_N == 0 &&
                                   ((kIsMXFP8 && BLOCK_N == 128 && kNumMathWarps == 4) || BLOCK_N == 256)),
                  "Fused SwiGLU requires non-indexed, non-Stream-K, and (MXFP8 BN=128 4-warp) or BN=256");

    constexpr uint32_t BLOCK_K = 128;
    using Storage = layout::Sm120Storage<BLOCK_M, BLOCK_N, kNumStagesArg, kNumCtasPerSm, kLayout, kNumExperts, kSmemPerSm>;
    constexpr uint32_t kNumStages = Storage::kNumStages;
    static_assert(kNumStages >= 2 && kNumStages <= 16, "Insufficient SMEM for >=2 stages");

    constexpr uint32_t kNumMathThreads = 32 * kNumMathWarps;
    constexpr uint32_t kNumProducerWarps = kIndexed ? 4 : (kUseStreamK ? 2 : 1);
    constexpr uint32_t kTilesN = Storage::kTilesN;
    constexpr uint32_t kHalvesPerTile = 8 / kNumMathWarps;  // 2 for 4 warps, 1 for 8 warps
    constexpr uint32_t kNumSubTiles = kTilesN * kHalvesPerTile;
    constexpr uint32_t kOutputRows = Storage::kOutputRows;
    constexpr uint32_t kNumKIters = 4;  // BLOCK_K / 32
    constexpr uint32_t kNumMSlices = BLOCK_M / 8;
    constexpr uint32_t kNumAccum = kNumMSlices * 4;
    constexpr uint32_t kNumM32 = math::ceil_div(BLOCK_M, 32);
    constexpr uint32_t kTmaBytesPerStage = BLOCK_M * 128 + kTilesN * (Storage::kTileBytesB + Storage::kTileBytesSFB);
    constexpr uint32_t kMathBarrier = 1;
    constexpr uint32_t kGatherBarrier = 2, kNumGatherThreads = 96;

    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = threadIdx.x % 32;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto &smem = *reinterpret_cast<Storage *>(smem_buffer);

    auto scheduler = sched::make_scheduler<SHAPE_N, SHAPE_K, BLOCK_M, BLOCK_N, BLOCK_K, kMFastTileOrder, kUseStreamK,
                                           false, kLayout, kNumExperts>(params, smem);
    using Tile = typename decltype(scheduler)::Tile;
    Tile tile;

    // Initialize smem.sfa to unit scale (0x7F7F7F7F for MXFP8, 0.0f for g128) so OOB padded rows never see UE8M0 NaN.
    {
        const uint32_t init_sfa = kIsMXFP8 ? mma::sm120::kUnitScale : 0u;
        const uint32_t total_threads = 32 * (kNumMathWarps + kNumProducerWarps);
        for (uint32_t idx = threadIdx.x; idx < kNumStages * BLOCK_M; idx += total_threads) {
            smem.sfa[idx / BLOCK_M][idx % BLOCK_M] = init_sfa;
        }
    }

    // Load routing on math warp 0 in parallel with TMA warp's barrier initialization.
    if constexpr (kGrouped) {
        if (warp_idx == 0) {
            cudaGridDependencySynchronize();
            scheduler.load_routing(params.expert_offsets, params.expert_counts, params.num_tokens_padded);
        }
    }

    if (warp_idx == kNumMathWarps && cute::elect_one_sync()) {
        if constexpr (!kIndexed) {
            cute::prefetch_tma_descriptor(reinterpret_cast<const cute::TmaDescriptor *>(&params.tensor_map_a));
        }
        cute::prefetch_tma_descriptor(reinterpret_cast<const cute::TmaDescriptor *>(&params.tensor_map_b));
        cute::prefetch_tma_descriptor(reinterpret_cast<const cute::TmaDescriptor *>(&params.tensor_map_sfb));
        if constexpr (!kFuseSwiGlu) {
            cute::prefetch_tma_descriptor(reinterpret_cast<const cute::TmaDescriptor *>(&params.tensor_map_d));
        }

        for (uint32_t s = 0; s < kNumStages; s++) {
            smem.full_barriers[s]->init(kIndexed ? 1 + kNumGatherThreads : 1 + 32);
            smem.empty_barriers[s]->init(kNumMathWarps);
        }
        if constexpr (kGrouped) {
            smem.routing_ready->init(kIndexed ? 1 : 32);
        }
        if constexpr (kIndexed) {
            smem.rows_consumed[0]->init(kNumMathThreads);
            smem.rows_consumed[1]->init(kNumMathThreads);
        }

        cutlass::arch::fence_barrier_init();
        cutlass::arch::fence_view_async_shared();
    }

    __syncthreads();
    cudaGridDependencySynchronize();

    // Math warp 0 finalizes the grouped prefix sum into `smem.routing_ready`.
    if constexpr (kGrouped) {
        if (warp_idx == 0) scheduler.prepare();
    }

    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&]() {
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathWarps) {
        const uint32_t prod_warp_idx = warp_idx - kNumMathWarps;
        if (prod_warp_idx == 0) {
            // TMA producer warp
            scheduler.wait_ready();
            uint32_t capacity = 0;
            if constexpr (kLayout == GroupedLayout::kMasked) capacity = params.shape_m / kNumExperts;
            const auto *sfa_u32 = reinterpret_cast<const uint32_t *>(params.sfa);
            while (scheduler.get_next_block(tile)) {
                const uint32_t m_idx = tile.row_begin;
                uint64_t tile_sfa_base = 0;
                if constexpr (!kIndexed) {
                    if constexpr (kLayout == GroupedLayout::kMasked) {
                        tile_sfa_base = tile.expert_id * params.sfa_stride_expert +
                                        static_cast<uint64_t>(m_idx - tile.expert_id * capacity) * params.sfa_stride_m;
                    } else {
                        tile_sfa_base = static_cast<uint64_t>(m_idx) * params.sfa_stride_m;
                    }
                }
                const uint32_t tile_valid_rows = tile.row_end - m_idx;
                #pragma unroll 2
                for (uint32_t k_block = 0; k_block < tile.num_k_blocks; k_block++) {
                    smem.empty_barriers[stage_idx]->wait(phase ^ 1u);
                    const uint32_t k_block_idx = tile.k_block_idx + k_block;

                    if (cute::elect_one_sync()) {
                        if constexpr (!kIndexed) {
                            g2s::load_activations(params, smem, stage_idx, k_block_idx, m_idx);
                        }
                        g2s::load_weights<SHAPE_N, SHAPE_K>(params, smem, stage_idx, k_block_idx, tile.n_block_idx,
                                                            tile.expert_id);
                        smem.full_barriers[stage_idx]->arrive_and_expect_tx(
                            kTmaBytesPerStage - (kIndexed ? BLOCK_M * 128 : 0));
                    }

                    if constexpr (!kIndexed) {
                        const uint64_t k_sfa_base =
                            tile_sfa_base + static_cast<uint64_t>(k_block_idx) * params.sfa_stride_k;
                        for (uint32_t i = 0; i < math::ceil_div(BLOCK_M, 32); i++) {
                            const uint32_t token = i * 32 + lane_idx;
                            if (token >= BLOCK_M) continue;
                            const uint64_t offset = k_sfa_base + static_cast<uint64_t>(token) * params.sfa_stride_m;
                            ptx::cp_async_load_pred(sfa_u32 + offset, smem.sfa[stage_idx] + token,
                                                    token < tile_valid_rows);
                        }
                        ptx::cp_async_arrive(smem.full_barriers[stage_idx]);
                    }
                    advance_pipeline();
                }
            }
            cudaTriggerProgrammaticLaunchCompletion();
        } else if constexpr (kIndexed) {
            scheduler.wait_ready();
            g2s::Gather<SHAPE_K, kNumGatherThreads, kGatherBarrier> gather(threadIdx.x - kNumMathThreads - 32);
            const auto *sfa_u32 = reinterpret_cast<const uint32_t *>(params.sfa);
            uint32_t tile_count = 0;
            while (scheduler.get_next_block(tile)) {
                const uint32_t buffer = tile_count % 2, buffer_phase = (tile_count / 2) & 1;
                smem.rows_consumed[buffer]->wait(buffer_phase ^ 1);
                gather.load_routes(params, smem, tile.row_begin, buffer);
                #pragma unroll 2
                for (uint32_t k_block = 0; k_block < tile.num_k_blocks; k_block++) {
                    smem.empty_barriers[stage_idx]->wait(phase ^ 1u);
                    const uint32_t k_index = tile.k_block_idx + k_block;
                    gather.load_activations(params, smem, stage_idx, k_index, buffer);
                    const uint32_t gather_thread = threadIdx.x - kNumMathThreads - 32;
                    for (uint32_t row = gather_thread; row < BLOCK_M; row += kNumGatherThreads) {
                        const uint32_t input_row = smem.input_rows[buffer][row];
                        const uint64_t offset = static_cast<uint64_t>(input_row) * params.sfa_stride_m +
                                                static_cast<uint64_t>(k_index) * params.sfa_stride_k;
                        ptx::cp_async_load_pred(sfa_u32 + offset, smem.sfa[stage_idx] + row,
                                                input_row < params.shape_m);
                    }
                    ptx::cp_async_arrive(smem.full_barriers[stage_idx]);
                    advance_pipeline();
                }
                tile_count++;
            }
        } else if constexpr (kUseStreamK) {
            if (prod_warp_idx == 1) {
                epilogue::zero_stream_k_tiles<OUTPUT_N, BLOCK_M, BLOCK_N>(
                    scheduler, static_cast<nv_bfloat16 *>(params.d), params.locks);
            }
        }
    } else {
        // Math warps (4 or 8 warps)
        const uint32_t r_0 = lane_idx / 4 + (warp_idx % 4) * 16 + (warp_idx / 4) * 64;
        const uint32_t sf_tok_in_32 = (lane_idx % 4) * 8 + (lane_idx / 4);

        uint32_t packed[kNumSubTiles][kNumKIters][2];
        uint32_t scale_rows[kNumSubTiles][4];
        // Double-buffered dequantized A fragments so `dequant(k+1)` overlaps with `mma(k)`.
        uint32_t fragment[2][kNumSubTiles][4];
        float final_accum[kNumSubTiles][kNumAccum];
        // For MXFP8 (`kIsMXFP8 == true`), `mma_mxf8_16x8x32` accumulates directly into `final_accum` -> zero extra regs!
        // For g128 FP8 (`kIsMXFP8 == false`), `k_accum` holds one K=128 block before FP32 scale promotion.
        float k_accum[kIsMXFP8 ? 1 : kNumSubTiles][kIsMXFP8 ? 1 : kNumAccum];

        auto load_weights_pair = [&](uint32_t stage, uint32_t k) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumSubTiles; i++) {
                const uint32_t half = i % kHalvesPerTile, tile_n = i / kHalvesPerTile;
                fpma::load_weights_pair(smem.b[stage] + tile_n * Storage::kTileBytesB, k, threadIdx.x + half * 128,
                                        packed[i][k], packed[i][k + 1]);
                if (k == 0) {
                    fpma::load_scale_rows(smem.sfb[stage] + tile_n * Storage::kTileBytesSFB, r_0 + half * 64,
                                          scale_rows[i]);
                }
            }
        };

        auto dequant_k = [&](uint32_t k, uint32_t buf) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumSubTiles; i++) {
                uint32_t scales[4];
                fpma::scale_bytes(scale_rows[i], k, scales);
                fpma::dequant<kExactBridge>(packed[i][k], scales, fragment[buf][i]);
            }
        };

        uint32_t full_phases = 0;
        auto wait_full = [&](uint32_t stage) {
            smem.full_barriers[stage]->wait((full_phases >> stage) & 1u);
            full_phases ^= 1u << stage;
        };

        // Run one k32 step across all M slices & N subtiles using compile-time `kBidB` for PTX immediate,
        // software-pipelining `ldmatrix.x4` (mp+1) ahead of `mma` (mp) and overlapping `dequant(k+1)` when `k < 3`.
        auto run_k_step = [&](auto k_const, uint32_t stage, const uint32_t *sfb_regs, bool is_first_k_of_tile) {
            constexpr uint16_t k = decltype(k_const)::value;
            constexpr uint32_t cur_buf = k & 1u;
            constexpr uint32_t nxt_buf = cur_buf ^ 1u;
            constexpr uint32_t kNumMPairs = BLOCK_M / 16;
            const uint8_t *smem_a_stage = smem.a[stage];

            if constexpr (kNumMPairs > 0) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                mma::sm120::ldmatrix_b_x4(smem_a_stage, 0, k, lane_idx, b0_0, b1_0, b0_1, b1_1);
                #pragma unroll
                for (uint32_t mp = 0; mp < kNumMPairs; mp++) {
                    uint32_t nb0_0 = 0, nb1_0 = 0, nb0_1 = 0, nb1_1 = 0;
                    if constexpr (kNumMPairs > 1) {
                        if (mp + 1 < kNumMPairs) {
                            mma::sm120::ldmatrix_b_x4(smem_a_stage, mp + 1, k, lane_idx, nb0_0, nb1_0, nb0_1, nb1_1);
                        }
                    }
                    // Overlap dequant of next k32 iteration with the final M-pair MMAs (or only pair when BM==16).
                    if constexpr (k < 3) {
                        if (mp == kNumMPairs - 1) dequant_k(k + 1, nxt_buf);
                    }
                    const uint32_t ms0 = mp * 2;
                    const uint32_t ms1 = mp * 2 + 1;
                    if constexpr (kIsMXFP8) {
                        const uint32_t sfb = sfb_regs[ms0 / 4];
                        const uint32_t tid0 = ms0 & 3u;
                        const uint32_t tid1 = ms1 & 3u;
                        const bool accum_flag = !is_first_k_of_tile || (k != 0);
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSubTiles; i++) {
                            mma::sm120::mma_mxf8_16x8x32_tid<k>(tid0, final_accum[i] + ms0 * 4, fragment[cur_buf][i],
                                                                b0_0, b1_0, sfb, accum_flag);
                            mma::sm120::mma_mxf8_16x8x32_tid<k>(tid1, final_accum[i] + ms1 * 4, fragment[cur_buf][i],
                                                                b0_1, b1_1, sfb, accum_flag);
                        }
                    } else {
                        const bool accum_flag = (k != 0);
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSubTiles; i++) {
                            mma::sm120::mma_mxf8_16x8x32<0, 0>(k_accum[i] + ms0 * 4, fragment[cur_buf][i], b0_0, b1_0,
                                                               mma::sm120::kUnitScale, accum_flag);
                            mma::sm120::mma_mxf8_16x8x32<0, 0>(k_accum[i] + ms1 * 4, fragment[cur_buf][i], b0_1, b1_1,
                                                               mma::sm120::kUnitScale, accum_flag);
                        }
                    }
                    b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                }
            }
            // Trailing 8-token slice when BLOCK_M % 16 != 0 (e.g., BM = 8, 24, 40, 56).
            if constexpr (BLOCK_M % 16 != 0) {
                constexpr uint32_t ms = BLOCK_M / 8 - 1;
                uint32_t b0, b1;
                mma::sm120::ldmatrix_b_x2(smem_a_stage, ms, k, lane_idx, b0, b1);
                if constexpr (kNumMPairs == 0 && k < 3) {
                    dequant_k(k + 1, nxt_buf);
                }
                if constexpr (kIsMXFP8) {
                    const uint32_t sfb = sfb_regs[ms / 4];
                    const bool accum_flag = !is_first_k_of_tile || (k != 0);
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumSubTiles; i++) {
                        mma::sm120::mma_mxf8_16x8x32<k, ms & 3u>(final_accum[i] + ms * 4, fragment[cur_buf][i], b0, b1,
                                                                 sfb, accum_flag);
                    }
                } else {
                    const bool accum_flag = (k != 0);
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumSubTiles; i++) {
                        mma::sm120::mma_mxf8_16x8x32<0, 0>(k_accum[i] + ms * 4, fragment[cur_buf][i], b0, b1,
                                                           mma::sm120::kUnitScale, accum_flag);
                    }
                }
            }
        };

        scheduler.wait_ready();
        Tile next_tile;
        bool has_next = scheduler.get_next_block(next_tile);
        while (has_next) {
            tile = next_tile;
            if constexpr (kGrouped && !kIndexed) has_next = scheduler.get_next_block(next_tile);

            if constexpr (!kIsMXFP8) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumSubTiles; i++) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAccum; j++) final_accum[i][j] = 0.0f;
                }
            }
            const float global_scale = params.global_scale[tile.expert_id];

            wait_full(stage_idx);
            load_weights_pair(stage_idx, 0);

            bool first_k_block = true;
            stage_idx = for_each_ring_slot<kNumStages>(stage_idx, tile.num_k_blocks, [&](uint32_t stage,
                                                                                        uint32_t k_blocks_left) {
                const bool has_next_k_block = k_blocks_left > 1;
                const uint32_t next_stage = (stage + 1) % kNumStages;

                uint32_t sfb_regs[kNumM32];
                if constexpr (kIsMXFP8) {
                    #pragma unroll
                    for (uint32_t m32 = 0; m32 < kNumM32; m32++) {
                        const uint32_t tok = m32 * 32 + sf_tok_in_32;
                        sfb_regs[m32] = (tok < BLOCK_M) ? smem.sfa[stage][tok] : mma::sm120::kUnitScale;
                    }
                }

                // Prologue: dequant k=0 into buf 0 and prefetch packed weights for k=2,3 before entering k=0..3.
                dequant_k(0, 0);
                load_weights_pair(stage, 2);

                run_k_step(cute::Int<0>{}, stage, sfb_regs, first_k_block);
                run_k_step(cute::Int<1>{}, stage, sfb_regs, first_k_block);
                run_k_step(cute::Int<2>{}, stage, sfb_regs, first_k_block);
                run_k_step(cute::Int<3>{}, stage, sfb_regs, first_k_block);

                if constexpr (!kIsMXFP8) {
                    const auto *sfa_f32 = reinterpret_cast<const float *>(smem.sfa[stage]);
                    #pragma unroll
                    for (uint32_t group = 0; group < BLOCK_M / 8; group++) {
                        const float2 block_scales =
                            *reinterpret_cast<const float2 *>(&sfa_f32[group * 8 + (lane_idx % 4) * 2]);
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSubTiles; i++) {
                            float *sum = final_accum[i] + group * 4;
                            const float *prod = k_accum[i] + group * 4;
                            sum[0] = fmaf(prod[0], block_scales.x, sum[0]);
                            sum[1] = fmaf(prod[1], block_scales.y, sum[1]);
                            sum[2] = fmaf(prod[2], block_scales.x, sum[2]);
                            sum[3] = fmaf(prod[3], block_scales.y, sum[3]);
                        }
                    }
                }

                if (cute::elect_one_sync()) smem.empty_barriers[stage]->arrive();
                __syncwarp();

                if (has_next_k_block) {
                    wait_full(next_stage);
                    load_weights_pair(next_stage, 0);
                }
                first_k_block = false;
            });

            // Epilogue: fused SwiGLU+(MXFP8|g128 FP8), or BF16 store via stmatrix + TMA / row store.
            if constexpr (kFuseSwiGlu) {
                if constexpr (kIsMXFP8) {
                    epilogue::store_swiglu_mxfp8<OUTPUT_N, BLOCK_M, kNumMathThreads, kMathBarrier, kHalvesPerTile>(
                        params, smem, tile, global_scale, final_accum, r_0);
                } else {
                    epilogue::store_swiglu_fp8_g128<OUTPUT_N, BLOCK_M, kNumMathThreads, kMathBarrier, kHalvesPerTile>(
                        params, smem, tile, global_scale, final_accum, r_0);
                }
            } else {
                const uint32_t m_idx = tile.row_begin, n_idx = tile.n_block_idx * BLOCK_N;
                const uint32_t num_tokens = min(tile.row_end - tile.row_begin, BLOCK_M);
                constexpr bool kStorePartialFromRegs = kGrouped && !kIndexed && BLOCK_M == 8;
                if (kStorePartialFromRegs && num_tokens < BLOCK_M) {
                    auto *output = static_cast<nv_bfloat16 *>(params.d);
                    const uint32_t token = 2 * (lane_idx % 4);
                    for (uint32_t i = 0; i < kNumSubTiles; i++) {
                        for (uint32_t r = 0; r < 2; r++) {
                            const nv_bfloat162 rounded = __float22bfloat162_rn(make_float2(
                                final_accum[i][2 * r] * global_scale, final_accum[i][2 * r + 1] * global_scale));
                            nv_bfloat16 *column = output + static_cast<uint64_t>(m_idx + token) * OUTPUT_N + n_idx +
                                                  (i / kHalvesPerTile) * 128 + (i % kHalvesPerTile) * 64 + r_0 + 8 * r;
                            if (token < num_tokens) column[0] = rounded.x;
                            if (token + 1 < num_tokens) column[OUTPUT_N] = rounded.y;
                        }
                    }
                } else {
                    float2 token_scales[kOutputRows / 8];
                    #pragma unroll
                    for (uint32_t group = 0; group < kOutputRows / 8; group++) {
                        token_scales[group] = make_float2(global_scale, global_scale);
                    }
                    const auto *smem_d = reinterpret_cast<const int4 *>(smem.d);
                    for (uint32_t chunk = 0; chunk < BLOCK_M / kOutputRows; chunk++) {
                        cute::tma_store_wait<0>();
                        cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);

                        if (chunk == 0 && !tile.is_full_depth()) {
                            ptx::gmem_lock_acquire<kNumMathThreads, kMathBarrier>(&params.locks[tile.lock_idx], -1);
                        }

                        for (uint32_t i = 0; i < kNumSubTiles; i++) {
                            auto *box = reinterpret_cast<nv_bfloat16 *>(smem.d[i / kHalvesPerTile]) +
                                        (i % kHalvesPerTile) * kOutputRows * 64;
                            epilogue::write_stsm<kOutputRows>(box, final_accum[i], token_scales, chunk);
                        }
                        cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);

                        if constexpr (kIndexed) {
                            epilogue::store_rows<OUTPUT_N, BLOCK_N, kOutputRows, kNumMathThreads>(
                                smem_d, static_cast<nv_bfloat16 *>(params.d), smem.row_ids[tile.route_buffer], 0, n_idx,
                                params.num_routes, chunk);
                        } else if constexpr (kGrouped) {
                            if (num_tokens == BLOCK_M) {
                                cute::tma_store_fence();
                                epilogue::store_tma<BLOCK_N, kOutputRows>(smem_d, &params.tensor_map_d, m_idx, n_idx,
                                                                          false, chunk);
                            } else {
                                epilogue::store_rows<OUTPUT_N, BLOCK_N, kOutputRows, kNumMathThreads>(
                                    smem_d, static_cast<nv_bfloat16 *>(params.d), nullptr, m_idx, n_idx, num_tokens,
                                    chunk);
                            }
                        } else {
                            cute::tma_store_fence();
                            epilogue::store_tma<BLOCK_N, kOutputRows>(smem_d, &params.tensor_map_d, m_idx, n_idx,
                                                                      !tile.is_full_depth(), chunk);
                        }
                    }
                    cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);
                    if (!tile.is_full_depth() && warp_idx == 0 && cute::elect_one_sync()) {
                        ptx::gmem_lock_increment(&params.locks[tile.lock_idx]);
                    }
                    if constexpr (kIndexed) smem.rows_consumed[tile.route_buffer]->arrive();
                }
            }
            if constexpr (!(kGrouped && !kIndexed)) has_next = scheduler.get_next_block(next_tile);
        }
        cute::tma_store_wait<0>();
    }

    __syncthreads();
}

}  // namespace tensorbridge
