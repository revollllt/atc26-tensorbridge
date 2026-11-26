#pragma once

#include <tensorbridge/epilogue/sm90.cuh>

// SM120 epilogue extensions: fused SwiGLU + ModelOpt-exact MXFP8 quantization (`[1, 32]` UE8M0 + FP8 E4M3).
// Supports BOTH:
//   - BLOCK_N == 128 with 4 math warps (128 math threads, 64-channel interleaved `(gate_64, up_64)`):
//       final_accum[0] = gate (0..63), final_accum[1] = up (64..127) -> 64 output channels = 2 MXFP8 groups!
//       Warps (0, 1) reduce group 0 (channels 0..31); warps (2, 3) reduce group 1 (channels 32..63).
//   - BLOCK_N == 256 with 4 or 8 math warps (128-channel interleaved `(gate_128, up_128)`):
//       final_accum[0..kHalvesPerTile-1] = gate (0..127), final_accum[kHalvesPerTile..] = up (128..255)
//       -> 128 output channels = 4 MXFP8 groups!

namespace tensorbridge::epilogue {

// Bit-exact ModelOpt MXFP8QTensor UE8M0 scale and inverse scale from per-32 amax.
CUTLASS_DEVICE void modelopt_amax_to_ue8m0_and_inv(float amax, uint8_t &ue8m0_out, float &inv_scale_out) {
    const float descale = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(descale);
    const uint32_t raw = (bits + 0x007FFFFFu) >> 23;
    const uint32_t ue8m0_u32 = (descale <= 5.877471754111438e-39f) ? 0u : (raw > 254u ? 254u : raw);
    ue8m0_out = static_cast<uint8_t>(ue8m0_u32);
    const uint32_t inv_bits = (ue8m0_u32 == 254u) ? 0x00400000u : ((254u - ue8m0_u32) << 23);
    inv_scale_out = __uint_as_float(inv_bits);
}

template <uint32_t OUTPUT_N, uint32_t BLOCK_M, uint32_t kNumMathThreads, uint32_t kMathBarrier,
          uint32_t kHalvesPerTile, uint32_t kNumSubTiles, uint32_t kNumAccum, class Storage>
CUTLASS_DEVICE void store_swiglu_mxfp8_impl(
    void *dst_fp8_ptr, uint8_t *dst_scale_base, Storage &smem,
    uint32_t m_idx, uint32_t num_tokens, uint32_t n_block_idx,
    float global_scale, float (&final_accum)[kNumSubTiles][kNumAccum], uint32_t r_0) {
    constexpr uint32_t BLOCK_N = Storage::kBlockN;
    static_assert((BLOCK_N == 128 && kNumMathThreads == 128 && kHalvesPerTile == 2 && kNumSubTiles == 2) ||
                      (BLOCK_N == 256 && kNumSubTiles == 2 * kHalvesPerTile),
                  "Fused SwiGLU+MXFP8 requires (BN=128, 4 math warps) or (BN=256, 4/8 math warps)");
    static_assert(OUTPUT_N % BLOCK_N == 0, "OUTPUT_N must be a multiple of BLOCK_N");

    constexpr uint32_t kOutChannels = BLOCK_N / 2;  // 64 (BN=128) or 128 (BN=256)
    constexpr uint32_t kInterN = OUTPUT_N / 2;
    constexpr uint32_t kNumTotalGroups = kInterN / 32;
    constexpr uint32_t kCtaGroups = kOutChannels / 32;  // 2 (BN=128) or 4 (BN=256)
    constexpr uint32_t kOutputRows = Storage::kOutputRows;
    constexpr uint32_t kNumChunks = BLOCK_M / kOutputRows;
    constexpr uint32_t kChunkGroups = kOutputRows / 8;
    constexpr uint32_t kNumMathWarps = kNumMathThreads / 32;
    // Gate/Up subtile split:
    //   BN=128 (4 warps, kNumSubTiles=2): gate is subtile 0, up is subtile 1 (kGateSubTiles = 1).
    //   BN=256 (4 or 8 warps, kNumSubTiles=2*kHalvesPerTile): gate is [0..kHalvesPerTile-1], up is [kHalvesPerTile..].
    constexpr uint32_t kGateSubTiles = kNumSubTiles / 2;
    // Row stride in SMEM: 80B (5*16B) for 64 channels, 144B (9*16B) for 128 channels -> 16B aligned & coprime to 128B.
    constexpr uint32_t kSmemRowStride = kOutChannels + 16;
    // Each math warp writes 1 amax per (gate_subtile, output_row).
    static_assert(kOutputRows * kSmemRowStride + kGateSubTiles * kNumMathWarps * kOutputRows * sizeof(float) <=
                      sizeof(smem.d),
                  "smem.d must hold MXFP8 staging tile + warp amax scratch");

    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = threadIdx.x % 32;
    const uint32_t pair_offset = (lane_idx % 4) * 2;
    const bool is_quad_leader = (lane_idx & 12) == 0;
    const uint32_t partner_warp = warp_idx ^ 1u;  // 2 warps = 32 channels = 1 MXFP8 group!

    auto *fp8_smem = reinterpret_cast<uint8_t *>(smem.d);
    auto *warp_amax = reinterpret_cast<float *>(fp8_smem + kOutputRows * kSmemRowStride);
    auto *dst_fp8_base = static_cast<uint8_t *>(dst_fp8_ptr);

    for (uint32_t chunk = 0; chunk < kNumChunks; chunk++) {
        if (chunk > 0) cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);

        // Step 1: In-register FP32 SwiGLU (`silu(gate) * up`, overwritten into `final_accum[0..kGateSubTiles-1]`)
        // + intra-warp amax across the 8 lanes (16 channels) sharing each token pair.
        for (uint32_t h = 0; h < kGateSubTiles; h++) {
            for (uint32_t tg = 0; tg < kChunkGroups; tg++) {
                const uint32_t group = chunk * kChunkGroups + tg;
                float *g_ptr = final_accum[h] + group * 4;
                const float *u_ptr = final_accum[h + kGateSubTiles] + group * 4;
                float amax0 = 0.0f, amax1 = 0.0f;
                #pragma unroll
                for (uint32_t k = 0; k < 4; k++) {
                    const float g = g_ptr[k] * global_scale;
                    const float u = u_ptr[k] * global_scale;
                    const float v = __fdividef(g, 1.0f + __expf(-g)) * u;
                    g_ptr[k] = v;
                    if (k & 1) amax1 = fmaxf(amax1, fabsf(v));
                    else amax0 = fmaxf(amax0, fabsf(v));
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 4));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 8));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 16));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 4));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 8));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 16));
                if (lane_idx < 4) {
                    const uint32_t local_r0 = tg * 8 + lane_idx * 2;
                    const uint32_t slot = (h * kNumMathWarps + warp_idx) * kOutputRows + local_r0;
                    warp_amax[slot] = amax0;
                    warp_amax[slot + 1] = amax1;
                }
            }
        }

        cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);

        // Step 2: 2-warp pair max (32 channels = 1 MXFP8 group) -> ModelOpt UE8M0 + E4M3 + bank-free STS.B32.
        for (uint32_t h = 0; h < kGateSubTiles; h++) {
            const uint32_t local_group_id = h * (kNumMathWarps / 2) + (warp_idx >> 1);
            const uint32_t global_group_id = n_block_idx * kCtaGroups + local_group_id;
            const bool is_group_leader_warp = (warp_idx & 1u) == 0;

            for (uint32_t tg = 0; tg < kChunkGroups; tg++) {
                const uint32_t group = chunk * kChunkGroups + tg;
                const uint32_t local_r0 = tg * 8 + pair_offset;
                const uint32_t local_r1 = local_r0 + 1;
                const uint32_t my_slot = (h * kNumMathWarps + warp_idx) * kOutputRows;
                const uint32_t pt_slot = (h * kNumMathWarps + partner_warp) * kOutputRows;
                const float amax0 = fmaxf(warp_amax[my_slot + local_r0], warp_amax[pt_slot + local_r0]);
                const float amax1 = fmaxf(warp_amax[my_slot + local_r1], warp_amax[pt_slot + local_r1]);

                uint8_t ue8m0_0, ue8m0_1;
                float inv0, inv1;
                modelopt_amax_to_ue8m0_and_inv(amax0, ue8m0_0, inv0);
                modelopt_amax_to_ue8m0_and_inv(amax1, ue8m0_1, inv1);

                if (is_group_leader_warp && lane_idx < 4) {
                    const uint32_t tile_r0 = chunk * kOutputRows + local_r0;
                    if (tile_r0 < num_tokens) {
                        dst_scale_base[static_cast<uint64_t>(m_idx + tile_r0) * kNumTotalGroups + global_group_id] =
                            ue8m0_0;
                    }
                    if (tile_r0 + 1 < num_tokens) {
                        dst_scale_base[static_cast<uint64_t>(m_idx + tile_r0 + 1) * kNumTotalGroups + global_group_id] =
                            ue8m0_1;
                    }
                }

                uint8_t *row0_smem = fp8_smem + local_r0 * kSmemRowStride;
                uint8_t *row1_smem = fp8_smem + local_r1 * kSmemRowStride;
                const float *v_ptr = final_accum[h] + group * 4;
                #pragma unroll
                for (uint32_t r = 0; r < 2; r++) {
                    const uint32_t pk0 =
                        ptx::cvt_f32x2_to_fp8_e4m3x2(v_ptr[2 * r] * inv0, v_ptr[2 * r + 1] * inv1);
                    const uint32_t pk1 = __shfl_xor_sync(0xffffffff, pk0, 4);
                    const uint32_t pk2 = __shfl_xor_sync(0xffffffff, pk0, 8);
                    const uint32_t pk3 = __shfl_xor_sync(0xffffffff, pk0, 12);
                    if (is_quad_leader) {
                        const uint32_t w0 = __byte_perm(__byte_perm(pk0, pk1, 0x0040),
                                                        __byte_perm(pk2, pk3, 0x0040), 0x5410);
                        const uint32_t w1 = __byte_perm(__byte_perm(pk0, pk1, 0x0051),
                                                        __byte_perm(pk2, pk3, 0x0051), 0x5410);
                        const uint32_t col = h * 64 + r_0 + 8 * r;
                        *reinterpret_cast<uint32_t *>(row0_smem + col) = w0;
                        *reinterpret_cast<uint32_t *>(row1_smem + col) = w1;
                    }
                }
            }
        }

        cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);

        // Step 3: Coalesced 16-byte (`STG.128`) global stores of the `[kOutputRows, kOutChannels]` FP8 tile.
        constexpr uint32_t kVectorsPerRow = kOutChannels / sizeof(int4);  // 4 (BN=128) or 8 (BN=256)
        const uint32_t vec_col = threadIdx.x % kVectorsPerRow;
        for (uint32_t r = threadIdx.x / kVectorsPerRow; r < kOutputRows; r += kNumMathThreads / kVectorsPerRow) {
            const uint32_t tile_row = chunk * kOutputRows + r;
            if (tile_row >= num_tokens) continue;
            auto *dst_row = reinterpret_cast<int4 *>(
                dst_fp8_base + static_cast<uint64_t>(m_idx + tile_row) * kInterN + n_block_idx * kOutChannels);
            const auto *src_row = reinterpret_cast<const int4 *>(fp8_smem + r * kSmemRowStride);
            dst_row[vec_col] = src_row[vec_col];
        }
    }
    cutlass::arch::NamedBarrier::sync(kNumMathThreads, kMathBarrier);
}

template <uint32_t OUTPUT_N, uint32_t BLOCK_M, uint32_t kNumMathThreads, uint32_t kMathBarrier,
          uint32_t kHalvesPerTile, uint32_t kNumSubTiles, uint32_t kNumAccum, class Storage, class Tile>
CUTLASS_DEVICE void store_swiglu_mxfp8(
    const GemmParams &params, Storage &smem, const Tile &tile,
    float global_scale, float (&final_accum)[kNumSubTiles][kNumAccum], uint32_t r_0) {
    store_swiglu_mxfp8_impl<OUTPUT_N, BLOCK_M, kNumMathThreads, kMathBarrier, kHalvesPerTile>(
        params.d, reinterpret_cast<uint8_t *>(params.d_scale), smem, tile.row_begin,
        min(tile.row_end - tile.row_begin, BLOCK_M), tile.n_block_idx, global_scale, final_accum, r_0);
}

}  // namespace tensorbridge::epilogue
