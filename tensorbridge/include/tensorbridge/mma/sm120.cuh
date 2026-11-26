#pragma once

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/util.hpp>

#include <tensorbridge/common/utils.cuh>

// SM120 (`sm_120a`) full-rate FP32-accumulate block-scaled MMA and 128B-swizzled B-operand ldmatrix helpers.
//
// Operands follow TensorBridge's transposed convention (Weight = A [16x32], Activation = B [32x8]):
//   - A (16x32 E4M3, 4 uint32 regs): bit-identical to SM90 WGMMA RS operand A (`fpma::dequant<kExact>` outputs
//     directly into `a[0..3]` with zero register shuffles). Since weight per-16 scales are already folded into
//     E4M3 by TensorBridge, weight block scale is constant `kUnitScale = 0x7F7F7F7Fu` (UE8M0 2^0 = 1.0).
//   - B (32x8 col-major == 8x32 row-major E4M3, 2 uint32 regs): loaded from 128B-swizzled SMEM via `ldmatrix`.
//   - SFB (UE8M0 per-32 activation scales):
//       * MXFP8 mode: each lane `l` (`group = l / 4`, `quad = l % 4`) holds one `uint32_t` containing the 4
//         `k32` UE8M0 scale bytes for token `m32 * 32 + quad * 8 + group`. Passing compile-time immediates
//         `kBidB = k_iter` (0..3) and `kTidB = m_slice % 4` (0..3) feeds 32 tokens x K=128 from 1 register/lane.
//       * g128 FP8 mode: pass `sfb = kUnitScale`, `kBidB = 0`, `kTidB = 0`, and promote by FP32 `sfa` per K=128.

namespace tensorbridge::mma::sm120 {

constexpr uint32_t kUnitScale = 0x7F7F7F7Fu;  // four UE8M0 bytes of 0x7F (2^0 = 1.0)

// Full-rate SM120 FP32-accumulate E4M3 x E4M3 block-scaled MMA (16x8x32, VS=32 UE8M0).
template <uint16_t kBidB, uint16_t kTidB>
CUTLASS_DEVICE void mma_mxf8_16x8x32(
    float *accum,
    const uint32_t *a,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfb,
    bool accumulate = true) {
    static_assert(kBidB < 4 && kTidB < 4, "bidB and tidB must be in 0..3");
    const uint32_t sfa = kUnitScale;
    const uint16_t bidA = 0, tidA = 0;
    const uint16_t bidB = kBidB, tidB = kTidB;
    const float c0 = accumulate ? accum[0] : 0.0f;
    const float c1 = accumulate ? accum[1] : 0.0f;
    const float c2 = accumulate ? accum[2] : 0.0f;
    const float c3 = accumulate ? accum[3] : 0.0f;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13},"
        "{%14}, {%15, %16},"
        "{%17}, {%18, %19};\n"
        : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

// Runtime-unrolled dispatcher for (k_iter in 0..3, tid_b in 0..3) so PTX receives compile-time immediates.
template <uint16_t kBidB>
CUTLASS_DEVICE void mma_mxf8_16x8x32_tid(
    uint32_t tid_b,
    float *accum,
    const uint32_t *a,
    uint32_t b0,
    uint32_t b1,
    uint32_t sfb,
    bool accumulate = true) {
    switch (tid_b) {
        case 0: mma_mxf8_16x8x32<kBidB, 0>(accum, a, b0, b1, sfb, accumulate); break;
        case 1: mma_mxf8_16x8x32<kBidB, 1>(accum, a, b0, b1, sfb, accumulate); break;
        case 2: mma_mxf8_16x8x32<kBidB, 2>(accum, a, b0, b1, sfb, accumulate); break;
        default: mma_mxf8_16x8x32<kBidB, 3>(accum, a, b0, b1, sfb, accumulate); break;
    }
}

// Load ONE 8-token slice x 32 K (256 B) of activations from 1024B-aligned 128B-swizzled SMEM into (b0, b1).
// `smem_a_stage` holds `[BLOCK_M, 128]` uint8 with CU_TENSOR_MAP_SWIZZLE_128B.
CUTLASS_DEVICE void ldmatrix_b_x2(
    const uint8_t *smem_a_stage, uint32_t m_slice, uint32_t k_iter, uint32_t lane,
    uint32_t &b0, uint32_t &b1) {
    const uint32_t row_in_8 = lane & 7u;
    const uint32_t col16 = k_iter * 2u + ((lane >> 3) & 1u);
    const uint32_t swiz_col16 = col16 ^ row_in_8;
    const uint32_t addr = cute::cast_smem_ptr_to_uint(
        smem_a_stage + (m_slice * 8u + row_in_8) * 128u + swiz_col16 * 16u);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

// Load TWO 8-token slices (16 tokens x 32 K = 512 B) from 1024B-aligned 128B-swizzled SMEM in one ldmatrix.x4.
CUTLASS_DEVICE void ldmatrix_b_x4(
    const uint8_t *smem_a_stage, uint32_t m_pair, uint32_t k_iter, uint32_t lane,
    uint32_t &b0_0, uint32_t &b1_0, uint32_t &b0_1, uint32_t &b1_1) {
    const uint32_t row_in_8 = lane & 7u;
    const uint32_t slice_half = (lane >> 4) & 1u;
    const uint32_t col16 = k_iter * 2u + ((lane >> 3) & 1u);
    const uint32_t swiz_col16 = col16 ^ row_in_8;
    const uint32_t row = m_pair * 16u + slice_half * 8u + row_in_8;
    const uint32_t addr = cute::cast_smem_ptr_to_uint(smem_a_stage + row * 128u + swiz_col16 * 16u);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1)
                 : "r"(addr));
}

}  // namespace tensorbridge::mma::sm120
