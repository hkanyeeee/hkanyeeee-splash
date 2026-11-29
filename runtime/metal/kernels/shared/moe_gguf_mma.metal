// GGUF MoE experts for Apple7/8 (M1/M2) on the simdgroup MMA tile (kernels/common/gguf_mma_tile.h): the bindings,
// grid and outputs of moe_expert_gguf_m* (kernels/shared/moe_gguf.metal), whose MPP matmul2d runs far below the MMA
// rate there. A tile runs the 8-, 16-, 24- or 32-row MMAs that hold its live rows.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/moe_formats.h"

using namespace gguf_mma;

template <ushort Rows, typename Run>
inline void moe_mma_rows(uint rows, Run run) {
  if constexpr (Rows == 32) {
    if (rows > 16 && rows <= 24) return run(integral_constant<ushort, 24>{});
  }
  moe_live_rows<Rows>(rows, run);
}

template <ushort Rows, uint Shared, bool KquantColumns = false>
kernel void moe_expert_gguf_mma(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                            device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                            device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                            device bfloat *output [[buffer(6)]],
                            device const uint *slots [[buffer(7)]], device const float *scales [[buffer(8)]],
                            constant MoeGgufExpertParams &p [[buffer(9)]],
                            constant ulong *chunks [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const float scale = moe_expert_scale(scales, tile.expert, p.experts, 2);
  const MoeGgufSegment s = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format, slots, chunks, p.floor_slots, p.chunk_slots, 2, sw0, sw1, smeta);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + simd_lane;
  // A tile of at most GGUF_COLUMN_ROWS live rows runs the column tile (kernels/common/gguf_column_tile.h), as
  // moe_expert_gguf's does: a GEMV in registers without a stage or barrier, where the staged MMA tile's padded 8-row
  // steps and their per-step stage barrier bound a one- or two-row tile, not DRAM. A decode tile of a sparse route
  // (Qwen3.8-Flash-Next: ten of 512 experts a layer) is almost always such a tile. Q2_0 only: measured on M1 Max,
  // the column tile halves these tiles' time on Q2_0 but runs ~11% slower than the staged MMA on IQ3_XXS, whose
  // heavier weights and dequant outweigh the stage it skips; formats not measured stay on the staged MMA.
  const bool kquant = KquantColumns && (s.format == FmtQ5K::Id || s.format == FmtQ6K::Id);
  if (moe_column_tile(tiles, t) && (s.format == FmtQ20::Id || kquant)) {
    float sums[GGUF_COLUMN_ROWS];
    moe_formats<2>{}(s.format, [&](auto f) {
      using F = decltype(f);
      if constexpr (F::Id == FmtQ20::Id || F::Id == FmtQ5K::Id || F::Id == FmtQ6K::Id)
        column_dot<F, GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane,
                                        0, p.input_size / 32, tl, sums);
    });
    for (uint row = 0; row < tile.rows; ++row) {
      const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
      output[o] = bfloat(sums[row] * scale);
    }
    return;
  }
  const auto run = [&](auto rows) {
    constexpr uint FM = decltype(rows)::value / 8;
    float2 acc[FN][FM];
    zero(acc);
    moe_formats<2>{}(s.format, [&](auto f) {
      using F = decltype(f);
      quant_pair_table<F>(tl, thread_index, GGUF_STAGED_THREADS);
      accumulate<F, FM>(x, s.w0, s.w1, s.meta, p.input_size, origin, stage + simd_group * kSimdgroupStage, tl,
                        simd_lane, 0, p.input_size / kStep, acc);
    });
    elements(acc, sgmatrix::lane_map(simd_lane), [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      if (row < tile.rows) output[o] = bfloat(v * scale);
    });
  };
  moe_mma_rows<Rows>(tile.rows, run);
}
// Gate and up in one pass on Apple7/8 in decode (ops/MoE.cpp oneGateUpPass): the bindings and grid of
// moe_expert_gguf_m*_gate_up (kernels/shared/moe_gguf.metal), threadgroup (x, y) a gate and an up simdgroup on the same
// 32 columns of tile y, each projection on the tile its own pass takes (moe_expert_gguf_mma: the column tile for a Q2_0
// tile of one or two live rows, the MMA tile otherwise). The gate simdgroup parks bf16(gate) in its stage, which it no
// longer reads, and the up simdgroup writes bf16(up) * silu(gate) as the up pass does, so the intermediate is bitwise
// the two passes'. Where gate and up both take the column tile, a lane runs its column's two chains interleaved
// (column_dot_pair), whose FMAs overlap and whose activation loads serve both; the even threadgroup's two simdgroups
// take its columns and the odd one's, which has none. On an M2 Max (38 cores), against the two passes, a layer of
// Qwen3.8-Flash-Next's shape (gguf-moe-benchmark flash-next) decodes 8 to 32 rows 3-16% faster in Q2_0 and 0.4-6%
// faster with IQ2_S or IQ3_XXS gate and up, and Flash-Next Q2_0's decode cycle (decode-profile, 2K context, eight
// verify rows a lane) is 3.2-4.4% shorter at one to four lanes.
template <ushort Rows, ushort Tables, uint Shared, bool KquantColumns = false>
kernel void moe_expert_gguf_mma_gate_up(device bfloat *input [[buffer(0)]],
                                    device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                    device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                    device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                    device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                    device const uint *slots [[buffer(10)]],
                                    device const float *scales [[buffer(11)]],
                                    constant MoeGgufGateUpParams &p [[buffer(12)]],
                                    constant ulong *chunks [[buffer(13)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint simd_lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size;
  device bfloat *x = input + ulong(tile.first_row) * K;
  const ulong out = ulong(tile.first_row) * N;
  const uint origin = group.x * kColumns, thread_index = simd_group * 32 + simd_lane;
  const bool up = simd_group == 1;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  const bool column = moe_column_tile(tiles, t);
  const bool gate_column = column && gs.format == FmtQ20::Id, up_column = column && us.format == FmtQ20::Id;
  const float gateScale = moe_expert_scale(scales, tile.expert, p.experts, 0);
  const float upScale = moe_expert_scale(scales, tile.expert, p.experts, 1);
  const auto product = [&](float v, bfloat g) { return bfloat(float(bfloat(v * upScale)) * splash_silu(float(g))); };
  const bool kquant = KquantColumns && column && gs.format == FmtQ4K::Id && us.format == FmtQ4K::Id;
  if ((gate_column && up_column) || kquant) {
    // As many simdgroups as the two passes' column tiles run: the even threadgroup's two take the odd one's columns
    // (N is a multiple of the passes' 64 columns, so every odd threadgroup has an even one).
    if (group.x % 2) return;
    // Q2_0 and Q4_K decode directly without a codebook.
    const uint pair_column = origin + simd_group * kColumns + simd_lane;
    float g[GGUF_COLUMN_ROWS], u[GGUF_COLUMN_ROWS];
    if (kquant)
      column_dot_pair<FmtQ4K, GGUF_COLUMN_ROWS>(x, tile.rows, K, gs.w0, gs.w1, gs.meta, us.w0, us.w1, us.meta,
                                                pair_column, tl, g, u);
    else
      column_dot_pair<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, gs.w0, gs.w1, gs.meta, us.w0, us.w1, us.meta,
                                                  pair_column, tl, g, u);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * N + pair_column] = product(u[row], bfloat(g[row] * gateScale));
    return;
  }
  // Every thread fills the pair tables before one barrier, the up's in the second table where the formats differ.
  bool tables = false;
  moe_formats<4>{}(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_formats<4>{}(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  // Each simdgroup sums its projection on its own tile, the gate parks bf16(gate) in its stage, and both meet at the
  // one barrier before the up writes the products: the simdgroups may take different tiles (a shared expert of
  // Q2_0 gate and another up format on a column tile), so neither tile's branch holds a barrier of its own.
  static_assert(Rows * kColumns * sizeof(bfloat) <= kSimdgroupStage * sizeof(half), "the gate fits a stage");
  const bool on_column = up ? up_column : gate_column;
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  // Adjacent tiles share a packed slab. Only the descriptor's live rows belong to this tile.
  const auto run = [&](auto rows) {
    constexpr uint FM = decltype(rows)::value / 8;
    float sums[GGUF_COLUMN_ROWS];
    float2 acc[FN][FM];
    if (on_column) {
      column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta, origin + simd_lane, 0, K / 32,
                                               table, sums);
    } else {
      zero(acc);
      moe_formats<4>{}(s.format, [&](auto f) {
        accumulate<decltype(f), FM>(x, s.w0, s.w1, s.meta, K, origin, stage + simd_group * kSimdgroupStage, table,
                                   simd_lane, 0, K / kStep, acc);
      });
    }
    if (!up) {
      if (on_column)
        for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * gateScale);
      else
        elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * gateScale); });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!up) return;
    if (on_column)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = product(sums[row], gate[row * kColumns + simd_lane]);
    else
      elements(acc, l, [&](uint row, uint column, float v) {
        if (row < tile.rows) output[out + ulong(row) * N + origin + column] = product(v, gate[row * kColumns + column]);
      });
  };
  moe_mma_rows<Rows>(tile.rows, run);
}
using MoeExpertGgufMmaGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device bfloat *, device const uint *, device const float *,
                                       constant MoeGgufGateUpParams &, constant ulong *, uint2, uint, uint);
template [[host_name("moe_expert_gguf_mma_m8_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 1>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_mixed")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 2, 1>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_s2")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 2>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_mixed_s2")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 2, 2>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 1, 1>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_mixed")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 2, 1>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_s2")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 1, 2>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_mixed_s2")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 2, 2>;
using MoeExpertGgufMmaKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device bfloat *, device const uint *, device const float *,
                                 constant MoeGgufExpertParams &, constant ulong *, uint2, uint, uint);
template [[host_name("moe_expert_gguf_mma_m8_down")]] kernel MoeExpertGgufMmaKernel moe_expert_gguf_mma<8, 1>;
template [[host_name("moe_expert_gguf_mma_m32_down")]] kernel MoeExpertGgufMmaKernel moe_expert_gguf_mma<32, 1>;
// Flint's shared expert of two slices (CompiledMoeRouting "_s2").
template [[host_name("moe_expert_gguf_mma_m8_down_s2")]] kernel MoeExpertGgufMmaKernel moe_expert_gguf_mma<8, 2>;
template [[host_name("moe_expert_gguf_mma_m32_down_s2")]] kernel MoeExpertGgufMmaKernel moe_expert_gguf_mma<32, 2>;

// One or two routed rows of the M2 Qwen3.6 verify step use independent column sums.
template [[host_name("moe_expert_gguf_mma_m8_columns_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 1, true>;
template [[host_name("moe_expert_gguf_mma_m8_columns_down")]] kernel MoeExpertGgufMmaKernel
    moe_expert_gguf_mma<8, 1, true>;
