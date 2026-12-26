#pragma once
// Gate/up fragment loop from 51f93760, common/gguf_mma_tile.h. Keep its K order and non-direct dequantization.
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/sgmatrix.h"

// Accumulators are plain float2 registers (sgmatrix.h): acc[i][r] holds a lane's elements of the fragment of columns
// 8i.. and rows 8r..: column 8i + fm, rows 8r + fn and 8r + fn + 1. At MMA step j (0-3) of a 32-input group, logical
// input 2c is chunk c's low element j (physical 4c + j) and 2c + 1 its high one (16 + 4c + j): lane (fm, fn) of A
// takes chunk fn / 2 of column fm whole over the group's four steps, and lane (fm, fn) of B the four adjacent inputs
// 4 (fm / 2) (+ 16 for odd fm) of its two rows. Every output element sums its K inputs in one order whatever the
// tile's rows.
namespace moe_mma {

constant constexpr uint kStep = 32;           // inputs per step: one group
constant constexpr uint kStride = kStep + 8;  // halves per staged column: a fragment's 8 columns hit distinct banks
constant constexpr uint kColumns = 32;        // columns per simdgroup
constant constexpr uint FN = kColumns / 8;    // column fragments per simdgroup
constant constexpr uint kSimdgroupStage = kColumns * kStride;
// One group of one column in MMA order: chunk c's element t of lo goes to 8 t + 2c, of hi to 8 t + 2c + 1.
template <class F>
inline void stage_group(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl,
                        threadgroup half *dst) {
  dequant32_chunks<F, false>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) {
#pragma unroll
    for (ushort t = 0; t < 4; ++t) *reinterpret_cast<threadgroup half2 *>(dst + 8 * t + 2 * c) = half2(lo[t], hi[t]);
  });
}

// bf16 element j of four packed in v, as fp32.
inline float bf16_at(uint2 v, uint j) {
  const uint w = j < 2 ? v.x : v.y;
  return as_type<float>((j & 1) ? (w & 0xFFFF0000u) : (w << 16));
}

// A lane's activations of one group: rows 8r + fn (+1) of x (row 0 of the tile), inputs k0 + 4 (fm / 2) + 16 (fm & 1).
template <uint FM>
inline void load_inputs(device const bfloat *x, uint input_size, uint k0, sgmatrix::Lane l, thread uint2 (&v)[FM][2]) {
  const uint k = k0 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e)
      v[r][e] = *reinterpret_cast<device const uint2 *>(x + ulong(8 * r + l.fn + e) * input_size + k);
}

// acc += one group of FN column fragments, a(i, j) giving the lane's A elements of fragment i at step j, times the
// lane's activations v.
template <uint FM, class A>
inline void mma_group(thread uint2 (&v)[FM][2], A a, thread float2 (&acc)[FN][FM]) {
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    float2 b[FM];
#pragma unroll
    for (uint r = 0; r < FM; ++r) b[r] = float2(bf16_at(v[r][0], j), bf16_at(v[r][1], j));
#pragma unroll
    for (uint i = 0; i < FN; ++i) {
      const half2 weights = a(i, j);
#pragma unroll
      for (uint r = 0; r < FM; ++r) sgmatrix::mma_acc(acc[i][r], weights, b[r]);
    }
  }
}

template <uint FM> inline void zero(thread float2 (&acc)[FN][FM]) {
#pragma unroll
  for (uint i = 0; i < FN; ++i)
#pragma unroll
    for (uint r = 0; r < FM; ++r) acc[i][r] = float2(0.0f);
}
// fn(row, column, value) for every element a lane holds, in the simdgroup's rows and columns.
template <uint FM, class Fn> inline void elements(thread float2 (&acc)[FN][FM], sgmatrix::Lane l, Fn fn) {
#pragma unroll
  for (uint i = 0; i < FN; ++i)
#pragma unroll
    for (uint r = 0; r < FM; ++r)
#pragma unroll
      for (uint e = 0; e < 2; ++e) fn(8 * r + l.fn + e, 8 * i + l.fm, acc[i][r][e]);
}

// One simdgroup's 32 columns from `origin` over rows [0, 8 FM) of x, steps [step_begin, step_end) of K: lane c stages
// column c's group of each step into the simdgroup's own stage (kSimdgroupStage halves), loading the next step's
// weights before the multiply. Decoding each column's coefficients once per group this way beat decoding every
// lane's own chunks in registers on an M1 Max (Q4_K 5120 x 17408, ms at one and four lanes: 0.38 and 1.0 against
// 0.46 and 2.2).
template <class F, uint FM>
inline void accumulate(device const bfloat *x, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size,
                       uint origin, threadgroup half *stage, threadgroup half2 *tl, uint lane, uint step_begin,
                       uint step_end, thread float2 (&acc)[FN][FM]) {
  if (step_begin >= step_end) return;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + lane;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  typename F::Payload packed = F::load(c0 + ulong(step_begin) * QUANT_TILE_ROWS * F::P0,
                                       c1 + ulong(step_begin) * QUANT_TILE_ROWS * F::P1);
  uint unit = step_begin / F::MetaGroups;
  typename F::Meta hdr = F::loadMeta(cm + ulong(unit) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint step = step_begin; step < step_end; ++step) {
    const uint u = step / F::MetaGroups;
    if (u != unit) {
      hdr = F::loadMeta(cm + ulong(u) * QUANT_TILE_ROWS * F::MetaBytes);
      unit = u;
    }
    stage_group<F>(packed, hdr, ushort(step % F::MetaGroups), tl, stage + lane * kStride);
    if (step + 1 < step_end)
      packed = F::load(c0 + ulong(step + 1) * QUANT_TILE_ROWS * F::P0, c1 + ulong(step + 1) * QUANT_TILE_ROWS * F::P1);
    uint2 v[FM][2];
    load_inputs<FM>(x, input_size, step * kStep, l, v);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    mma_group<FM>(v, [&](uint i, uint j) {
      return *reinterpret_cast<threadgroup const half2 *>(stage + (8 * i + l.fm) * kStride + 8 * j + l.fn);
    }, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
} // namespace moe_mma
