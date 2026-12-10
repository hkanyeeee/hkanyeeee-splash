#include <metal_stdlib>
using namespace metal;
struct Dims {
  uint rows, k, n, stride;
};
template <typename I, typename O>
inline void transpose(device const I *src, device O *dst, uint inStride, uint outStride, uint2 group, uint tid,
                      threadgroup float *buf) {
  const uint tx = tid % 32, ty = tid / 32;
#pragma unroll
  for (uint t = 0; t < 32; t += 8)
    buf[(ty + t) * 33 + tx] = float(src[(group.y * 32 + t + ty) * inStride + group.x * 32 + tx]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint t = 0; t < 32; t += 8)
    dst[(group.x * 32 + t + ty) * outStride + group.y * 32 + tx] = O(buf[tx * 33 + ty + t]);
}
// Each lane writes four contiguous weights. Every layer uses the same shared surface.
kernel void ane_q8_weights(device const char4 *codes [[buffer(0)]], device const half *scales [[buffer(1)]],
                           device half4 *output [[buffer(2)]], constant Dims &p [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
  const uint groups = p.k / 4;
  const uint column = id / groups, k = id % groups;
  const uint block = ((column / 64) * (p.k / 32) + k / 8) * 64 + column % 64;
  const uint offset = 2 * (k % 4) + (k % 8) / 4;
  output[id] = half4(codes[block * 8 + offset]) * scales[block];
}

kernel void ane_q8_input(device const bfloat *x [[buffer(0)]], device half *y [[buffer(1)]],
                         constant Dims &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float t[32 * 33];
  transpose(x, y, p.k, p.rows, g, tid, t);
}
// A failed or timed-out evaluation can still own its output. The indirect
// dispatch computes its columns from the original BF16 input in that case.
kernel void ane_q8_validate(device const half4 *values [[buffer(0)]], device atomic_uint *grid [[buffer(1)]],
                            constant Dims &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(grid, memory_order_relaxed))
    return;
  if (any((as_type<ushort4>(values[i]) & ushort(0x7c00)) == ushort(0x7c00)))
    atomic_store_explicit(grid, p.rows / 64, memory_order_relaxed);
}

kernel void ane_q8_output(device const half *x [[buffer(0)]], device bfloat *y [[buffer(1)]],
                          device atomic_uint *grid [[buffer(2)]], constant Dims &p [[buffer(3)]],
                          uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (!atomic_load_explicit(grid + 3, memory_order_relaxed)) return;
  threadgroup float tile[32 * 33];
  const uint tx = tid % 32, ty = tid / 32;
  bool finite = true;
  for (uint t = 0; t < 32; t += 8) {
    const half value = x[(g.y * 32 + ty + t) * p.rows + g.x * 32 + tx];
    finite = finite && ((as_type<ushort>(value) & 0x7c00u) != 0x7c00u);
    tile[(ty + t) * 33 + tx] = float(value);
  }
  if (!simd_all(finite) && simd_is_first())
    atomic_store_explicit(grid, p.rows / 64, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < 32; t += 8)
    y[(g.x * 32 + ty + t) * p.stride + g.y * 32 + tx] = bfloat(tile[tx * 33 + ty + t]);
}

// GPU residual columns are already complete. The fallback dispatch adds the residual itself on failure.
kernel void ane_q8_residual(device const half *x [[buffer(0)]], device const bfloat *residual [[buffer(1)]],
                            device bfloat *out [[buffer(2)]], device const uint *fallback [[buffer(3)]],
                            constant Dims &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  if (fallback[0])
    return;
  threadgroup float tile[32 * 33];
  const uint tx = tid % 32, ty = tid / 32;
  for (uint t = 0; t < 32; t += 8)
    tile[(ty + t) * 33 + tx] = float(x[(g.y * 32 + t + ty) * p.rows + g.x * 32 + tx]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < 32; t += 8) {
    const uint offset = (g.x * 32 + t + ty) * p.stride + g.y * 32 + tx;
    out[offset] = bfloat(float(residual[offset]) + tile[tx * 33 + t + ty]);
  }
}

kernel void cpu_q8_input(device const bfloat4 *source [[buffer(0)]], device half4 *dest [[buffer(1)]],
                         uint id [[thread_position_in_grid]]) {
  dest[id] = half4(float4(source[id]));
}

struct CpuQ8Output {
  uint rows, width, stride, offset;
};
kernel void cpu_q8_output(device const half4 *source [[buffer(0)]], device bfloat4 *dest [[buffer(1)]],
                          device atomic_uint *grid [[buffer(2)]], constant CpuQ8Output &p [[buffer(3)]],
                          uint2 id [[thread_position_in_grid]]) {
  if (!atomic_load_explicit(grid + 3, memory_order_relaxed)) return;
  const half4 value = source[id.y * (p.width / 4) + id.x];
  const bool finite = all((as_type<ushort4>(value) & 0x7c00u) != 0x7c00u);
  if (!simd_all(finite) && simd_is_first()) atomic_store_explicit(grid, p.rows / 64, memory_order_relaxed);
  dest[id.y * (p.stride / 4) + p.offset / 4 + id.x] = bfloat4(float4(value));
}
