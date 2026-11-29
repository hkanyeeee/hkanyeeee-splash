#include "metal/kernels/common/kv_extent.h"
using namespace metal;

struct Stage {
  SplashKvLayer layer;
  uint kvHead, stride, firstKey, firstRow, queries, keys, blocks;
};
// The next host step checks the input-range flag after the stage completed.
kernel void ane_paged_begin(device uint *flags [[buffer(0)]]) { flags[2] = 0; }

kernel void ane_paged_keys_values(device const SplashKvPage *table [[buffer(0)]], device half *keys [[buffer(1)]],
                                  device half *values [[buffer(2)]], device atomic_uint *replay [[buffer(3)]],
                                  constant Stage &s [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  if (atomic_load_explicit(replay + 1, memory_order_relaxed))
    return;
  const uint d = pos.x, key = pos.y, token = s.firstKey + key;
  const auto page = SplashKvAddressing<2, 256, bfloat>(s.layer, s.kvHead).page(table[token / 32]);
  const bfloat k = page.keys[(token % 32) * 256 + d], v = page.values[d * 32 + token % 32];
  // The first BF16 magnitude above the FP16 finite range is 65536.
  if ((as_type<ushort>(k) & 0x7fffu) >= 0x4780u || (as_type<ushort>(v) & 0x7fffu) >= 0x4780u)
    atomic_store_explicit(replay + 2, 1u, memory_order_relaxed);
  keys[key * 256 + d] = half(float(k));
  values[((key / s.keys) * 256 + d) * s.keys + key % s.keys] = half(float(v));
}
kernel void ane_paged_queries(device const bfloat *in [[buffer(0)]], device half *out [[buffer(1)]],
                              device atomic_uint *replay [[buffer(2)]], constant Stage &s [[buffer(3)]],
                              uint2 pos [[thread_position_in_grid]]) {
  if (atomic_load_explicit(replay + 1, memory_order_relaxed))
    return;
  uint d = pos.x, query = pos.y;
  const bfloat q = in[((s.kvHead * s.stride + s.firstRow) * 8 + query) * 256 + d];
  // Queries are scaled by 1/sqrt(256) before conversion.
  if ((as_type<ushort>(q) & 0x7fffu) >= 0x4980u)
    atomic_store_explicit(replay + 2, 1u, memory_order_relaxed);
  out[d * s.queries + query] = half(float(q) * 0.0625f);
}
struct JoinLayer {
  uint head, firstRow, slabs, splits;
};
// Each ANE slab describes an older set of 8192 keys. The native Metal
// split(s) describe the remaining suffix, including the masked current rows.
kernel void ane_paged_join(device const float *parts [[buffer(0)]], device const float *stats [[buffer(1)]],
                           device bfloat *output [[buffer(2)]], device const bfloat *packed [[buffer(3)]],
                           device const half *a [[buffer(4)]], device const half *b [[buffer(5)]],
                           device const half *c [[buffer(6)]], device const half *d [[buffer(7)]],
                           device atomic_uint *replay [[buffer(8)]], constant JoinLayer &p [[buffer(9)]],
                           uint2 pos [[thread_position_in_grid]]) {
  if (atomic_load_explicit(replay, memory_order_relaxed))
    return;
  uint dim = pos.x, q = pos.y, row = p.firstRow + q / 8, head = p.head * 8 + q % 8;
  uint lane = (row % 8) * 8 + q % 8, slot = (row / 8 * 2 + p.head) * p.splits;
  uint native = slot * 64 + lane;
  device const half *slabs[4] = {a, b, c, d};
  float peak = stats[native * 2];
  for (uint i = 1; i < p.splits; i++)
    peak = max(peak, stats[(native + i * 64) * 2]);
  for (uint i = 0; i < p.slabs; i++)
    peak = max(peak, float(slabs[i][256 * 1024 + q]));
  float num = 0, den = 0;
  for (uint i = 0; i < p.splits; i++) {
    uint n = native + i * 64;
    float z = fast::exp(stats[n * 2] - peak);
    num += z * parts[n * 256 + dim];
    den += z * stats[n * 2 + 1];
  }
  for (uint i = 0; i < p.slabs; i++) {
    const half peakWord = slabs[i][256 * 1024 + q], totalWord = slabs[i][257 * 1024 + q],
               valueWord = slabs[i][dim * 1024 + q];
    const float maximum = float(peakWord), total = float(totalWord), value = float(valueWord);
    const auto invalid = [](half word) { return (as_type<ushort>(word) & 0x7c00u) == 0x7c00u; };
    if (invalid(peakWord) || invalid(totalWord) || total <= 0 || invalid(valueWord)) {
      atomic_store_explicit(replay, 1u, memory_order_relaxed);
      return;
    }
    float z = fast::exp(maximum - peak);
    num += z * value;
    den += z * total;
  }
  float gate = float(packed[row * (2 * 16 + 2 * 2) * 256 + head * 512 + 256 + dim]);
  output[(row * 16 + head) * 256 + dim] = bfloat(float(bfloat(num / den)) / (1.0f + fast::exp(-gate)));
}

// The regular split and reduce replay the full history after a failure. Each grid starts on a 16-byte boundary.
kernel void ane_paged_replay(device uint *grid [[buffer(0)]], constant uint *dims [[buffer(1)]]) {
  for (uint i = 0; i < 3; ++i) {
    grid[4 + i] = (i || grid[0]) ? dims[i] : 0u;
    grid[8 + i] = (i || grid[0]) ? dims[3 + i] : 0u;
  }
}
