// Eight-row BF16 state scan from 51f93760, with the current prefill parameter layout.
#include "metal/abi/GDN.h"
#include "metal/kernels/common/sgmatrix.h"

namespace gdn_chunk {
constant constexpr uint width = 128, keyHeads = 16, valueHeads = 32, block = SPLASH_GDN_M2_ROWS;

using Coefficients = GDNM2Coefficients;

inline float decayRange(device const float *d, uint tokens, uint head, uint start, uint first, uint end) {
  float result = 1;
  for (uint i = first; i < end && start + i < tokens; ++i)
    result *= d[(start + i) * valueHeads + head];
  return result;
}

inline float2 transposed(device const bfloat *x, uint tokens, uint head, uint start, uint k, sgmatrix::Lane l) {
  const uint t = start + l.fn;
  const uint index = (t * keyHeads + head) * width + k + l.fm;
  return float2(t < tokens ? float(x[index]) : 0, t + 1 < tokens ? float(x[index + keyHeads * width]) : 0);
}
} // namespace gdn_chunk

using namespace gdn_chunk;

// A block's innovation at t subtracts the earlier innovations times their decayed key products.
// Solve this unit triangular system once per head for all 128 value channels.
kernel void gdn_block_coefficients(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
                                   device const float *decay [[buffer(2)]], device const bfloat *beta [[buffer(3)]],
                                   device Coefficients *coefficients [[buffer(4)]], constant GDNPrefillParams &params [[buffer(5)]],
                                   uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint tokens = params.tokens;
  const uint start = g.x * block, head = g.y, kh = head / 2;
  const auto l = sgmatrix::lane_map(lane);
  device Coefficients &c = coefficients[g.x * valueHeads + head];
  threadgroup float triangular[64];
  float2 kk = 0, kq = 0;
  for (uint dim = 0; dim < width; dim += 8) {
    const uint i = ((start + l.fm) * keyHeads + kh) * width + dim + l.fn;
    const float2 keys = start + l.fm < tokens ? float2(*reinterpret_cast<device const bfloat2 *>(k + i)) : 0;
    sgmatrix::mma_acc(kk, keys, transposed(k, tokens, kh, start, dim, l));
    sgmatrix::mma_acc(kq, keys, transposed(q, tokens, kh, start, dim, l));
  }
  for (uint e = 0; e < 2; ++e) {
    const uint j = l.fm, t = l.fn + e, at = j * 8 + t;
    const float dt = decayRange(decay, tokens, head, start, j + 1, t + 1);
    const float bt = start + t < tokens ? float(beta[(start + t) * valueHeads + head]) : 0;
    triangular[at] = j < t ? -bt * dt * kk[e] : 0;
    c.readout[at] = j <= t ? dt * kq[e] : 0;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < block) {
    float row[8] = {};
    row[lane] = 1;
    for (uint t = lane + 1; t < block; ++t)
      for (uint j = lane; j < t; ++j)
        row[t] = fma(row[j], triangular[j * 8 + t], row[t]);
    for (uint t = 0; t < block; ++t)
      c.transform[lane * 8 + t] = row[t];
    c.prefix[lane] = decayRange(decay, tokens, head, start, 0, lane + 1);
    c.carry[lane] = decayRange(decay, tokens, head, start, lane + 1, block);
    c.beta[lane] = start + lane < tokens ? float(beta[(start + lane) * valueHeads + head]) : 0;
  }
}

// Each simdgroup owns eight rows of S. Only the boundaries between blocks are sequential.
kernel void gdn_block_scan(device const bfloat *q [[buffer(0)]], device const bfloat *k [[buffer(1)]],
                           device const bfloat *v [[buffer(2)]], device const Coefficients *coefficients [[buffer(3)]],
                           device const bfloat *stateIn [[buffer(4)]], device bfloat *stateOut [[buffer(5)]],
                           device bfloat *output [[buffer(6)]], constant GDNPrefillParams &params [[buffer(7)]],
                           uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint tokens = params.tokens;
  const uint head = group / 4, kh = head / 2;
  const auto l = sgmatrix::lane_map(lane);
  const uint row = (group % 4) * 32 + sg * 8 + l.fm;
  const uint base = (head * width + row) * width + l.fn;
  float2 state[16];
  for (uint f = 0; f < 16; ++f)
    state[f] = float2(*reinterpret_cast<device const bfloat2 *>(stateIn + base + f * 8));
  for (uint start = 0; start < tokens; start += block) {
    device const Coefficients &c = coefficients[(start / block) * valueHeads + head];
    float2 sk = 0, sq = 0;
    for (uint f = 0; f < 16; ++f) {
      sgmatrix::mma_acc(sk, state[f], transposed(k, tokens, kh, start, f * 8, l));
      sgmatrix::mma_acc(sq, state[f], transposed(q, tokens, kh, start, f * 8, l));
    }
    const uint t = start + l.fn, at = (t * valueHeads + head) * width + row;
    const float2 values(t < tokens ? float(v[at]) : 0, t + 1 < tokens ? float(v[at + valueHeads * width]) : 0);
    const float2 prefix(c.prefix[l.fn], c.prefix[l.fn + 1]), b(c.beta[l.fn], c.beta[l.fn + 1]);
    const float2 rhs = (values - sk * prefix) * b;
    const uint item = l.fm * 8 + l.fn;
    float2 delta = 0;
    sgmatrix::mma_acc(delta, rhs, *reinterpret_cast<device const float2 *>(c.transform + item));
    float2 y = sq * prefix;
    sgmatrix::mma_acc(y, delta, *reinterpret_cast<device const float2 *>(c.readout + item));
    if (t < tokens)
      output[at] = bfloat(y.x);
    if (t + 1 < tokens)
      output[at + valueHeads * width] = bfloat(y.y);
    const float2 carry = delta * float2(c.carry[l.fn], c.carry[l.fn + 1]);
    for (uint f = 0; f < 16; ++f) {
      const uint p = ((start + l.fm) * keyHeads + kh) * width + f * 8 + l.fn;
      float2 key = start + l.fm < tokens ? float2(*reinterpret_cast<device const bfloat2 *>(k + p)) : 0;
      state[f] *= c.prefix[7];
      sgmatrix::mma_acc(state[f], carry, key);
    }
  }
  for (uint f = 0; f < 16; ++f)
    *reinterpret_cast<device bfloat2 *>(stateOut + base + f * 8) = bfloat2(state[f]);
}
