#include <metal_stdlib>
using namespace metal;
struct Dims{uint rows,k,n,stride;};
template<typename I,typename O>
inline void transpose(device const I* src,device O*dst,uint inStride,uint outStride,
       uint2 group,uint tid,threadgroup float* buf) {
  const uint tx=tid%32,ty=tid/32;
  #pragma unroll
  for(uint t=0;t<32;t+=8)buf[(ty+t)*33+tx]=float(src[(group.y*32+t+ty)*inStride+group.x*32+tx]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for(uint t=0;t<32;t+=8)dst[(group.x*32+t+ty)*outStride+group.y*32+tx]=O(buf[tx*33+ty+t]);
}
kernel void ane_q8_input(device const bfloat*x [[buffer(0)]],device half*y [[buffer(1)]],constant Dims&p [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
 threadgroup float t[32*33];transpose(x,y,p.k,p.rows,g,tid,t);
}
kernel void ane_q8_output(device const half*x [[buffer(0)]],device bfloat*y [[buffer(1)]],constant Dims&p [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
 threadgroup float t[32*33];transpose(x,y,p.rows,p.stride,g,tid,t);
}

// The first projection's Q8_0 groups in the same half values as the GPU MMA tile.
kernel void ane_q8_weights(device const char *q [[buffer(0)]], device const half *scales [[buffer(1)]],
                           device half *output [[buffer(2)]], constant Dims &p [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
  const uint column = id / p.k, k = id % p.k;
  const ulong group = (ulong(column / 64) * (p.k / 32) + k / 32) * 64 + column % 64;
  const uint offset = 8 * ((k % 16) / 4) + k % 4 + (k % 32 >= 16 ? 4 : 0);
  output[id] = half(q[group * 32 + offset]) * scales[group];
}

kernel void ane_q8_tail(device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
                        constant Dims &p [[buffer(2)]], uint id [[thread_position_in_grid]]) {
  const uint width = p.stride - p.n;
  output[(id / width) * p.stride + p.n + id % width] = input[id];
}
