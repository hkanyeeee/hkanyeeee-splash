#pragma once

#include "metal/kernels/common/apple78.h"

using namespace metal;

// Apple7/8 fast trig loses accuracy at long positions and can differ between draft capture and restore.
// Keep the target tables, pooled index keys and both draft table builders on the same path.
inline float2 rope_cos_sin(float angle) {
  if (kUseApple78) {
    float c;
    const float s = precise::sincos(angle, c);
    return float2(c, s);
  }
  return float2(cos(angle), sin(angle));
}

// The cosine and sine of the target's RoPE: interleaved M-RoPE takes frequency `pair` on axis pair % 3; `scale` is
// YaRN's attention factor.
inline float2 target_rope_pair(uint3 position, device const float *inverse_frequencies, uint pair,
                               float scale) {
  const float angle = float(position[pair % 3]) * inverse_frequencies[pair];
  return rope_cos_sin(angle) * scale;
}
