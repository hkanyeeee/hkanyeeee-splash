#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The epsilon of each vision tower's LayerNorms, which its GGUF must state:
// Qwen3.5's and Inkling 2's; unsuffixed, as SPLASH_RMS_EPSILON.
#define SPLASH_VISION_NORM_EPSILON 1e-6
#define SPLASH_INKLING_VISION_NORM_EPSILON 1e-5
// The base of Inkling 2's axial RoPE, transformers' default, which a
// config states only as rope_parameters.rope_theta.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0

struct VisionGemmParams {
  uint32_t output_size;
  uint32_t input_size;
  uint32_t rows;
};

static_assert(sizeof(VisionGemmParams) == 12,
              "Vision GEMM parameters are 12 bytes on both sides");

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Inkling 2's patchify: its grid in patches and the image's own pixels at its
// top left; the rest is its padding, which the encoder takes as the reference
// pads it (-1 on the 0-255 scale), where the frame's bytes hold zero.
struct InklingPatchifyParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 16,
              "Inkling patchify parameters are 16 bytes on both sides");

struct VisionQkvParams {
  uint32_t tokens;
  uint32_t padded_tokens;
};

static_assert(sizeof(VisionQkvParams) == 8,
              "Vision QKV parameters are 8 bytes on both sides");

// Query rows of one head a vision_attention threadgroup takes, and its
// threads: four simdgroups whose softmax gives each row four lanes; a
// static_assert in shared/vision.metal ties the two literals together.
#define SPLASH_VISION_ATTENTION_ROWS 32u
#define SPLASH_VISION_ATTENTION_THREADS 128u
// The same for vision_attention_mma (shared/vision_mma.metal, Apple7/8): eight
// simdgroups of eight rows.
#define SPLASH_VISION_ATTENTION_MMA_ROWS 64u
#define SPLASH_VISION_ATTENTION_MMA_THREADS 256u

struct VisionAttentionParams {
  uint32_t tokens;
  uint32_t padded_tokens;
  float scale;
  uint32_t output_stride;
};

static_assert(sizeof(VisionAttentionParams) == 16,
              "Vision attention parameters are 16 bytes on both sides");
