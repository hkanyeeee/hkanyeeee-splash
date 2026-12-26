#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"

namespace splash::ops {
// The middle 2048 columns of the full-chunk M2 GDN input projection. BNNS
// reads contiguous FP16 rows from shared Metal buffers staged by the GPU.
class CpuQ8Projection final {
public:
  static constexpr uint32_t width = 2048, rows = SPLASH_PREFILL_TOKEN_BUDGET, columns = 2048;
  static bool supported(uint32_t inputs, uint32_t offloaded);
  static uint64_t plannedBytes();
  explicit CpuQ8Projection(metal::MetalBackend &backend);
  [[nodiscard]] uint64_t allocatedBytes() const;
  [[nodiscard]] bool evaluate();

  metal::MetalBuffer input, weights, output, workspace;
};
} // namespace splash::ops
