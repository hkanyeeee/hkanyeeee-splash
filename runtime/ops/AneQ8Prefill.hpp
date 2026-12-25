#pragma once
#include "ane/Program.hpp"
#include "ops/Linear.hpp"
#include "ops/CpuQ8Projection.hpp"
#include <atomic>
#include <memory>


namespace splash::ops {
// Offloads the leading Q8_0 columns of a full Qwen3.6 GDN prefill chunk.
class AneQ8Prefill final {
public:
  AneQ8Prefill(metal::MetalBackend &backend, uint32_t inputWidth, uint32_t outputWidth, uint32_t aneColumns);
  static uint64_t plannedBytes(uint32_t inputs, uint32_t columns);
  [[nodiscard]] uint64_t allocatedBytes() const;
  bool add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input, metal::MetalBuffer output,
           const Projection &projection, metal::MetalBuffer residual = {}, bool reuseWeights = false);

private:
  void evaluate();
  metal::MetalBackend &backend_;
  const uint32_t inputs, stride, offloaded, columns;
  std::unique_ptr<CpuQ8Projection> cpu_;
  ane::Surface weights_, input_, output_;
  metal::MetalBuffer fallbackGrid_;
  metal::SharedEvent event_;
  uint64_t sequence_ = 0;
  std::unique_ptr<ane::Program> program_;
  std::unique_ptr<ane::Program::Binding> binding_;
  std::atomic<bool> retired_{false};
};
} // namespace splash::ops
