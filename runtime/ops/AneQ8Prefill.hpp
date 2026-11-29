#pragma once
#include "ane/Program.hpp"
#include "ops/Linear.hpp"
#include <atomic>
#include <memory>
#include <unordered_map>

namespace splash::ops {
// Offloads the leading Q8_0 columns of a full Qwen3.6 GDN prefill chunk.
class AneQ8Prefill final {
public:
  AneQ8Prefill(metal::MetalBackend &backend, uint32_t inputWidth, uint32_t outputWidth, uint32_t aneColumns);
  bool add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input, metal::MetalBuffer output,
           LinearScratch scratch, const Projection &projection, metal::MetalBuffer residual = {});

private:
  struct Layer {
    std::unique_ptr<ane::Program> program;
    std::unique_ptr<ane::Program::Binding> binding;
  };
  Layer &prepare(const Projection &projection);
  void evaluate(Layer &layer);
  metal::MetalBackend &backend_;
  const uint32_t inputs, stride, columns;
  ane::Surface input_, output_;
  metal::MetalBuffer tail_, fallbackGrid_;
  metal::SharedEvent event_;
  uint64_t sequence_ = 0;
  std::unordered_map<const Projection *, std::unique_ptr<Layer>> layers_;
  std::atomic<bool> retired_{false};
};
} // namespace splash::ops
