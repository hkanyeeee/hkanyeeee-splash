#pragma once
#include "ane/Program.hpp"
#include "ops/Linear.hpp"
#include <atomic>
#include <memory>

namespace splash::ops {
// Offloads the leading Q8_0 columns of a full Qwen3.6 GDN prefill chunk.
class AneQ8Prefill final {
public:
  explicit AneQ8Prefill(metal::MetalBackend &backend);
  bool add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input, metal::MetalBuffer output,
           LinearScratch scratch, const Projection &projection);
private:
  void evaluate();
  metal::MetalBackend &backend_;
  ane::Surface weights_, input_, output_;
  metal::MetalBuffer tail_, fallbackGrid_;
  metal::SharedEvent event_;
  uint64_t sequence_ = 0;
  std::unique_ptr<ane::Program> program_;
  std::unique_ptr<ane::Program::Binding> binding_;
  std::atomic<bool> retired_{false};
};
} // namespace splash::ops
