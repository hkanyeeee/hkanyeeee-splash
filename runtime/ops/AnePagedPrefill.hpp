#pragma once

#include "ane/Program.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <atomic>
#include <optional>

namespace splash::ops {

// On the M2 Max, the ANE reads whole 8192-key slabs of the older BF16
// history. The Metal split reads the causal suffix through its page table.
class AnePagedPrefill final {
public:
  static constexpr uint32_t kRows = 1024;
  static constexpr uint32_t kKeys = 8192;
  static constexpr uint32_t kMaxSlabs = 4;
  static constexpr uint32_t kSlices = 8;
  explicit AnePagedPrefill(metal::MetalBackend &backend);
  static uint64_t plannedBytes();
  [[nodiscard]] uint64_t allocatedBytes() const;
  bool add(metal::CommandGraph &graph, const ExecutionPlans &plans, const AttentionPlan &full,
           const kv::ChunkedPrefillParams &sequence, const AttentionHistory &history, const AttentionRows &rows,
           const AttentionOutputRows &output, metal::MetalBuffer queries, metal::MetalBuffer partials,
           metal::MetalBuffer statistics);

private:
  struct Slab {
    ane::Surface keys, values;
  };
  struct QuerySlice {
    ane::Surface queries;
    std::array<ane::Surface, kMaxSlabs> outputs;
    std::array<std::optional<ane::Program::Binding>, kMaxSlabs> bindings;
  };
  struct Head {
    std::array<Slab, kMaxSlabs> slabs;
    std::array<QuerySlice, kSlices> slices;
  };
  void evaluate(uint32_t slabs);
  metal::MetalBackend &backend_;
  metal::SharedEvent event_;
  metal::MetalBuffer replay_;
  std::unique_ptr<ane::Program> program_;
  std::array<Head, 2> heads_;
  uint64_t sequence_ = 0;
  bool announced_ = false;
  std::atomic<bool> retired_{false};
};
} // namespace splash::ops
