#include "ops/AnePagedPrefill.hpp"

#include "Checked.hpp"
#include "StderrLine.hpp"
#include "metal/CommandGraph.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>

namespace splash::ops {
namespace {
constexpr uint32_t kWidth = 256, kGroups = 16, kGroupKeys = 512, kQueries = 1024;
using Element = ane::Surface::Element;
struct Stage {
  SplashKvLayer layer;
  uint32_t head, stride, firstKey, firstRow, queries, keys, blocks;
};

std::string attentionProgram(const ane::Surface &keys, const ane::Surface &queries, const ane::Surface &values,
                             const ane::Surface &output) {
  const auto shape = [](uint32_t groups, uint32_t height, uint32_t width) {
    return "[1," + std::to_string(groups) + "," + std::to_string(height) + "," + std::to_string(width) + "]";
  };
  const auto tensor = [&](uint32_t groups, uint32_t height, uint32_t width) {
    return "tensor<fp16," + shape(groups, height, width) + "> ";
  };
  const auto reshape = [&](uint32_t groups, uint32_t height, uint32_t width, std::string name) {
    return "reshape(x = " + name + ", shape = tensor<int32,[4]>(" + shape(groups, height, width) + "))";
  };
  const auto mm = [](std::string x, std::string y) {
    return "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + x + ", y = " + y + ")";
  };
  std::string mil = "program(1.3)\n{\nfunc blk<ios18>(" + keys.bufferType(kGroups * kGroupKeys, kWidth) + " k, " +
                    queries.bufferType(kWidth, kQueries) + " q, " + values.bufferType(kGroups * kWidth, kGroupKeys) +
                    " v) {\n";
  const auto op = [&](std::string name, uint32_t g, uint32_t h, uint32_t w, std::string operation) {
    mil += tensor(g, h, w) + name + " = " + operation + ";\n";
  };
  op("kflat", 1, kGroups * kGroupKeys, kWidth, "tensor_buffer_to_tensor<ios17>(input = k)");
  op("qflat", 1, kWidth, kQueries, "tensor_buffer_to_tensor<ios17>(input = q)");
  op("vflat", 1, kGroups * kWidth, kGroupKeys, "tensor_buffer_to_tensor<ios17>(input = v)");
  op("kt", kGroups, kGroupKeys, kWidth, reshape(kGroups, kGroupKeys, kWidth, "kflat"));
  op("vt", kGroups, kWidth, kGroupKeys, reshape(kGroups, kWidth, kGroupKeys, "vflat"));
  op("score", kGroups, kGroupKeys, kQueries, mm("kt", "qflat"));
  const std::string alongKeys = ", axes = tensor<int32,[1]>([2]), keep_dims = bool(true))";
  const std::string alongGroups = ", axes = tensor<int32,[1]>([1]), keep_dims = bool(true))";
  op("localpeak", kGroups, 1, kQueries, "reduce_max(x = score" + alongKeys);
  op("peak", 1, 1, kQueries, "reduce_max(x = localpeak" + alongGroups);
  op("center", kGroups, kGroupKeys, kQueries, "sub(x = score, y = peak)");
  op("probability", kGroups, kGroupKeys, kQueries, "exp(x = center)");
  op("localtotal", kGroups, 1, kQueries, "reduce_sum(x = probability" + alongKeys);
  op("total", 1, 1, kQueries, "reduce_sum(x = localtotal" + alongGroups);
  op("localpv", kGroups, kWidth, kQueries, mm("vt", "probability"));
  op("pv", 1, kWidth, kQueries, "reduce_sum(x = localpv" + alongGroups);
  op("flat", 1, kWidth + 2, kQueries, "concat(axis = int32(2), interleave = bool(false), values = (pv,peak,total))");
  return mil + output.bufferType(kWidth + 2, kQueries) +
         " y = tensor_to_tensor_buffer<ios17>(input = flat, interleave_factors = tensor<uint8,[4]>([1,1,1,1]), strides "
         "= tensor<int64,[4]>(" +
         output.strides(kWidth + 2) + "));\n} -> (y);\n}\n";
}
} // namespace

AnePagedPrefill::AnePagedPrefill(metal::MetalBackend &backend)
    : backend_(backend), event_(backend.newSharedEvent()),
      replay_(backend.allocateBuffer(64, metal::BufferStorage::Shared, "ANE attention replay grids")) {
  std::fill_n(static_cast<uint32_t *>(replay_.contents()), 16, 0u);
  const auto surface = [&](uint32_t height, uint32_t width) {
    return ane::Surface::create(backend, height, width, Element::Float16);
  };
  for (auto &head : heads_) {
    for (auto &slab : head.slabs) {
      slab.keys = surface(kKeys, kWidth);
      slab.values = surface(kGroups * kWidth, kGroupKeys);
    }
    for (auto &slice : head.slices) {
      slice.queries = surface(kWidth, kQueries);
      for (uint32_t s = 0; s < kMaxSlabs; ++s) {
        auto &output = slice.outputs[s];
        output = surface(kWidth + 2, kQueries);
        const auto &slab = head.slabs[s];
        if (!program_)
          program_ = std::make_unique<ane::Program>(attentionProgram(slab.keys, slice.queries, slab.values, output),
                                                    std::span<const uint8_t>{},
                                                    ane::Program::Limits{std::chrono::seconds(30), {}});
        const auto proc = program_->procedure("blk");
        std::vector<ane::Surface> inputs;
        for (const std::string &name : program_->inputs(proc)) {
          if (name == "k")
            inputs.push_back(slab.keys);
          else if (name == "q")
            inputs.push_back(slice.queries);
          else if (name == "v")
            inputs.push_back(slab.values);
          else
            throw std::runtime_error("unexpected ANE attention input");
        }
        if (inputs.size() != 3)
          throw std::runtime_error("unexpected ANE attention input count");
        slice.bindings[s] = program_->bind(proc, inputs, output);
      }
    }
  }
}

uint64_t AnePagedPrefill::plannedBytes() {
  const auto bytes = [](uint32_t h, uint32_t w) { return ane::Surface::bytes(h, w, Element::Float16); };
  const uint64_t slabs = kMaxSlabs * (bytes(kKeys, kWidth) + bytes(kGroups * kWidth, kGroupKeys));
  const uint64_t slices = kSlices * (bytes(kWidth, kQueries) + kMaxSlabs * bytes(kWidth + 2, kQueries));
  // One evaluation at a time. Reserve the service's score, centered score,
  // probability and reduction intermediates in addition to both heads' surfaces.
  return 2 * (slabs + slices) + 6 * bytes(kKeys, kQueries) + alignUp(64);
}

uint64_t AnePagedPrefill::allocatedBytes() const {
  uint64_t bytes = replay_.allocatedBytes();
  for (const auto &head : heads_) {
    for (const auto &slab : head.slabs)
      bytes += slab.keys.buffer.allocatedBytes() + slab.values.buffer.allocatedBytes();
    for (const auto &slice : head.slices) {
      bytes += slice.queries.buffer.allocatedBytes();
      for (const auto &output : slice.outputs)
        bytes += output.buffer.allocatedBytes();
    }
  }
  return bytes;
}

void AnePagedPrefill::evaluate(uint32_t slabs) {
  auto *replay = static_cast<uint32_t *>(replay_.contents());
  replay[0] = 1;
  if (retired_ || replay[2])
    return;
  try {
    for (const auto &head : heads_)
      for (const auto &slice : head.slices)
        for (uint32_t s = 0; s < slabs; ++s) {
          auto done = std::make_shared<std::promise<bool>>();
          auto result = done->get_future();
          const uint64_t ready = ++sequence_, finished = ++sequence_;
          event_.signal(ready);
          program_->enqueue(*slice.bindings[s], event_, ready, finished, [done](bool ok) { done->set_value(ok); });
          if (result.wait_until(AwakeClock::now() + std::chrono::seconds(5)) != std::future_status::ready ||
              !result.get())
            throw std::runtime_error("ANE attention evaluation failed or timed out");
        }
    replay[0] = 0;
  } catch (const std::exception &error) {
    retired_ = true;
    replay[1] = 1;
    logLine("Retiring ANE paged prefill: ", error.what());
  }
}

bool AnePagedPrefill::add(metal::CommandGraph &graph, const ExecutionPlans &plans, const AttentionPlan &full,
                          const kv::ChunkedPrefillParams &sequence, const AttentionHistory &history,
                          const AttentionRows &rows, const AttentionOutputRows &output, metal::MetalBuffer queries,
                          metal::MetalBuffer partials, metal::MetalBuffer statistics) {
  const uint32_t slabs = std::min(kMaxSlabs, sequence.committed_tokens / (4 * kKeys));
  if (retired_ || !slabs || sequence.chunk_tokens != kRows || rows.rows != kRows || rows.tree ||
      full.dispatches().size() != 1 || full.sequences().size() != 1 || full.sequences().front().firstTile ||
      full.sparse || full.sinks || history.blocks.stride || output.output != AttentionOutput::Every ||
      output.input != LinearInput::Plain || full.layout.format != kv::Format::BFloat16 || full.queryHeads != 16 ||
      full.layout.kvHeads != 2 || full.layout.headDimension != kWidth)
    return false;
  const uint32_t off = slabs * kKeys;
  const uint64_t tableOffset = (off / kv::kPageTokens) * sizeof(SplashKvPage);
  auto tail = history;
  tail.pageTable = backend_.view(history.pageTable, tableOffset, history.pageTable.sizeBytes() - tableOffset);
  auto chunk = sequence;
  chunk.committed_tokens -= off;
  chunk.page_table_entries -= off / kv::kPageTokens;
  const auto suffix =
      plans.attention(std::span(&chunk, 1), 16, full.layout, {partials.sizeBytes(), statistics.sizeBytes()});
  if (suffix.dispatches().size() != 1)
    return false;
  if (!announced_) {
    logLine("M2 ANE paged prefill: ", sequence.chunk_tokens, " query rows, ", off, " older tokens, ", allocatedBytes(),
            " shared bytes.");
    announced_ = true;
  }
  graph.add("ane_paged_begin", {replay_}, {1, 1, 1}, {1, 1, 1});
  std::vector<metal::MetalBuffer> writes{replay_};
  for (uint32_t h = 0; h < heads_.size(); ++h) {
    const auto &head = heads_[h];
    Stage cfg{history.kv, h, sequence.chunk_stride, 0, 0, kQueries, kGroupKeys, kGroups};
    for (uint32_t s = 0; s < slabs; ++s) {
      cfg.firstKey = s * kKeys;
      graph.add("ane_paged_keys_values",
                {history.pageTable, head.slabs[s].keys.buffer, head.slabs[s].values.buffer, replay_}, cfg,
                {kWidth / 32, kKeys / 8, 1}, {32, 8, 1});
    }
    for (uint32_t q = 0; q < kSlices; ++q) {
      cfg.firstRow = q * (kRows / kSlices);
      graph.add("ane_paged_queries", {queries, head.slices[q].queries.buffer, replay_}, cfg,
                {kWidth / 32, kQueries / 8, 1}, {32, 8, 1});
      for (uint32_t s = 0; s < slabs; ++s)
        writes.push_back(head.slices[q].outputs[s].buffer);
    }
  }
  graph.host([this, slabs] { evaluate(slabs); }, {}, metal::HostStepGpu::Idle, {},
             [&] {
               (void)PagedAttention::addAttention(graph, suffix, queries, partials, statistics, std::span(&chunk, 1),
                                                  std::span(&tail, 1), rows, output);
             },
             std::move(writes));
  for (uint32_t h = 0; h < heads_.size(); ++h)
    for (uint32_t q = 0; q < kSlices; ++q) {
      const auto &slice = heads_[h].slices[q];
      metal::BufferList args{partials, statistics, output.hidden, output.packed};
      for (uint32_t s = 0; s < kMaxSlabs; ++s)
        args.push_back(slice.outputs[std::min(s, slabs - 1)].buffer);
      args.push_back(replay_);
      std::array<uint32_t, 4> cfg{h, q * (kRows / kSlices), slabs, suffix.sequences().front().splits};
      graph.add("ane_paged_join", std::move(args), cfg, {kWidth / 32, kQueries / 8, 1}, {32, 8, 1});
    }
  const auto &dispatch = full.dispatches().front();
  const auto split = full.splitGroups(dispatch), reduce = full.reduceGroups(dispatch);
  const std::array<uint32_t, 6> grids{uint32_t(split.x),  uint32_t(split.y),  uint32_t(split.z),
                                      uint32_t(reduce.x), uint32_t(reduce.y), uint32_t(reduce.z)};
  graph.add("ane_paged_replay", {replay_}, grids, {1, 1, 1}, {1, 1, 1});
  (void)PagedAttention::addAttention(graph, full, queries, partials, statistics, std::span(&sequence, 1),
                                     std::span(&history, 1), rows, output, {}, replay_);
  return true;
}
} // namespace splash::ops
