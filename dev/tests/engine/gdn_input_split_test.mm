// Real Q8 planes, BNNS, ANE and ordinary Metal submission. No model files.
#include "TestChecks.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ops/AneQ8Prefill.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>

namespace {
using namespace splash;
using test::require;
using P = ops::AneQ8Prefill;
using Faults = ane::ProgramInstrumentation::Faults;
constexpr uint32_t live = 8192 + 4096 + 64;
using metal::MetalBuffer;

void run(metal::MetalBackend &backend, Faults faults, bool failure, bool overflow = false) {
  const auto make = [&](uint64_t bytes) {
    auto b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "GDN split fixture");
    std::memset(b.contents(), 0, bytes);
    return b;
  };
  // One signed code per output, at different positions in Q80's packed words. Powers of two
  // are exactly representable on every path. Overflow only the first BNNS result column.
  const auto segment = [&](uint32_t offset, uint32_t n) {
    auto codes = make(n * P::inputs), scales = make(n * P::inputs / 16);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t k = (i * 37 + offset / 64) % P::inputs;
      const uint64_t block = quant_tile_index(i, k / 32, P::inputs / 32);
      const uint32_t word = (k / 4) % 8;
      const bool large = overflow && i + offset == P::columns;
      static_cast<int8_t *>(codes.contents())[32 * block + 4 * (2 * (word % 4) + word / 4) + k % 4] =
          large ? 4 : (i % 2 ? -1 : 1);
      static_cast<_Float16 *>(scales.contents())[block] = large ? 32768 : 1;
    }
    auto s = ops::QuantizedSegment::planes(GGUF_FMT_Q80, n, P::inputs, codes, {}, scales);
    s.columnOffset = offset;
    return s;
  };
  auto tail = make(64 * P::inputs * sizeof(float));
  for (uint32_t i = 0; i < 64; ++i) static_cast<float *>(tail.contents())[i * P::inputs + i] = 1;
  auto ab = ops::QuantizedSegment::floats(64, P::inputs, tail);
  ab.columnOffset = 12288;
  const ops::Projection p(P::stride, P::inputs, {{segment(0, 8192), segment(8192, 4096), ab}});
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Prefill);
  require(P::supported(linear, p), "auto did not select the BF16 projection");
  auto wrong = p;
  wrong.lora.rank = 1;
  require(!P::supported(linear, wrong), "LoRA update was ignored");
  wrong = p;
  wrong.destination = ops::FloatOutput::Float32;
  require(!P::supported(linear, wrong), "FP32 output split");
  wrong = p;
  wrong.outputSize = 12288;
  require(!P::supported(linear, wrong), "unpadded projection split");

  ane::ProgramInstrumentation::arm(faults);
  auto split = std::make_shared<P>(backend);
  require(split->allocatedBytes() + P::serviceReserve() <= P::plannedBytes(), "GDN split exceeded plan");
  metal::CommandGraph reference, graph;
  std::array<MetalBuffer, 2> expected, actual;
  for (uint32_t chunk = 0; chunk < 2; ++chunk) {
    auto input = make(2 * P::rows * P::inputs);
    auto *x = static_cast<uint16_t *>(input.contents());
    for (uint32_t r = 0; r < P::rows; ++r)
      for (uint32_t k = 0; k < P::inputs; ++k)
        x[r * P::inputs + k] = static_cast<uint16_t>(0x3f80 + 128 * ((r + k / 3 + chunk) % 4));
    expected[chunk] = make(2 * P::rows * P::stride);
    actual[chunk] = make(2 * P::rows * P::stride);
    linear.add(reference, {.input = input, .output = expected[chunk]}, p, linear.plan(p, P::rows));
    require(split->add(graph, linear, input, actual[chunk], p, chunk != 0), "full input missed split");
  }
  size_t stages = 0, grids = 0;
  MetalBuffer stagedInput;
  for (const auto &d : graph.dispatches()) {
    if (d.pipelineName == "ane_q8_weights") ++stages;
    if (d.pipelineName == "ane_q8_input") stagedInput = d.buffers[1].buffer;
    if (!d.indirectThreadgroups.buffer) continue;
    ++grids;
    GgufPrefillParams params{};
    require(d.bytes.size() == 1 && d.bytes[0].sizeBytes == sizeof(params), "wrong indirect ABI");
    std::memcpy(&params, d.bytes[0].data, sizeof(params));
    require(d.pipelineName == "gguf_prefill_q80_a" && params.segments.out_stride == P::stride &&
                params.segments.cols[0] == P::offloaded && d.threadgroups.y == 1 &&
                d.threadgroups.x == gguf_prefill_groups(P::rows, params.whole_groups) * (P::offloaded / 64),
            "wrong fallback dimensions");
  }
  require(stages == 2 && grids == 2 && stagedInput, "weights not reused or missing indirect dispatch");
  static_cast<void>(backend.submitCommandAsync(reference.command()).wait());
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  require(split->successes() == (failure ? 0u : 2u) && split->fallbacks() == (failure ? 2u : 0u),
          "unexpected split/fallback counts");
  for (size_t c = 0; c < 2; ++c) {
    const auto *want = static_cast<const uint16_t *>(expected[c].contents());
    const auto *got = static_cast<const uint16_t *>(actual[c].contents());
    for (size_t r = 0; r < P::rows; ++r) {
      const size_t base = r * P::stride;
      if (std::memcmp(want + base, got + base, live * 2))
        throw std::runtime_error("GDN split differs from GPU at chunk " + std::to_string(c) +
                                 " row " + std::to_string(r));
      for (size_t j = live; j < P::stride; ++j) require(!got[base + j], "padding overwritten");
    }
  }
  if (failure) {
    // The second chunk starts at 2, the first at 1. A late ANE still owns the first chunk.
    require(*static_cast<const uint16_t *>(stagedInput.contents()) == 0x3c00, "retired input overwritten");
    metal::CommandGraph next;
    require(!split->add(next, linear, {}, {}, p, false) && next.empty(), "retired program reused");
  }
}
// Both output projections load a single Q80 tensor, with independent identities.
void runOutputs(metal::MetalBackend &backend, Faults faults, unsigned good) {
  constexpr uint32_t k = 4096, n = 2048, rows = P::rows;
  constexpr auto kind = P::Kind::Output;
  using Site = P::Site;
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Prefill);
  const auto make = [&](size_t bytes) {
    auto b = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "Q8 mixer output fixture");
    std::memset(b.contents(), 0, bytes);
    return b;
  };
  const auto projection = [&](int sign) {
    auto codes = make(n * k), scales = make(n * k / 16);
    for (uint32_t c = 0; c < n; ++c) {
      const uint32_t i = (37 * c + 11) % k, word = i / 4 % 8;
      const uint64_t block = quant_tile_index(c, i / 32, k / 32);
      static_cast<int8_t *>(codes.contents())[32 * block + 4 * (2 * (word % 4) + word / 4) + i % 4] =
          c % 2 ? -sign : sign;
      static_cast<_Float16 *>(scales.contents())[block] = 1;
    }
    return ops::Projection(n, k, {{ops::QuantizedSegment::planes(GGUF_FMT_Q80, n, k, codes, {}, scales)}});
  };
  const auto a = projection(1), b = projection(-1);
  require(P::supported(linear, a, kind) && !P::supported(linear, a), "wrong output mode");
  auto wrong = a;
  wrong.lora.rank = 1;
  require(!P::supported(linear, wrong, kind), "output ignored LoRA");
  wrong = a;
  wrong.destination = ops::FloatOutput::Float32;
  require(!P::supported(linear, wrong, kind), "FP32 output split");
  auto half = a.blocks().segments.front();
  half.outputSize = 1024;
  auto tail = half;
  tail.columnOffset = 1024;
  require(!P::supported(linear, ops::Projection(n, k, {{half, tail}}), kind), "split output planes accepted");
  half.formatId = GGUF_FMT_Q4K;
  half.outputSize = n;
  require(!P::supported(linear, ops::Projection(n, k, {{half}}), kind), "Q4 output accepted");

  ane::ProgramInstrumentation::arm(faults);
  auto split = std::make_shared<P>(backend, kind);
  require(split->allocatedBytes() + P::serviceReserve(kind) <= P::plannedBytes(kind), "output exceeded plan");
  // End faulty graphs on B so an illegal weight write after retirement stays visible.
  // A,A,B,B,A exercises both epilogues at both sites, two reuses and a reload.
  const uint32_t count = good == 5 ? 5 : 3;
  const ops::Projection *staged = nullptr;
  std::array<MetalBuffer, 5> expected, actual;
  metal::CommandGraph reference, graph;
  for (uint32_t chunk = 0; chunk < count; ++chunk) {
    const auto site = chunk == 2 || chunk == 3 ? Site::Attention : Site::Gdn;
    const auto &p = site == Site::Attention ? b : a;
    auto input = make(2 * rows * k);
    auto *x = static_cast<uint16_t *>(input.contents());
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t i = 0; i < k; ++i)
        x[r * k + i] = 0x3f80 + 128 * ((r + i / 3 + chunk) % 4);
    MetalBuffer residual;
    if (chunk == 1 || chunk == 2) {
      residual = make(2 * rows * n);
      std::fill_n(static_cast<uint16_t *>(residual.contents()), rows * n, 0x4180);
    }
    expected[chunk] = make(2 * rows * n);
    actual[chunk] = make(2 * rows * n);
    const auto ep = residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None;
    linear.add(reference, {.input = input, .output = expected[chunk], .residual = residual}, p, linear.plan(p, rows, ep));
    require(split->addOutput(graph, linear, input, actual[chunk], p, staged, site, residual), "missed output");
  }
  uint32_t stages = 0, grids = 0, tails = 0;
  MetalBuffer weights, input;
  for (const auto &d : graph.dispatches()) {
    require(!d.pipelineName.starts_with("cpu_q8_"), "output used BNNS");
    if (d.pipelineName == "ane_q8_weights") {
      ++stages;
      weights = d.buffers[2].buffer;
    }
    if (d.pipelineName == "ane_q8_input") input = d.buffers[1].buffer;
    if (!d.pipelineName.starts_with("gguf_prefill_")) continue;
    const bool fallback = bool(d.indirectThreadgroups.buffer);
    const auto chunk = fallback ? grids++ : tails++;
    GgufPrefillParams params{};
    require(d.bytes.size() == 1 && d.bytes[0].sizeBytes == sizeof(params), "output grid ABI");
    std::memcpy(&params, d.bytes[0].data, sizeof(params));
    require(d.pipelineName == (chunk == 1 || chunk == 2 ? "gguf_prefill_q80_r" : "gguf_prefill_q80_a") &&
                params.segments.input_size == k && params.segments.out_stride == n &&
                params.segments.cols[0] == 1024 && params.segments.offset[0] == (fallback ? 0u : 1024u) &&
                d.threadgroups.x == gguf_prefill_groups(rows, params.whole_groups) * 16,
            "output prefix, tail or residual grid mismatch");
  }
  require(stages == (count == 5 ? 3u : 2u) && grids == count && tails == count && weights && input, "output reuse or grids");
  static_cast<void>(backend.submitCommandAsync(reference.command()).wait());
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  for (unsigned c = 0; c < count; ++c)
    require(!std::memcmp(actual[c].contents(), expected[c].contents(), 2 * rows * n), "output differs from GPU");
  require(split->successes(Site::Attention) == (good == 5 ? 2u : 0u) &&
              split->successes(Site::Gdn) == good - (good == 5 ? 2u : 0u) &&
              split->fallbacks() == count - good && split->fallbacks(Site::Attention) == (good == 5 ? 0u : 1u),
          "output counters");
  if (good < count) {
    require(*static_cast<const uint16_t *>(input.contents()) == 0x3c00 + good * 1024 &&
                static_cast<const uint16_t *>(weights.contents())[11] == (good == 2 ? 0xbc00 : 0x3c00),
            "late output evaluation lost its input or weights");
    metal::CommandGraph next;
    require(!split->addOutput(next, linear, {}, {}, a, staged, Site::Gdn, {}) && next.empty(), "retired output reused");
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  try {
    splash::metal::MetalBackend backend(argv[1]);
    require(P::eligible(backend.capabilities(), true, true, true), "requires Apple M2 Max 30");
    run(backend, {}, false);
    run(backend, {.throwingEnqueue = 1}, true);
    run(backend, {.failingEvaluation = 1}, true);
    run(backend, {.poisonedEvaluation = 1}, true);
    run(backend, {}, true, true);
    run(backend, {.delayedEvaluation = 1, .delay = std::chrono::milliseconds(6000)}, true);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    runOutputs(backend, {}, 5);
    runOutputs(backend, {.throwingEnqueue = 1}, 0);
    runOutputs(backend, {.failingEvaluation = 2}, 1);
    runOutputs(backend, {.poisonedEvaluation = 3}, 2);
    runOutputs(backend, {.delayedEvaluation = 1, .delay = std::chrono::milliseconds(6000)}, 0);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::cout << "PASS GDN input and mixer outputs, reuse, residual, fallback and late completion\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
