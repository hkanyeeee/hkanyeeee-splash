#include "ops/AneQ8Prefill.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/Gguf.h"
#include "ops/KernelSelection.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <vector>

namespace splash::ops {
namespace {
std::string tensor(uint32_t height, uint32_t width) {
  return "tensor<fp16, [1, 1, " + std::to_string(height) + ", " + std::to_string(width) + "]>";
}
} // namespace

AneQ8Prefill::AneQ8Prefill(metal::MetalBackend &backend, Kind kind)
    : backend_(backend), kind_(kind), dims_(shape(kind)),
      cpu_(kind == Kind::GdnInput ? std::make_unique<CpuQ8Projection>(backend) : nullptr),
      weights_(ane::Surface::create(backend, dims_.n, dims_.k, ane::Surface::Element::Float16)),
      input_(ane::Surface::create(backend, dims_.k, rows, ane::Surface::Element::Float16)),
      output_(ane::Surface::create(backend, dims_.n, rows, ane::Surface::Element::Float16)),
      fallbackGrid_(backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "Q8 fallback grid")),
      event_(backend.newSharedEvent()) {
  static_cast<uint32_t *>(fallbackGrid_.contents())[3] = 0;
  const uint32_t columns = dims_.n, inputs = dims_.k;
  const std::string mil = "program(1.3)\n{\n func dense<ios18>(" + weights_.bufferType(columns, inputs) +
                          " w, " + input_.bufferType(inputs, rows) + " x) {\n" + tensor(columns, inputs) +
                          " wt = tensor_buffer_to_tensor<ios17>(input = w);\n" + tensor(inputs, rows) +
                          " xt = tensor_buffer_to_tensor<ios17>(input = x);\n" + tensor(columns, rows) +
                          " out = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n" +
                          output_.bufferType(columns, rows) +
                          " y = tensor_to_tensor_buffer<ios17>(input = out, interleave_factors = "
                          "tensor<uint8,[4]>([1,1,1,1]), strides = tensor<int64,[4]>(" +
                          output_.strides(columns) + "));\n } -> (y);\n}\n";
  program_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{},
                                             ane::Program::Limits{std::chrono::seconds(30), {}});
  const auto proc = program_->procedure("dense");
  const auto &names = program_->inputs(proc);
  if (names.size() != 2 || std::count(names.begin(), names.end(), "x") != 1 ||
      std::count(names.begin(), names.end(), "w") != 1)
    throw std::runtime_error("unexpected ANE projection inputs");
  const std::array args{names.front() == "x" ? input_ : weights_, names.back() == "x" ? input_ : weights_};
  binding_ = std::make_unique<ane::Program::Binding>(program_->bind(proc, args, output_));
}


namespace {
uint64_t surfaces(AneQ8Prefill::Kind kind) {
  const auto dims = AneQ8Prefill::shape(kind);
  using P = AneQ8Prefill;
  constexpr auto fp16 = ane::Surface::Element::Float16;
  return ane::Surface::bytes(dims.n, dims.k, fp16) + ane::Surface::bytes(dims.k, P::rows, fp16) +
         ane::Surface::bytes(dims.n, P::rows, fp16);
}

// Check FP16 exponent bits even in a fast-math build, before either region is published.
bool finiteHalf(const metal::MetalBuffer &buffer, size_t count) {
  const auto *bits = static_cast<const uint16_t *>(buffer.contents());
  uint16_t largest = 0;
  for (size_t i = 0; i < count; ++i) largest = std::max(largest, uint16_t(bits[i] & 0x7fff));
  return largest < 0x7c00;
}
} // namespace

AneQ8Prefill::~AneQ8Prefill() {
  for (auto site : {Site::Gdn, Site::Attention})
    if (kind_ == Kind::Output || site == Site::Gdn)
      logLine(label(site), " total success=", successes(site), " fallback=", fallbacks(site));
}

uint64_t AneQ8Prefill::plannedBytes(Kind kind) {
  return 2 * surfaces(kind) + alignUp(4 * sizeof(uint32_t)) +
         (kind == Kind::GdnInput ? CpuQ8Projection::plannedBytes() : 0);
}

uint64_t AneQ8Prefill::serviceReserve(Kind kind) { return surfaces(kind); }

uint64_t AneQ8Prefill::allocatedBytes() const {
  return weights_.buffer.allocatedBytes() + input_.buffer.allocatedBytes() +
         output_.buffer.allocatedBytes() + fallbackGrid_.allocatedBytes() + (cpu_ ? cpu_->allocatedBytes() : 0);
}

bool AneQ8Prefill::supported(const Linear &linear, const Projection &p, Kind kind) {
  const auto dims = shape(kind);
  if (p.inputSize != dims.k || p.outputSize != dims.pitch || p.rotation || p.planeInputs() || p.lora ||
      p.planOutputs() || p.destination != FloatOutput::BFloat16 || p.blocks().segments.empty()) return false;
  const auto &first = p.blocks().segments.front();
  if (first.isFloat() || p.isTrellis() || first.kernelFormat() != GGUF_FMT_Q80 || first.columnOffset ||
      first.outputSize <= dims.prefix) return false;
  if (kind == Kind::Output && (p.blocks().segments.size() != 1 || first.outputSize != dims.pitch ||
                               first.inputSize != dims.k || first.codes != QuantizedSegment::Codes::Whole))
    return false;
  const auto plan = linear.plan(p, rows);
  if (plan.input() != LinearInput::Plain || plan.configuration().tile != LinearTile::GgufPrefill) return false;
  for (const auto &s : p.blocks().segments) {
    if (s.outputSize % (s.isFloat() ? 8 : GGUF_TILE_COLUMNS)) return false;
    if (!s.isFloat()) requireSegmentPlanes(s, "Q8 projection");
  }
  return true;
}

void AneQ8Prefill::evaluate(uint32_t groups, Site site) {
  bool ok = false;
  const auto start = AwakeClock::now();
  if (!retired_) {
    try {
      // Even a dropped callback must not release a program still using its surfaces.
      struct Flight {
        std::shared_ptr<Flight> pending;
        std::shared_ptr<AneQ8Prefill> owner;
        std::atomic_flag reported = ATOMIC_FLAG_INIT;
        std::promise<bool> result;
      };
      auto flight = std::make_shared<Flight>();
      auto result = flight->result.get_future();
      const uint64_t ready = ++sequence_, done = ++sequence_;
      event_.signal(ready);
      flight->owner = shared_from_this();
      flight->pending = flight;
      try {
        program_->enqueue(*binding_, event_, ready, done, [flight](bool success) {
          if (!flight->reported.test_and_set()) {
            flight->result.set_value(success);
            flight->pending.reset();
          }
        });
      } catch (...) {
        if (!flight->reported.test_and_set()) flight->pending.reset();
        throw;
      }
      const bool cpu = !cpu_ || (cpu_->evaluate() && finiteHalf(cpu_->output, rows * CpuQ8Projection::columns));
      const bool completed = result.wait_until(start + std::chrono::seconds(5)) == std::future_status::ready;
      const bool ane = completed && result.get() && finiteHalf(output_.buffer, rows * dims_.n);
      ok = ane && cpu;
      if (!ok) logLine(label(site), " fallback completed=", completed, " ane=", ane, " cpu=", cpu);
    } catch (const std::exception &error) {
      logLine(label(site), " evaluation failed: ", error.what());
    } catch (...) {
      logLine(label(site), " evaluation failed");
    }
    if (!ok) retired_ = true;
  }
  // State 2 suppresses staging even for subsequent chunks encoded before retirement.
  auto *grid = static_cast<uint32_t *>(fallbackGrid_.contents());
  grid[0] = ok ? 0 : groups;
  grid[1] = grid[2] = 1;
  grid[3] = ok ? 1 : 2;
  auto &stats = counts_[size_t(site)];
  const auto count = ok ? ++stats.success : ++stats.fallback;
  if (count == 1 || count % 128 == 0)
    logLine(label(site), " success=", successes(site), " fallback=", fallbacks(site), " host_ms=", millisecondsSince(start));
}

bool AneQ8Prefill::add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
                       metal::MetalBuffer output, const Projection &p, bool reuseWeights) {
  return kind_ == Kind::GdnInput && encode(graph, linear, input, output, p, reuseWeights, Site::Gdn, {});
}

bool AneQ8Prefill::addOutput(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
                             metal::MetalBuffer output, const Projection &p, const Projection *&staged,
                             Site site, metal::MetalBuffer residual) {
  if (kind_ != Kind::Output || !encode(graph, linear, input, output, p, staged == &p, site, residual)) return false;
  staged = &p;
  return true;
}

bool AneQ8Prefill::encode(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
                          metal::MetalBuffer output, const Projection &p, bool reuseWeights, Site site,
                          metal::MetalBuffer residual) {
  if (retired_ || !supported(linear, p, kind_)) return false;
  const uint32_t inputs = dims_.k, columns = dims_.n, offloaded = dims_.prefix, stride = dims_.pitch;
  if (residual) {
    const auto plan = linear.plan(p, rows, LinearEpilogue::Residual);
    if (plan.input() != LinearInput::Plain || plan.configuration().tile != LinearTile::GgufPrefill) return false;
    requireBytes(residual, rows * stride * 2, "Q8 projection residual");
  }
  requireBytes(input, rows * inputs * 2, "Q8 projection input");
  requireBytes(output, rows * stride * 2, "Q8 projection output");
  const auto &segments = p.blocks().segments;
  const auto &first = segments.front();
  const Projection tensor(first.outputSize, inputs, {{first}});
  const auto remaining = tensor.rows(backend_, {{offloaded, first.outputSize - offloaded}}).blocks().segments.front();
  constexpr uint32_t width = CpuQ8Projection::columns;
  const std::array dims{rows, inputs, columns, stride};
  if (!reuseWeights) {
    const auto stage = [&](const QuantizedSegment &s, metal::MetalBuffer dest, uint32_t n) {
      graph.add("ane_q8_weights", {s.plane0, s.meta, dest}, std::array{rows, inputs, n, stride},
                {n * inputs / 1024, 1, 1}, {256, 1, 1});
      graph.alsoBind(fallbackGrid_);
    };
    stage(first, weights_.buffer, columns);
    if (cpu_) {
      const auto middle = tensor.rows(backend_, {{columns, width}}).blocks().segments.front();
      stage(middle, cpu_->weights, width);
    }
  }
  graph.add("ane_q8_input", {input, input_.buffer}, dims, {inputs / 32, rows / 32, 1}, {256, 1, 1});
  graph.alsoBind(fallbackGrid_);
  if (cpu_)
    graph.add("cpu_q8_input", {input, cpu_->input, fallbackGrid_}, {rows * inputs / 1024, 1, 1}, {256, 1, 1});

  // Same one-dimensional grid, plane slots and padded output pitch as Linear::addGgufPrefill.
  const auto gpu = [&](const QuantizedSegment &s, uint32_t n, uint32_t offset, bool fallback) {
    if (s.isFloat()) {
      addGgufFloat(graph, input, s, output, rows, stride, offset, p.destination, linear.floatPlan(rows, s));
      return;
    }
    const auto &cal = linear.calibration();
    const uint32_t whole = prefillWholeGroups(cal, rows, n), groups = gguf_prefill_groups(rows, whole);
    const GgufPrefillParams params{{inputs, rows, stride, {n, 0, 0}, {offset, 0, 0}}, whole,
                                   prefillWalk(cal, s.kernelFormat(), groups), inputs};
    metal::BufferList buffers{input};
    for (int i = 0; i < 3; ++i) buffers.insert(buffers.end(), {s.plane0, s.plane1Slot(), s.meta});
    buffers.insert(buffers.end(), {output, residual ? residual : output});
    const auto kernel = "gguf_prefill_" + s.name() + (residual ? "_r" : "_a");
    const metal::DispatchSize grid{groups * (n / GGUF_TILE_COLUMNS), 1, 1}, threads{GGUF_STAGED_THREADS, 1, 1};
    if (fallback)
      graph.add(kernel, std::move(buffers), params, grid, metal::IndirectGrid{fallbackGrid_, 0}, threads);
    else
      graph.add(kernel, std::move(buffers), params, grid, threads);
  };
  const uint32_t groups = gguf_prefill_groups(rows, prefillWholeGroups(linear.calibration(), rows, offloaded)) *
                          (offloaded / GGUF_TILE_COLUMNS);
  std::vector<metal::MetalBuffer> writes{fallbackGrid_, output_.buffer};
  if (cpu_) writes.insert(writes.end(), {cpu_->output, cpu_->workspace});
  graph.host([self = shared_from_this(), groups, site] { self->evaluate(groups, site); }, {},
             metal::HostStepGpu::Idle, {},
             [&] {
               gpu(remaining, remaining.outputSize, offloaded, false);
               for (const auto &s : std::span(segments).subspan(1)) gpu(s, s.outputSize, s.columnOffset, false);
             }, std::move(writes));
  if (cpu_)
    graph.add("cpu_q8_output", {cpu_->output, output, fallbackGrid_}, std::array{rows, width, stride, columns},
              {width / 128, rows / 8, 1}, {32, 8, 1});
  if (residual)
    graph.add("ane_q8_residual", {output_.buffer, residual, output, fallbackGrid_}, dims,
              {rows / 32, columns / 32, 1}, {256, 1, 1});
  else
    graph.add("ane_q8_output", {output_.buffer, output, fallbackGrid_}, dims, {rows / 32, columns / 32, 1},
              {256, 1, 1});
  gpu(first, offloaded, 0, true);
  return true;
}
} // namespace splash::ops
