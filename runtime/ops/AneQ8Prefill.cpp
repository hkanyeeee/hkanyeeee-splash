#include "ops/AneQ8Prefill.hpp"
#include "StderrLine.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/Gguf.h"
#include "ops/KernelSelection.hpp"

#include <array>
#include <chrono>
#include <future>

namespace splash::ops {
namespace {
constexpr uint32_t rows = SPLASH_PREFILL_TOKEN_BUDGET;
std::string tensor(uint32_t height, uint32_t width) {
  return "tensor<fp16, [1, 1, " + std::to_string(height) + ", " + std::to_string(width) + "]>";
}
} // namespace

AneQ8Prefill::AneQ8Prefill(metal::MetalBackend &backend, uint32_t inputWidth, uint32_t outputWidth, uint32_t aneColumns)
    : backend_(backend), inputs(inputWidth), stride(outputWidth), columns(aneColumns),
      input_(ane::Surface::create(backend, inputs, rows, ane::Surface::Element::Float16)),
      output_(ane::Surface::create(backend, columns, rows, ane::Surface::Element::Float16)),
      fallbackGrid_(backend.allocateBuffer(4 * sizeof(uint32_t), metal::BufferStorage::Shared, "Q8 fallback grid")),
      event_(backend.newSharedEvent()) {}

AneQ8Prefill::Layer &AneQ8Prefill::prepare(const Projection &projection) {
  const Projection *key = &projection;
  if (auto cached = layers_.find(key); cached != layers_.end())
    return *cached->second;
  std::vector<_Float16> values;
  std::string weightTensor;
  {
    const auto &segment = projection.blocks().segments.front();
    const auto *codes = static_cast<const int8_t *>(segment.plane0.contents());
    const auto *scales = static_cast<const _Float16 *>(segment.meta.contents());
    if (!codes || !scales)
      throw std::runtime_error("Q8 planes are not CPU visible");
    values.resize(size_t{columns} * inputs);
    for (uint32_t column = 0; column < columns; ++column) {
      for (uint32_t group = 0; group < inputs / 32; ++group) {
        const size_t block = (size_t{column / 64} * (inputs / 32) + group) * 64 + column % 64;
        for (uint32_t i = 0; i < 32; ++i) {
          const uint32_t offset = 8 * ((i % 16) / 4) + i % 4 + (i >= 16 ? 4 : 0);
          values[size_t{column} * inputs + group * 32 + i] = float(codes[block * 32 + offset]) * float(scales[block]);
        }
      }
    }
    weightTensor = "const()[name = string(\"weights\"), val = " + tensor(columns, inputs) +
                   "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(64)))]";
  }
  const std::string mil = "program(1.3)\n{\n func dense<ios18>(" + input_.bufferType(inputs, rows) + " x) {\n" +
                          tensor(columns, inputs) + " wt = " + weightTensor + ";\n" + tensor(inputs, rows) +
                          " xt = tensor_buffer_to_tensor<ios17>(input = x);\n" + tensor(columns, rows) +
                          " out = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n" +
                          output_.bufferType(columns, rows) +
                          " y = tensor_to_tensor_buffer<ios17>(input = out, interleave_factors = "
                          "tensor<uint8,[4]>([1,1,1,1]), strides = tensor<int64,[4]>(" +
                          output_.strides(columns) + "));\n } -> (y);\n}\n";
  auto layer = std::make_unique<Layer>();
  layer->program = std::make_unique<ane::Program>(mil, ane::constantBlob(values),
                                                  ane::Program::Limits{std::chrono::seconds(30), {}});
  const auto proc = layer->program->procedure("dense");
  if (layer->program->inputs(proc) != std::vector<std::string>{"x"})
    throw std::runtime_error("unexpected ANE projection input");
  const std::array arguments{input_};
  layer->binding = std::make_unique<ane::Program::Binding>(layer->program->bind(proc, arguments, output_));
  auto it = layers_.emplace(key, std::move(layer)).first;
  if (layers_.size() == 1 || layers_.size() == 30)
    logLine("Q8 prefill split loaded ", layers_.size(), " layer programs of ", columns, " columns.");
  return *it->second;
}

void AneQ8Prefill::evaluate(Layer &layer) {
  bool ok = false;
  if (!retired_) {
    try {
      const uint64_t ready = ++sequence_, done = ++sequence_;
      const auto result = std::make_shared<std::promise<bool>>();
      auto finished = result->get_future();
      event_.signal(ready);
      layer.program->enqueue(*layer.binding, event_, ready, done,
                             [result](bool success) { result->set_value(success); });
      ok = finished.wait_until(AwakeClock::now() + std::chrono::seconds(5)) == std::future_status::ready &&
           finished.get();
    } catch (const std::exception &error) {
      logLine("Q8 prefill split evaluation failed: ", error.what());
    }
    if (!ok) {
      retired_ = true;
      logLine("Q8 prefill split retired; GPU is computing the missing columns.");
    }
  }
  auto *grid = static_cast<uint32_t *>(fallbackGrid_.contents());
  grid[0] = ok ? 0 : rows / 64;
  grid[1] = columns / 64;
  grid[2] = 1;
  grid[3] = ok;
}

bool AneQ8Prefill::add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
                       metal::MetalBuffer output, const Projection &p,
                       metal::MetalBuffer residual) {
  if (p.blocks().segments.empty())
    return false;
  const auto &first = p.blocks().segments.front();
  if (retired_ || p.rotation || p.planeInputs() || p.inputSize != inputs || p.outputSize != stride ||
      first.formatId != GGUF_FMT_Q80 || first.isFloat() || first.outputSize <= columns || first.columnOffset)
    return false;
  if (residual && p.blocks().segments.size() != 1)
    return false;
  Layer *layer;
  try {
    layer = &prepare(p);
  } catch (const std::exception &error) {
    logLine("Q8 prefill split unavailable: ", error.what());
    retired_ = true;
    return false;
  }
  const auto &segments = p.blocks().segments;
  Projection firstTensor(first.outputSize, inputs, {{first}});
  const auto remaining =
      firstTensor.rows(backend_, {{columns, first.outputSize - columns}}).blocks().segments.front();
  const std::array dims{rows, inputs, columns, stride};
  graph.add("ane_q8_input", {input, input_.buffer}, dims, {inputs / 32, rows / 32, 1}, {256, 1, 1});
  graph.host([this, layer] { evaluate(*layer); }, {}, metal::HostStepGpu::Idle, {},
             [&] {
               const auto gpuColumns = [&](const QuantizedSegment &segment, uint32_t offset) {
                 if (segment.isFloat()) {
                   addGgufFloat(graph, input, segment, output, rows, stride, offset, p.destination,
                                selectFloatTile(linear.calibration(), rows, segment.outputSize, segment.formatId));
                   return;
                 }
                 metal::BufferList bindings{input, segment.plane0, segment.plane1Slot(), segment.meta, output};
                 if (residual) bindings.push_back(residual);
                 const std::string kernel = std::string("gguf_prefill_mma_") + segment.name() + (residual ? "_r" : "_a");
                 graph.add(kernel, std::move(bindings), GgufPrefillParams{inputs, rows, stride, offset},
                           {rows / 64, segment.outputSize / GGUF_TILE_COLUMNS, 1}, {128, 1, 1});
               };
               gpuColumns(remaining, columns);
               for (const auto &segment : std::span(segments).subspan(1))
                 gpuColumns(segment, segment.columnOffset);
             },
             {fallbackGrid_, output_.buffer});
  metal::BufferList fallback{input, first.plane0, first.plane1Slot(), first.meta, output};
  if (residual) {
    graph.add("ane_q8_validate", {output_.buffer, fallbackGrid_}, dims, {rows * columns / (256 * 4), 1, 1}, {256, 1, 1});
    graph.add("ane_q8_residual", {output_.buffer, residual, output, fallbackGrid_}, dims, {rows / 32, columns / 32, 1},
              {256, 1, 1});
    fallback.push_back(residual);
  } else {
    graph.add("ane_q8_output", {output_.buffer, output, fallbackGrid_}, dims, {rows / 32, columns / 32, 1},
              {256, 1, 1});
  }
  graph.add(residual ? "gguf_prefill_mma_q80_r" : "gguf_prefill_mma_q80_a", std::move(fallback),
            GgufPrefillParams{inputs, rows, stride, 0}, {rows / 64, columns / 64, 1},
            metal::IndirectGrid{fallbackGrid_, 0}, {128, 1, 1});
  return true;
}
} // namespace splash::ops
