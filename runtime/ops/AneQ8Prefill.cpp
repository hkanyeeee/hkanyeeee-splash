#include "ops/AneQ8Prefill.hpp"
#include "StderrLine.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/Gguf.h"

#include <array>
#include <chrono>
#include <future>

namespace splash::ops {
namespace {
constexpr uint32_t rows = 512, inputs = 2048, columns = 4096, stride = 12544;
std::string tensor(uint32_t height, uint32_t width) {
  return "tensor<fp16, [1, 1, " + std::to_string(height) + ", " + std::to_string(width) + "]>";
}
}

AneQ8Prefill::AneQ8Prefill(metal::MetalBackend &backend)
    : backend_(backend), weights_(ane::Surface::create(backend, columns, inputs, ane::Surface::Element::Float16)),
      input_(ane::Surface::create(backend, inputs, rows, ane::Surface::Element::Float16)),
      output_(ane::Surface::create(backend, columns, rows, ane::Surface::Element::Float16)),
      tail_(backend.allocateBuffer(uint64_t{rows} * (stride - columns) * 2, metal::BufferStorage::Shared, "Q8 GPU columns")),
      fallbackGrid_(backend.allocateBuffer(3 * sizeof(uint32_t), metal::BufferStorage::Shared, "Q8 fallback grid")),
      event_(backend.newSharedEvent()) {
  const std::string mil = "program(1.3)\n{\n func dense<ios18>(" + weights_.bufferType(columns,inputs) +
      " w, " + input_.bufferType(inputs,rows) + " x) {\n" + tensor(columns,inputs) +
      " wt = tensor_buffer_to_tensor<ios17>(input = w);\n" + tensor(inputs,rows) +
      " xt = tensor_buffer_to_tensor<ios17>(input = x);\n" + tensor(columns,rows) +
      " out = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n" +
      output_.bufferType(columns,rows) + " y = tensor_to_tensor_buffer<ios17>(input = out, interleave_factors = "
      "tensor<uint8,[4]>([1,1,1,1]), strides = tensor<int64,[4]>(" + output_.strides(columns) + "));\n } -> (y);\n}\n";
  program_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{}, ane::Program::Limits{std::chrono::seconds(30),{}});
  const auto proc = program_->procedure("dense");
  std::vector<ane::Surface> args;
  for (const auto &name : program_->inputs(proc)) args.push_back(name == "w" ? weights_ : input_);
  binding_ = std::make_unique<ane::Program::Binding>(program_->bind(proc,args,output_));
  logLine("Q8 prefill split ready with ", columns, " ANE columns.");
}

void AneQ8Prefill::evaluate() {
  bool ok = false;
  if (!retired_) {
    try {
      const uint64_t ready = ++sequence_, done = ++sequence_;
      const auto result = std::make_shared<std::promise<bool>>();
      auto finished = result->get_future();
      event_.signal(ready);
      program_->enqueue(*binding_,event_,ready,done,[result](bool success){ result->set_value(success); });
      ok = finished.wait_for(std::chrono::seconds(5)) == std::future_status::ready && finished.get();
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
}

bool AneQ8Prefill::add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
                       metal::MetalBuffer output, LinearScratch scratch, const Projection &p) {
  const auto &first = p.blocks().segments.front();
  if (retired_ || p.rotation || p.planeInputs() || p.inputSize != inputs || p.outputSize != stride ||
      first.formatId != GGUF_FMT_Q80 || first.isFloat() || first.outputSize <= columns || first.columnOffset)
    return false;
  BlockWeights blocks{p.blocks().segments};
  Projection firstTensor(first.outputSize,inputs,{{first}});
  blocks.segments.front() = firstTensor.rows(backend_,{{columns,first.outputSize-columns}}).blocks().segments.front();
  for (size_t i=1; i<blocks.segments.size(); ++i) blocks.segments[i].columnOffset -= columns;
  Projection tail(stride-columns,inputs,std::move(blocks));
  const std::array dims{rows,inputs,columns,stride};
  graph.add("ane_q8_weights",{first.plane0,first.meta,weights_.buffer},dims,{columns*inputs/256,1,1},{256,1,1});
  graph.add("ane_q8_input",{input,input_.buffer},dims,{inputs/32,rows/32,1},{256,1,1});
  graph.host([this]{evaluate();},{},metal::HostStepGpu::Idle,{},[&] {
    linear.addProjection(graph,input,tail,tail_,rows,scratch);
  },{fallbackGrid_,output_.buffer});
  graph.add("ane_q8_tail",{tail_,output},dims,{rows*(stride-columns)/256,1,1},{256,1,1});
  graph.add("ane_q8_output",{output_.buffer,output},dims,{rows/32,columns/32,1},{256,1,1});
  graph.add("gguf_prefill_mma_q80_a",{input,first.plane0,first.plane1Slot(),first.meta,output},
            GgufPrefillParams{inputs,rows,stride,0},{rows/64,columns/64,1},
            metal::IndirectGrid{fallbackGrid_,0},{128,1,1});
  return true;
}
} // namespace splash::ops
