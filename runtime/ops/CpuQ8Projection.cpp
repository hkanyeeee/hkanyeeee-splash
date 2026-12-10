#include "ops/CpuQ8Projection.hpp"

#include "Checked.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>

namespace splash::ops {
namespace {
BNNSNDArrayDescriptor matrix(uint32_t height, uint32_t width, void *data = nullptr) {
  BNNSNDArrayDescriptor d{};
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.data_type = BNNSDataTypeFloat16;
  d.size[0] = width;
  d.size[1] = height;
  d.data = data;
  return d;
}

// Use the direct matmul API so the caller can budget and supply all workspace.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
ssize_t workspaceBytes() {
  using P = CpuQ8Projection;
  static const auto bytes = [] {
    const auto x = matrix(P::rows, P::width), w = matrix(P::columns, P::width), y = matrix(P::rows, P::columns);
    return BNNSMatMulWorkspaceSize(false, true, 1, &x, &w, &y, nullptr);
  }();
  return bytes;
}
} // namespace

bool CpuQ8Projection::supported(uint32_t inputs, uint32_t offloaded) {
  const bool split = (rows == 1024 && offloaded == 6144) || (rows == 2048 && offloaded == 7168);
  return split && inputs == width && workspaceBytes() >= 0;
}

uint64_t CpuQ8Projection::plannedBytes() {
  return alignUp(2 * rows * width) + alignUp(2 * columns * width) + alignUp(2 * rows * columns) +
         alignUp(std::max<ssize_t>(1, workspaceBytes()));
}

CpuQ8Projection::CpuQ8Projection(metal::MetalBackend &backend)
    : input(backend.allocateBuffer(2 * rows * width, metal::BufferStorage::Shared, "CPU GDN input")),
      weights(backend.allocateBuffer(2 * columns * width, metal::BufferStorage::Shared, "CPU GDN weights")),
      output(backend.allocateBuffer(2 * rows * columns, metal::BufferStorage::Shared, "CPU GDN output")),
      workspace(backend.allocateBuffer(std::max<ssize_t>(1, workspaceBytes()), metal::BufferStorage::Shared,
                                       "CPU GDN matmul workspace")) {}

uint64_t CpuQ8Projection::allocatedBytes() const {
  return input.allocatedBytes() + weights.allocatedBytes() + output.allocatedBytes() + workspace.allocatedBytes();
}

bool CpuQ8Projection::evaluate() {
  const auto x = matrix(rows, width, input.contents()), w = matrix(columns, width, weights.contents()),
             y = matrix(rows, columns, output.contents());
  return BNNSMatMul(false, true, 1, &x, &w, &y, workspace.contents(), nullptr) == 0;
}
#pragma clang diagnostic pop
} // namespace splash::ops
