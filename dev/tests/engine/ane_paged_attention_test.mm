#include "AttentionFixture.hpp"
#include "ops/AnePagedPrefill.hpp"
#include <cmath>
#include <iostream>
#include <vector>
using namespace splash;
using T = test::AttentionFixture::Tensor;
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    constexpr uint32_t history = 32768;
    metal::MetalBackend backend(argv[1]);
    ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off, true);
    if (!plans.m2AneProjections() || kv::kChunkedPrefillMaximumRows < ops::AnePagedPrefill::kRows) {
      std::cout << "paged ANE prefill is unavailable for this device or compiled row budget\n";
      return 0;
    }
    test::AttentionShape shape{16, 2, 256, kv::Format::BFloat16};
    auto layout = test::attentionLayout(shape);
    auto workspace = plans.sequenceAttentionWorkspace(16, layout);
    test::AttentionFixturePlan::Histories histories{};
    histories[0] = history;
    auto config = test::AttentionFixturePlan::make(shape, 1, 1024, histories, workspace, {2, 1, 306});
    test::AttentionFixture fixture(backend, config, "ANE paged test");
    if (!fixture.fill())
      return 2;
    ops::AnePagedPrefill ane(backend);
    if (ane.allocatedBytes() > ane.plannedBytes())
      throw std::runtime_error("attention surfaces exceed reservation");
    auto at = [&](T t) { return fixture.buffer(t); };
    auto full = fixture.attentionPlan(plans);
    auto sequence = fixture.sequences().front();
    ops::AttentionHistory h{fixture.pool().layer(1), at(T::Table0), {}};
    metal::CommandGraph g[2];
    fixture.addGraph(g[0], full);
    if (!ane.add(g[1], plans, full, sequence, h, fixture.rows(), {at(T::Packed), at(T::Output)}, at(T::Queries),
                 at(T::Partials), at(T::Statistics)))
      throw std::runtime_error("hybrid path was skipped");
    const auto exec = [&](unsigned i) { (void)backend.submitCommandAsync(g[i].command()).wait(); };
    auto out = (const uint16_t *)at(T::Output).contents();
    size_t n = at(T::Output).sizeBytes() / 2;
    auto snapshot = [&] { return std::vector<uint16_t>(out, out + n); };
    exec(0);
    auto reference = snapshot();
    auto check = [&](bool requireExact) {
      double nrm = 0, err = 0;
      size_t mismatches = 0;
      for (size_t i = 0; i < n; i++) {
        float a = std::bit_cast<float>(uint32_t(reference[i]) << 16), b = std::bit_cast<float>(uint32_t(out[i]) << 16);
        if (!std::isfinite(b) || !std::isfinite(a))
          throw std::runtime_error("nonfinite reference or output");
        double delta = double(b) - a;
        err += delta * delta;
        nrm += double(a) * a;
        mismatches += out[i] != reference[i];
      }
      auto rms = std::sqrt(err / nrm);
      std::cout << n << " BF16 elements, differing " << mismatches << " relRMS " << rms << " exact_required "
                << requireExact << "\n";
      if (rms > .01 || (requireExact && mismatches) || (!requireExact && !mismatches))
        throw std::runtime_error("incorrect output or unexpected GPU replay");
    };
    exec(1);
    check(false);
    // One old value exceeds FP16. The GPU replays every row, even when only
    // one head, slab and dimension caused the failure.
    *fixture.valueOf<uint16_t>(0, 0, 199, 5) = test::floatToBf16(131072.f);
    exec(0);
    reference = snapshot();
    exec(1);
    check(true);
    *fixture.valueOf<uint16_t>(0, 0, 199, 5) = 0;
    exec(0);
    reference = snapshot();
    exec(1);
    check(false);
    std::cout << "paged ANE attention and GPU overflow replay PASS\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
