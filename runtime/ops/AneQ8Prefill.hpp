#pragma once
#include "ane/Program.hpp"
#include "ops/CpuQ8Projection.hpp"
#include "ops/Linear.hpp"
#include <array>
#include <atomic>
#include <memory>

namespace splash::ops {
// Separate serial workspaces for GDN input and the two mixers' identically shaped outputs.
class AneQ8Prefill final : public std::enable_shared_from_this<AneQ8Prefill> {
public:
  static constexpr uint32_t rows = 2048, inputs = 2048, columns = 5120, offloaded = 7168, stride = 12544;
  enum class Kind { GdnInput, Output };
  enum class Site { Gdn, Attention };
  struct Shape { uint32_t k, n, prefix, pitch; };
  static constexpr Shape shape(Kind kind) {
    return kind == Kind::Output ? Shape{4096, 1024, 1024, 2048} : Shape{inputs, columns, offloaded, stride};
  }
  static constexpr bool fullOutput(uint32_t chunk, uint32_t written, bool decode, LinearInput layout) {
    return !decode && chunk == rows && written == rows && layout == LinearInput::Plain;
  }
  static bool eligible(const DeviceCapabilities &device, bool exact, bool target, bool enabled) noexcept {
    return enabled && exact && target && SPLASH_PREFILL_TOKEN_BUDGET == rows &&
           device.appleGpuFamily == 8 && device.gpuCoreCount == 30 && device.deviceName == "Apple M2 Max";
  }
  bool compilationHit() const noexcept { return program_->compilationHit(); }
  bool compiledOnStart() const noexcept { return program_->compiledOnStart(); }
  static bool supported(const Linear &linear, const Projection &projection, Kind kind = Kind::GdnInput);
  static uint64_t plannedBytes(Kind kind = Kind::GdnInput);
  static uint64_t serviceReserve(Kind kind = Kind::GdnInput);
  explicit AneQ8Prefill(metal::MetalBackend &backend, Kind kind = Kind::GdnInput);
  [[nodiscard]] uint64_t allocatedBytes() const;
  ~AneQ8Prefill();
  [[nodiscard]] uint64_t successes(Site site = Site::Gdn) const { return counts_[size_t(site)].success.load(); }
  [[nodiscard]] uint64_t fallbacks(Site site) const { return counts_[size_t(site)].fallback.load(); }
  [[nodiscard]] uint64_t fallbacks() const { return fallbacks(Site::Gdn) + fallbacks(Site::Attention); }
  bool addOutput(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
                 metal::MetalBuffer output, const Projection &p, const Projection *&staged, Site site,
                 metal::MetalBuffer residual);
  bool add(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
           metal::MetalBuffer output, const Projection &projection, bool reuseWeights);

private:
  bool encode(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer input,
              metal::MetalBuffer output, const Projection &p, bool reuseWeights, Site site, metal::MetalBuffer residual);
  void evaluate(uint32_t groups, Site site);
  const char *label(Site site) const {
    if (kind_ == Kind::GdnInput) return "GDN Q8";
    return site == Site::Gdn ? "GDN output Q8" : "Attention output Q8";
  }
  metal::MetalBackend &backend_;
  const Kind kind_;
  const Shape dims_;
  std::unique_ptr<CpuQ8Projection> cpu_;
  ane::Surface weights_, input_, output_;
  metal::MetalBuffer fallbackGrid_;
  metal::SharedEvent event_;
  uint64_t sequence_ = 0;
  std::unique_ptr<ane::Program> program_;
  std::unique_ptr<ane::Program::Binding> binding_;
  std::atomic<bool> retired_{false};
  struct Counts { std::atomic<uint64_t> success{0}, fallback{0}; };
  std::array<Counts, 2> counts_{};
};
} // namespace splash::ops
