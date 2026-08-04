// SHIM (not a dragonfly file): minimal PageUsage with the exact surface the
// vendored OAH sources and tests use. The real class additionally collects
// per-page statistics via dragonfly's patched mimalloc; with plain mimalloc
// the underutilization probe always reports false, so defragmentation only
// happens with SetForceReallocate(true) — which is what the OAHSet tests
// exercise (the pure-detection test expects false, which also holds).
#pragma once

#include <cstdint>

extern "C" {
#include "redis/zmalloc.h"
}

// Real layout lives in dragonfly's patched mimalloc; the shim only needs the
// below-threshold flag position.
struct mi_page_usage_stats_s {
  int flags;
};

namespace dfly {

enum class CollectPageStats : uint8_t { YES, NO };

class PageUsage {
 public:
  PageUsage(CollectPageStats collect_stats, float threshold)
      : collect_stats_(collect_stats), threshold_(threshold) {
  }

  virtual ~PageUsage() = default;

  virtual bool IsPageForObjectUnderUtilized(void* object) {
    mi_page_usage_stats_s stat{0};
    zmalloc_page_is_underutilized(object, threshold_, collect_stats_ == CollectPageStats::YES,
                                  &stat);
    return force_reallocate_ || stat.flags != 0;
  }

  void SetForceReallocate(bool force) {
    force_reallocate_ = force;
  }

 private:
  CollectPageStats collect_stats_;
  float threshold_;
  bool force_reallocate_ = false;
};

}  // namespace dfly
