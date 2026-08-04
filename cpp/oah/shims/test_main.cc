// SHIM (not a dragonfly file): standalone entry point replacing dragonfly's
// base test harness. Default run executes the gtest suite; passing any
// --benchmark_* flag switches to google-benchmark mode instead (e.g.
// --benchmark_filter=BM_Add), mirroring how dragonfly separates the two.
// The thread-local allocator plumbing the fixture would set up is initialized
// here so benchmarks (which run outside the fixture) get it too.

#include <benchmark/benchmark.h>
#include <gtest/gtest.h>
#include <mimalloc.h>

#include <cstring>
#include <memory_resource>

#include "core/detail/stateless_allocator.h"

extern "C" {
#include "redis/zmalloc.h"
}

int main(int argc, char** argv) {
  init_zmalloc_threadlocal(mi_heap_get_backing());
  dfly::InitTLStatelessAllocMR(std::pmr::get_default_resource());

  bool bench_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--benchmark", 11) == 0)
      bench_mode = true;
  }

  if (bench_mode) {
    ::benchmark::Initialize(&argc, argv);
    ::benchmark::RunSpecifiedBenchmarks();
    return 0;
  }

  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
