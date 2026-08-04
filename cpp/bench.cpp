// Benchmark harness. Deliberately identical — same PRNG, same table, same
// needles, same kernels, same rep structure — to rust/src/bin/bench.rs, so the
// `acc` and `checksum` values must match between the two binaries exactly, and
// the timings are apples-to-apples.

#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "simd_op.h"

#ifdef _WIN32
#include <windows.h>
// clang-format off
#include <psapi.h>
// clang-format on
#else
#include <sys/resource.h>
#endif

namespace {

constexpr std::size_t kTableLen = 1u << 20;  // 8 MiB of u64 entries
constexpr int kWarmup = 3;
constexpr int kReps = 30;
constexpr std::uint64_t kSeed = 0x123456789ABCDEF0ull;

std::uint64_t Splitmix64(std::uint64_t& state) {
  state += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// OAHSet-style probe: load a group, compare every lane to the needle, count
// the match mask's bits.
template <std::size_t N>
__attribute__((noinline)) std::uint64_t ProbeSweep(const std::vector<std::uint64_t>& table,
                                                   std::uint64_t needle) {
  using Op = dfly::SimdOp<std::uint64_t, N>;
  std::uint64_t acc = 0;
  const std::uint64_t* p = table.data();
  const std::size_t groups = table.size() / N;
  for (std::size_t g = 0; g < groups; ++g) {
    auto mask = (Op::Load(p + g * N) == needle).GetMSBs();
    acc += std::popcount(static_cast<std::uint64_t>(mask));
  }
  return acc;
}

// Exercises the remaining ops (&, |, ~, >>) plus operator==(SimdOp) in one
// chain. Each lane is transformed and compared against the same transform of a
// runtime needle, so the chain is data-dependent and cannot be folded away,
// and the == keeps every bit of `w` demanded (no pruning down to sign bits).
template <std::size_t N>
__attribute__((noinline)) std::uint64_t BitopsSweep(const std::vector<std::uint64_t>& table,
                                                    std::uint64_t needle) {
  using Op = dfly::SimdOp<std::uint64_t, N>;
  const auto a = Op::Fill(0xF0F0F0F0F0F0F0F0ull);
  const auto n = Op::Fill(needle);
  const auto wn = (n & a) | ((~n) >> 33);
  std::uint64_t acc = 0;
  const std::uint64_t* p = table.data();
  const std::size_t groups = table.size() / N;
  for (std::size_t g = 0; g < groups; ++g) {
    auto v = Op::Load(p + g * N);
    auto w = (v & a) | ((~v) >> 33);
    acc += std::popcount(static_cast<std::uint64_t>((w == wn).GetMSBs()));
  }
  return acc;
}

// Untimed, position-sensitive digest used to cross-check the two languages:
// any mask bit in the wrong lane or group changes the result.
template <std::size_t N>
__attribute__((noinline)) std::uint64_t ProbeChecksum(const std::vector<std::uint64_t>& table,
                                                      std::uint64_t needle) {
  using Op = dfly::SimdOp<std::uint64_t, N>;
  std::uint64_t h = 0;
  const std::uint64_t* p = table.data();
  const std::size_t groups = table.size() / N;
  for (std::size_t g = 0; g < groups; ++g) {
    auto mask = (Op::Load(p + g * N) == needle).GetMSBs();
    h = std::rotl(h ^ static_cast<std::uint64_t>(mask), 9) * 0x9E3779B97F4A7C15ull;
  }
  return h;
}

// Same digest over the bitops kernel's masks, covering &, |, ~ and >>.
template <std::size_t N>
__attribute__((noinline)) std::uint64_t BitopsChecksum(const std::vector<std::uint64_t>& table,
                                                       std::uint64_t needle) {
  using Op = dfly::SimdOp<std::uint64_t, N>;
  const auto a = Op::Fill(0xF0F0F0F0F0F0F0F0ull);
  const auto n = Op::Fill(needle);
  const auto wn = (n & a) | ((~n) >> 33);
  std::uint64_t h = 0;
  const std::uint64_t* p = table.data();
  const std::size_t groups = table.size() / N;
  for (std::size_t g = 0; g < groups; ++g) {
    auto v = Op::Load(p + g * N);
    auto w = (v & a) | ((~v) >> 33);
    h = std::rotl(h ^ static_cast<std::uint64_t>((w == wn).GetMSBs()), 9) * 0x9E3779B97F4A7C15ull;
  }
  return h;
}

struct RepStats {
  double best;
  double avg;
  std::uint64_t acc;
};

template <class Sweep> RepStats TimeReps(Sweep sweep) {
  std::uint64_t acc = 0;
  for (int r = 0; r < kWarmup; ++r) {
    acc ^= sweep(r);
  }
  double best = 1e300, total = 0;
  for (int r = 0; r < kReps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    std::uint64_t s = sweep(r);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    acc += s;
    if (dt < best) {
      best = dt;
    }
    total += dt;
  }
  return {best, total / kReps, acc};
}

template <std::size_t N>
void RunConfig(const std::vector<std::uint64_t>& table, const std::vector<std::uint64_t>& needles) {
  const double lanes = static_cast<double>(table.size() / N * N);

  RepStats probe = TimeReps(
      [&](int r) { return ProbeSweep<N>(table, needles[r % needles.size()]); });
  std::printf("lang=cpp  kernel=probe  N=%-2zu ns_per_lane_best=%.4f ns_per_lane_avg=%.4f acc=%llu\n",
              N, probe.best * 1e9 / lanes, probe.avg * 1e9 / lanes,
              static_cast<unsigned long long>(probe.acc));

  RepStats bit = TimeReps(
      [&](int r) { return BitopsSweep<N>(table, needles[r % needles.size()]); });
  std::printf("lang=cpp  kernel=bitops N=%-2zu ns_per_lane_best=%.4f ns_per_lane_avg=%.4f acc=%llu\n",
              N, bit.best * 1e9 / lanes, bit.avg * 1e9 / lanes,
              static_cast<unsigned long long>(bit.acc));

  std::printf("lang=cpp  kernel=probe  N=%-2zu checksum=0x%016llx\n", N,
              static_cast<unsigned long long>(ProbeChecksum<N>(table, needles[0])));
  std::printf("lang=cpp  kernel=bitops N=%-2zu checksum=0x%016llx\n", N,
              static_cast<unsigned long long>(BitopsChecksum<N>(table, needles[0])));
}

void ReportPeakMemory() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc{};
  pmc.cb = sizeof(pmc);
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    std::printf("lang=cpp  peak_working_set_bytes=%zu peak_commit_bytes=%zu\n",
                static_cast<std::size_t>(pmc.PeakWorkingSetSize),
                static_cast<std::size_t>(pmc.PeakPagefileUsage));
  }
#else
  rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    // ru_maxrss is in kilobytes on Linux.
    std::printf("lang=cpp  peak_rss_bytes=%lld\n", static_cast<long long>(ru.ru_maxrss) * 1024);
  }
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t table_len = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : kTableLen;
  std::uint64_t state = kSeed;
  std::vector<std::uint64_t> table(table_len);
  for (auto& v : table) {
    v = Splitmix64(state);
  }
  std::vector<std::uint64_t> needles(kReps);
  for (auto& n : needles) {
    n = table[Splitmix64(state) % table_len];
  }

  RunConfig<4>(table, needles);
  RunConfig<6>(table, needles);
  RunConfig<8>(table, needles);
  RunConfig<14>(table, needles);
  RunConfig<16>(table, needles);
  RunConfig<32>(table, needles);
  RunConfig<64>(table, needles);

  ReportPeakMemory();
  return 0;
}
