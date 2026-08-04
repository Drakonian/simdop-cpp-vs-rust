// Twin benchmark over the vendored dragonfly OAHSet. Deliberately identical —
// same splitmix64 key generation, same phase structure, same digests — to
// rust/src/bin/oah_bench.rs, so `acc`/`checksum` lines must match between the
// two binaries exactly (the scan digest also proves bucket layout and scan
// order are identical). Phases mirror the upstream BM_* benchmarks: Add,
// Get(hit), Get(miss), Scan, Erase at key lengths 10/100/1000.

#include <mimalloc.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory_resource>
#include <string>
#include <vector>

#include "common/rapidhash.h"
#include "core/detail/stateless_allocator.h"
#include "core/oah_set.h"

#ifndef _WIN32
#include <sys/resource.h>
#endif

extern "C" {
#include "redis/zmalloc.h"
}

namespace {

constexpr uint64_t kSeed = 0x123456789ABCDEF0ull;
constexpr size_t kElements = 32000;
constexpr int kReps = 7;

uint64_t Splitmix64(uint64_t& state) {
  state += 0x9E3779B97F4A7C15ull;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

std::vector<std::string> MakeKeys(uint64_t& state, size_t count, size_t len) {
  std::vector<std::string> keys(count);
  for (auto& k : keys) {
    k.resize(len);
    for (size_t j = 0; j < len; ++j)
      k[j] = static_cast<char>('a' + Splitmix64(state) % 26);
  }
  return keys;
}

uint64_t Rotl(uint64_t v, int s) {
  return (v << s) | (v >> (64 - s));
}

double Secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

uint64_t ScanDigest(dfly::OAHSet& set) {
  uint64_t h = 0;
  uint32_t cursor = 0;
  do {
    cursor = set.Scan(cursor, [&](std::string_view key) {
      const uint64_t kh = rapidhashMicro_withSeed(key.data(), key.size(), 999);
      h = Rotl(h ^ kh, 9) * 0x9E3779B97F4A7C15ull;
    });
  } while (cursor != 0);
  return h;
}

struct PhaseTimes {
  double add = 1e300, get_hit = 1e300, get_miss = 1e300, scan = 1e300, erase = 1e300;
};

void RunConfig(size_t klen) {
  uint64_t state = kSeed ^ klen;
  const std::vector<std::string> keys = MakeKeys(state, kElements, klen);
  const std::vector<std::string> miss = MakeKeys(state, kElements, klen);

  PhaseTimes best;
  uint64_t add_count = 0, hit_count = 0, miss_count = 0, erase_count = 0;
  uint64_t digest_full = 0, digest_half = 0;
  size_t obj_used = 0, set_used = 0;

  for (int rep = 0; rep < kReps; ++rep) {
    dfly::OAHSet set;

    auto t0 = std::chrono::steady_clock::now();
    uint64_t added = 0;
    for (const auto& k : keys)
      added += set.Add(k);
    auto t1 = std::chrono::steady_clock::now();
    best.add = std::min(best.add, Secs(t0, t1));

    t0 = std::chrono::steady_clock::now();
    uint64_t hits = 0;
    for (const auto& k : keys)
      hits += set.Contains(k);
    t1 = std::chrono::steady_clock::now();
    best.get_hit = std::min(best.get_hit, Secs(t0, t1));

    t0 = std::chrono::steady_clock::now();
    uint64_t misses_found = 0;
    for (const auto& k : miss)
      misses_found += set.Contains(k);
    t1 = std::chrono::steady_clock::now();
    best.get_miss = std::min(best.get_miss, Secs(t0, t1));

    t0 = std::chrono::steady_clock::now();
    uint64_t folded = 0;
    uint32_t cursor = 0;
    do {
      cursor = set.Scan(cursor, [&](std::string_view key) { folded += key.size(); });
    } while (cursor != 0);
    t1 = std::chrono::steady_clock::now();
    best.scan = std::min(best.scan, Secs(t0, t1));

    if (rep == 0) {
      add_count = added;
      hit_count = hits;
      miss_count = misses_found;
      obj_used = set.ObjMallocUsed();
      set_used = set.SetMallocUsed();
      digest_full = ScanDigest(set);
      if (folded == 0)
        std::printf("impossible\n");  // keep `folded` observable
    }

    t0 = std::chrono::steady_clock::now();
    uint64_t erased = 0;
    for (size_t i = 0; i < keys.size() / 2; ++i)
      erased += set.Erase(keys[i]);
    t1 = std::chrono::steady_clock::now();
    best.erase = std::min(best.erase, Secs(t0, t1));

    if (rep == 0) {
      erase_count = erased;
      digest_half = ScanDigest(set);
    }
  }

  const double n = static_cast<double>(kElements);
  std::printf("lang=cpp  phase=add      klen=%-4zu ns_per_op_best=%.1f acc=%llu\n", klen,
              best.add * 1e9 / n, (unsigned long long)add_count);
  std::printf("lang=cpp  phase=get_hit  klen=%-4zu ns_per_op_best=%.1f acc=%llu\n", klen,
              best.get_hit * 1e9 / n, (unsigned long long)hit_count);
  std::printf("lang=cpp  phase=get_miss klen=%-4zu ns_per_op_best=%.1f acc=%llu\n", klen,
              best.get_miss * 1e9 / n, (unsigned long long)miss_count);
  std::printf("lang=cpp  phase=scan     klen=%-4zu ns_per_op_best=%.1f checksum=0x%016llx\n", klen,
              best.scan * 1e9 / n, (unsigned long long)digest_full);
  std::printf("lang=cpp  phase=erase    klen=%-4zu ns_per_op_best=%.1f acc=%llu checksum=0x%016llx\n",
              klen, best.erase * 1e9 / (n / 2), (unsigned long long)erase_count,
              (unsigned long long)digest_half);
  std::printf("lang=cpp  mem       klen=%-4zu obj_used=%zu set_used=%zu\n", klen, obj_used,
              set_used);
}

}  // namespace

int main() {
  init_zmalloc_threadlocal(mi_heap_get_backing());
  dfly::InitTLStatelessAllocMR(std::pmr::get_default_resource());

  RunConfig(10);
  RunConfig(100);
  RunConfig(1000);

#ifndef _WIN32
  rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) == 0)
    std::printf("lang=cpp  peak_rss_bytes=%lld\n", static_cast<long long>(ru.ru_maxrss) * 1024);
#endif
  return 0;
}
