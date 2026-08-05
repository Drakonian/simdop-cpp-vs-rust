// Minimal single-function probes for inspecting how each compiler lowers the
// SimdOp compare + movemask. Used only to generate the assembly listings in
// the README ("Anatomy of the GCC slowdown"):
//   g++     -O3 -march=native -std=c++20 -S -masm=intel asm_probe.cc
//   clang++ -O3 -march=native -std=c++20 -S -masm=intel asm_probe.cc

#include <cstdint>

#include "simd_op.h"

extern "C" {

// N=8: 512-bit vector, wider than AVX2's 256-bit registers.
uint32_t probe8(const uint64_t* p, uint64_t needle) {
  return (dfly::SimdOp<uint64_t, 8>::Load(p) == needle).GetMSBs();
}

// N=4: exactly native width.
uint32_t probe4(const uint64_t* p, uint64_t needle) {
  return (dfly::SimdOp<uint64_t, 4>::Load(p) == needle).GetMSBs();
}
}
