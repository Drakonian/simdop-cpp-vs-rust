// SHIM (not a dragonfly file): minimal replacement for helio's base/logging.h,
// providing just the macros the vendored core sources use, without the glog
// dependency. CHECK failures abort like the original.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace shim_logging {
struct NullStream {
  template <typename T> NullStream& operator<<(const T&) {
    return *this;
  }
};
struct AbortStream {
  ~AbortStream() {
    std::cerr << std::endl;
    std::abort();
  }
  template <typename T> AbortStream& operator<<(const T& v) {
    std::cerr << v;
    return *this;
  }
};
}  // namespace shim_logging

#define LOG(severity) std::cerr << "[" #severity "] "
#define VLOG(level) shim_logging::NullStream{}
#define DVLOG(level) shim_logging::NullStream{}

#define CHECK(cond) \
  if (!(cond))      \
  shim_logging::AbortStream{} << "CHECK failed: " #cond " at " << __FILE__ << ":" << __LINE__

#define CHECK_EQ(a, b) CHECK((a) == (b))
#define CHECK_NE(a, b) CHECK((a) != (b))
#define CHECK_LT(a, b) CHECK((a) < (b))
#define CHECK_LE(a, b) CHECK((a) <= (b))
#define CHECK_GT(a, b) CHECK((a) > (b))
#define CHECK_GE(a, b) CHECK((a) >= (b))

#ifndef NDEBUG
#define DCHECK(cond) CHECK(cond)
#define DCHECK_EQ(a, b) CHECK_EQ(a, b)
#define DCHECK_NE(a, b) CHECK_NE(a, b)
#define DCHECK_LT(a, b) CHECK_LT(a, b)
#define DCHECK_LE(a, b) CHECK_LE(a, b)
#define DCHECK_GT(a, b) CHECK_GT(a, b)
#define DCHECK_GE(a, b) CHECK_GE(a, b)
#else
#define DCHECK(cond) while (false) shim_logging::NullStream{}
#define DCHECK_EQ(a, b) while (false) shim_logging::NullStream{}
#define DCHECK_NE(a, b) while (false) shim_logging::NullStream{}
#define DCHECK_LT(a, b) while (false) shim_logging::NullStream{}
#define DCHECK_LE(a, b) while (false) shim_logging::NullStream{}
#define DCHECK_GT(a, b) while (false) shim_logging::NullStream{}
#define DCHECK_GE(a, b) while (false) shim_logging::NullStream{}
#endif
