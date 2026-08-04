// SHIM (not a dragonfly file): helio's base/gtest.h pulls in gtest/gmock and
// google-benchmark and provides small helpers; the OAHSet test uses
// base::RandStr on top of the frameworks themselves.
#pragma once

#include <benchmark/benchmark.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <random>
#include <string>

namespace base {

inline std::string RandStr(size_t len) {
  static thread_local std::mt19937 rng{std::random_device{}()};
  static constexpr char kAlphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
  std::string res;
  res.reserve(len);
  for (size_t i = 0; i < len; ++i)
    res += kAlphabet[rng() % (sizeof(kAlphabet) - 1)];
  return res;
}

}  // namespace base
