// SHIM (not a dragonfly file): stub for the legacy StringSet, which
// core/oah_set.h references only in the inline VisitSet/Key dispatch helpers.
// The OAHSet tests never instantiate those templates, so a declaration-level
// stub keeps the vendored header compiling without pulling in DenseSet + sds.
#pragma once

#include <cstddef>
#include <cstring>

using sds = char*;

inline size_t sdslen(const sds s) {
  return strlen(s);
}

namespace dfly {

class StringSet {
 public:
  class iterator {
   public:
    sds operator*() {
      return nullptr;
    }
  };
};

}  // namespace dfly
