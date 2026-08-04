// SHIM (not a dragonfly file): helio's base/pmr/memory_resource.h maps PMR_NS
// to std::pmr on platforms with a complete <memory_resource>; that is all the
// vendored sources need.
#pragma once

#include <memory_resource>

#define PMR_NS std::pmr
