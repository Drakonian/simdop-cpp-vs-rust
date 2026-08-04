// SHIM (not a dragonfly file): implements the redis/zmalloc.h surface the
// vendored OAH sources use, over mimalloc's PUBLIC API. Dragonfly's real
// zmalloc_mi.c needs a patched mimalloc (internal headers) for page-usage
// introspection; everything the hash table itself relies on — allocation,
// usable-size accounting, the used-memory thread-local — behaves identically
// here. zmalloc_page_is_underutilized is the one degraded piece: without
// patched-mimalloc page internals it always reports "not underutilized"
// (see the PageUsage shim header for what that affects).

#include <mimalloc.h>

#include <cstring>

#include "core/page_usage/page_usage_stats.h"  // defines the shim mi_page_usage_stats_s

extern "C" {
#include "redis/zmalloc.h"

__thread ssize_t zmalloc_used_memory_tl = 0;

void* zmalloc(size_t size) {
  void* p = mi_malloc(size);
  zmalloc_used_memory_tl += mi_usable_size(p);
  return p;
}

void* zcalloc(size_t size) {
  void* p = mi_zalloc(size);
  zmalloc_used_memory_tl += mi_usable_size(p);
  return p;
}

void* zrealloc(void* ptr, size_t size) {
  if (ptr)
    zmalloc_used_memory_tl -= mi_usable_size(ptr);
  void* p = mi_realloc(ptr, size);
  zmalloc_used_memory_tl += mi_usable_size(p);
  return p;
}

void zfree(void* ptr) {
  if (!ptr)
    return;
  zmalloc_used_memory_tl -= mi_usable_size(ptr);
  mi_free(ptr);
}

void zfree_size(void* ptr, size_t size) {
  (void)size;
  zfree(ptr);
}

size_t zmalloc_usable_size(const void* p) {
  return mi_usable_size(p);
}

void* ztrymalloc(size_t size) {
  return zmalloc(size);
}

char* zstrdup(const char* s) {
  size_t n = strlen(s) + 1;
  char* p = (char*)zmalloc(n);
  memcpy(p, s, n);
  return p;
}

void init_zmalloc_threadlocal(void* heap) {
  (void)heap;  // plain mimalloc: allocations already go to the backing heap
}

void zmalloc_page_is_underutilized(void* ptr, float ratio, int collect_stats,
                                   struct mi_page_usage_stats_s* result) {
  (void)ptr;
  (void)ratio;
  (void)collect_stats;
  // Without dragonfly's patched mimalloc there is no page introspection;
  // report "not underutilized" (flags stay zeroed) so defrag never triggers
  // unless forced.
  if (result)
    result->flags = 0;
}
}
