#include "fastmuse.h"
#ifdef _WIN32
#include <atomic>
namespace fastmuse {
// Only track the inference phase. The Linux allocation hooks require glibc.
static std::atomic<bool> active{false};
bool sealed() { return active.load(); }
void seal() { active.store(true); }
void unseal() { active.store(false); }
} // namespace fastmuse
#else
#define FLRT_GUARD_NAMESPACE fastmuse
#define FLRT_GUARD_NAME "fastmuse"
#include <fastllm_runtime/memory/linux_guard.inc>
#endif
