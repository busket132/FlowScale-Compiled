#pragma once
#include <cstdint>

namespace fs::gpu {
// 0 legacy admission, 1/2 bounded, 3/4 bounded with deferred x2 copy.
// Even nonzero modes use the compute queue if the driver supports it.
constexpr bool Compute(unsigned mode) { return mode == 2 || mode == 4; }
constexpr bool Deferred(unsigned mode) { return mode == 3 || mode == 4; }
constexpr unsigned DirectMode(unsigned mode) { return Compute(mode) ? mode - 1 : mode; }
constexpr unsigned RingSize(unsigned mode) { return mode ? 4u : 3u; }
template<class Slots>
constexpr bool Available(const Slots& slots, unsigned size, unsigned next,
                         unsigned count, std::uint64_t completed) {
    if (completed == UINT64_MAX || !size || count > size || size > slots.size()) return false;
    for (unsigned i = 0; i < count; ++i)
        if (slots[(next + i) % size].fence > completed) return false;
    return true;
}
}
