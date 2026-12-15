#pragma once

#include <cstddef>
#include <cstdint>

namespace fs::surface_probe {

// Keep in sync with mainLocalSurfaceAB's diagnostics alpha in warp_fast.hlsl.
// Only the accepted candidate is reported, not other Balanced reasons.
inline constexpr uint8_t kAccepted = 26;

template<class Emit>
uint64_t ForEachSpan(const uint8_t* row, uint32_t width, Emit emit) {
    uint64_t count = 0;
    uint32_t x = 0;
    while (x < width) {
        if (row[std::size_t(x)*4u+3u] != kAccepted) { ++x; continue; }
        uint32_t begin = x++;
        while (x < width && row[std::size_t(x)*4u+3u] == kAccepted) ++x;
        emit(begin,x);
        count += x-begin;
    }
    return count;
}

} // namespace fs::surface_probe
