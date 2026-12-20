#include "framegen/GpuScheduling.h"
#include <array>
#include <cstdint>
#include <cstdio>

int main() {
    using namespace fs::gpu;
    static_assert(DefaultMode == 2 && Compute(DefaultMode) && !Deferred(DefaultMode));
    // Exercise every possible first successful attempt and full failure.
    for (unsigned initial=0; initial<=4; ++initial) {
        const unsigned limit = (initial==2 || initial==4) ? 4u : 2u;
        for (unsigned first=0; first<=limit; ++first) {
            unsigned active=initial, calls=0;
            bool valid=true;
            const bool ok=CreateQueue(active, [&](unsigned mode, bool high) {
                if (mode!=(calls<2 ? initial : initial-1) || high!=(calls%2==0)) valid=false;
                return calls++==first;
            });
            if (!valid || ok!=(first<limit) || calls!=(ok ? first+1 : limit)) return 4;
            if (ok && active!=(first<2 ? initial : initial-1)) return 5;
        }
    }
    struct Slot { std::uint64_t fence; };
    static_assert(RingSize(0)==3 && RingSize(1)==4);
    static_assert(!Compute(1) && Compute(2) && !Compute(3) && Compute(4));
    static_assert(!Deferred(1) && !Deferred(2) && Deferred(3) && Deferred(4));
    static_assert(DirectMode(4)==3 && DirectMode(2)==1 && DirectMode(0)==0);
    std::array<Slot,4> slots{};
    if (Available(slots,4,0,2,UINT64_MAX) || Available(slots,4,0,5,0)) return 1;
    // Exhaust all free/busy combinations, including a reservation wrapping to slot zero.
    for (unsigned size : {3u,4u}) for (unsigned bits=0; bits<16; ++bits) {
        for (unsigned i=0;i<4;++i) slots[i].fence = (bits & (1u<<i)) ? 103 : 101;
        for (unsigned next=0;next<size;++next) for (unsigned count=1;count<=size;++count) {
            unsigned mask = ((1u<<count)-1u)<<next;
            mask = (mask | (mask>>size)) & ((1u<<size)-1u);
            if (Available(slots,size,next,count,101) != ((bits & mask)==0)) return 2;
        }
    }
    // A later D11 upload must never release a D12 allocator.
    slots[3].fence=15; slots[0].fence=19;
    if (Available(slots,4,3,2,15) || !Available(slots,4,3,2,19)) return 3;
    std::puts("GPU scheduling admission OK");
}
