// winrt/Windows.Foundation.h stub
#pragma once
#include "base.h"

#include <cstdint>

namespace winrt { namespace Windows { namespace Foundation {

struct TimeSpan {
    int64_t ticks = 0;
    int64_t count() const noexcept { return ticks; }
};

struct IInspectable {
    IInspectable() noexcept = default;
    IInspectable(std::nullptr_t) noexcept {}
    IInspectable(void*, winrt::take_ownership_from_abi_t) noexcept {}
    IInspectable& operator=(std::nullptr_t) noexcept { return *this; }
    explicit operator bool() const noexcept { return false; }
    template <typename To> To as() const { return To{}; }
};

}}}
