// FlowScale — user settings model + JSON persistence.
#pragma once
#include <string>
#include "util/Common.h"

namespace fs {

enum class FgMode    { Off, X2, X3, X4 };
enum class FgQuality { Performance, Balanced, Quality };
enum class PresentMode { VSync, ImmediateTearing };

struct Settings {
    FgMode     fgMode     = FgMode::X2;   // FG is the primary feature; x2 is the default
    FgQuality  fgQuality  = FgQuality::Balanced;
    // ImmediateTearing presents without waiting for VBlank. On a VRR display
    // this enables variable-refresh presentation; on fixed-refresh displays
    // visible tearing is possible. DXGI capability is checked at runtime.
    PresentMode presentMode = PresentMode::ImmediateTearing;
    bool       predictive = false;        // extrapolate motion for a short interval beyond the newest source frame (lower latency)
    float      artifactSuppression = 0.50f; // 0..1: clamps flow + occlusion strength
    bool       showHud    = true;
    int        fpsCap     = 0;            // 0 = display refresh; else hard present cap
    uint64_t   gpuAdapterLuid = 0;        // 0 = automatic (prefer discrete NVIDIA)

    // Target descriptor (what we capture).
    HWND       targetHwnd = nullptr;
    std::wstring targetTitle;
    std::wstring targetExe;

    // ---- serialization (nlohmann-based, implemented in Settings.cpp) ----
    std::string ToJson() const;
    void        FromJson(const std::string& text);

    // ---- conversions for the UI layer ----
    static const wchar_t* FgModeName(FgMode m);
    static const wchar_t* FgQualityName(FgQuality q);
};

} // namespace fs
