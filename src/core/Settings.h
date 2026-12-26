// FlowScale — user settings model + JSON persistence.
#pragma once
#include <string>
#include "util/Common.h"

namespace fs {

enum class FgMode    { Off, X2, X3, X4, Adaptive };
enum class FgQuality { Performance, Balanced, Quality };
enum class PresentMode { VSync, ImmediateTearing, Default };
enum class PacingPreset { Responsive, Balanced, Smooth };
enum class OverlayMode { Basic, Extended };

struct Settings {
    FgMode     fgMode     = FgMode::X2;   // FG is the primary feature; x2 is the default
    FgQuality  fgQuality  = FgQuality::Balanced;
    // Pace the default output at vertical refresh. ImmediateTearing remains
    // available for VRR displays; unsynchronized Default is an explicit opt-in.
    PresentMode presentMode = PresentMode::VSync;
    PacingPreset pacingPreset = PacingPreset::Balanced;
    OverlayMode overlayMode = OverlayMode::Basic;
    bool       predictive = false;        // adds one evenly spaced generated frame per source interval
    bool       generatedOnlyOutput = false; // diagnostic: submit only FrameGen-rendered textures
    bool       captureDiagnostics = false;  // dump one source pair, generated samples and flow maps
    bool       neuralHlsl = true;           // use native HLSL neural interpolation (FlowMaskLite)
    float      flowScale = 0.75f;           // 0.25..1.00: neural flow grid scale (like lsfg-vk)
    bool       neuralPerformance = false;   // skip heaviest 1/2-res block for higher FPS
    int        gpuSchedulingMode = 4;       // 4=Compute+Deferred, 3=Direct+Deferred, 2=Compute+Sync, 1=Direct+Sync
#if defined(FS_SURFACE_LIVE_AB)
    bool       surfaceLiveAb = false;  // session-only UI choice; never saved in a preset
#endif
    int        gridDensity = 0; // 0 auto, 1 half, 2 three quarters, 3 full
    float      artifactSuppression = 0.50f; // 0..1: clamps flow + occlusion strength
    bool       showHud    = true;
    int        fpsCap     = 0;            // 0 = display refresh; else hard present cap
    uint64_t   gpuAdapterLuid = 0;        // 0 = automatic (prefer discrete NVIDIA)
    
    // Mobile GPU optimization (auto-detected for RTX 3070 Laptop, can be forced)
    bool       mobileOptimization = false;  // Aggressive grid/search reduction for laptops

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
    static const wchar_t* PacingPresetName(PacingPreset p);
    static const wchar_t* OverlayModeName(OverlayMode m);
    static const wchar_t* GpuSchedName(int mode);
};

} // namespace fs
