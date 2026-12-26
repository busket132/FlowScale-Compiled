#include "core/Settings.h"
#include <nlohmann/json.hpp>
#include <algorithm>

namespace fs {

using json = nlohmann::json;

static const wchar_t* kFgNames[]    = { L"Off", L"x2", L"x3", L"x4", L"Adaptive" };
static const wchar_t* kQualNames[]  = { L"Performance", L"Balanced", L"Quality" };
static const wchar_t* kPacingNames[] = { L"Low latency", L"Balanced", L"Smooth" };
static const wchar_t* kOverlayNames[] = { L"Basic", L"Extended" };

std::string Settings::ToJson() const {
    json j;
    j["settingsVersion"] = 14;
    j["fgMode"]       = static_cast<int>(fgMode);
    j["fgQuality"]    = static_cast<int>(fgQuality);
    j["presentMode"]  = static_cast<int>(presentMode);
    j["pacingPreset"] = static_cast<int>(pacingPreset);
    j["overlayMode"] = static_cast<int>(overlayMode);
    j["predictive"]   = predictive;
    j["generatedOnlyOutput"] = generatedOnlyOutput;
    j["captureDiagnostics"] = captureDiagnostics;
    j["gpuSchedulingMode"] = gpuSchedulingMode;
    j["neuralHlsl"] = neuralHlsl;
    j["flowScale"] = flowScale;
    j["neuralPerformance"] = neuralPerformance;
    j["gridDensity"] = gridDensity;
    j["artifactSup"]  = artifactSuppression;
    j["hud"]          = showHud;
    j["fpsCap"]       = fpsCap;
    j["gpuAdapterLuid"] = gpuAdapterLuid;
    j["title"]        = WideToUtf8(targetTitle);
    j["exe"]          = WideToUtf8(targetExe);
    return j.dump(2);
}

void Settings::FromJson(const std::string& text) {
    json j = json::parse(text, /*cb*/ nullptr, /*allow_exceptions*/ false);
    if (j.is_discarded() || !j.is_object()) return;
    auto get = [&](const char* k) { return j.contains(k) ? j.at(k) : json(); };

    const int settingsVersion = get("settingsVersion").is_number_integer()
        ? get("settingsVersion").get<int>() : 1;
    if (auto v = get("fgMode"); v.is_number_integer())
        fgMode = static_cast<FgMode>(std::clamp(v.get<int>(), 0, 4));
    // Before the FG-first UI, new profiles defaulted to Off. Migrate those
    // legacy profiles to x2 once; version-2 profiles can still explicitly use Off.
    if (settingsVersion < 2 && fgMode == FgMode::Off)
        fgMode = FgMode::X2;
    if (auto v = get("fgQuality"); v.is_number_integer()) fgQuality = static_cast<FgQuality>(std::clamp(v.get<int>(), 0, 2));
    if (auto v = get("presentMode"); v.is_number_integer())
        presentMode = static_cast<PresentMode>(std::clamp(v.get<int>(), 0, 2));
    // Older profiles defaulted to unsynchronized composition. Prefer a
    // vblank-paced output now that PresentMon showed those presents were not
    // arriving at the display at a stable cadence. Preserve explicit VSync or
    // ImmediateTearing choices.
    if (settingsVersion < 8)
        presentMode = PresentMode::Default;
    if (settingsVersion < 11 && presentMode == PresentMode::Default)
        presentMode = PresentMode::VSync;
    if (auto v = get("pacingPreset"); v.is_number_integer())
        pacingPreset = static_cast<PacingPreset>(std::clamp(v.get<int>(), 0, 2));
    if (auto v = get("overlayMode"); v.is_number_integer())
        overlayMode = static_cast<OverlayMode>(std::clamp(v.get<int>(), 0, 1));
    if (auto v = get("predictive"); v.is_boolean())     predictive = v.get<bool>();
    if (auto v = get("generatedOnlyOutput"); v.is_boolean())
        generatedOnlyOutput = v.get<bool>();
    if (auto v = get("captureDiagnostics"); v.is_boolean())
        captureDiagnostics = v.get<bool>();
    if (auto v = get("gpuSchedulingMode"); v.is_number_integer())
        gpuSchedulingMode = std::clamp(v.get<int>(), 1, 4);
    if (auto v = get("neuralHlsl"); v.is_boolean())
        neuralHlsl = v.get<bool>();
    if (auto v = get("flowScale"); v.is_number())
        flowScale = std::clamp(v.get<float>(), 0.25f, 1.0f);
    if (auto v = get("neuralPerformance"); v.is_boolean())
        neuralPerformance = v.get<bool>();
    if (auto v = get("gridDensity"); v.is_number_integer()) gridDensity = std::clamp(v.get<int>(),0,3);
    if (auto v = get("artifactSup"); v.is_number())     artifactSuppression = std::clamp(v.get<float>(), 0.0f, 1.0f);
    if (auto v = get("hud");     v.is_boolean())        showHud    = v.get<bool>();
    if (auto v = get("fpsCap");  v.is_number_integer()) fpsCap     = std::clamp(v.get<int>(), 0, 1000);
    if (auto v = get("gpuAdapterLuid"); v.is_number_unsigned()) gpuAdapterLuid = v.get<uint64_t>();
    else if (auto v = get("gpuAdapterLuid"); v.is_number_integer() && v.get<int64_t>() >= 0)
        gpuAdapterLuid = static_cast<uint64_t>(v.get<int64_t>());
    if (auto v = get("title");   v.is_string())         targetTitle = Utf8ToWide(v.get<std::string>());
    if (auto v = get("exe");     v.is_string())         targetExe   = Utf8ToWide(v.get<std::string>());
}

const wchar_t* Settings::FgModeName(FgMode m)       { return kFgNames[static_cast<int>(m)]; }
const wchar_t* Settings::FgQualityName(FgQuality q) { return kQualNames[static_cast<int>(q)]; }
const wchar_t* Settings::PacingPresetName(PacingPreset p) { return kPacingNames[static_cast<int>(p)]; }
const wchar_t* Settings::OverlayModeName(OverlayMode m) { return kOverlayNames[static_cast<int>(m)]; }
const wchar_t* Settings::GpuSchedName(int mode) {
    switch (mode) {
        case 1:  return L"Direct + Sync (v1)";
        case 2:  return L"Compute + Sync (v2)";
        case 3:  return L"Direct + Deferred (v3, single-GPU alt)";
        default: return L"Compute + Deferred (v4, recommended)";
    }
}

} // namespace fs
