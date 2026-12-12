#include "core/Engine.h"
#include "capture/DDACapture.h"
#include "capture/WGCCapture.h"
#include "util/Common.h"
#include "util/Log.h"
#include "util/Timer.h"
#include "core/PacerMath.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <dwmapi.h>
#include <mmsystem.h>
#include <psapi.h>

#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "dwmapi.lib")
#pragma comment(lib, "winmm.lib")

namespace fs {

Engine& Engine::I() {
    static Engine e;
    return e;
}

static int FrameFactor(FgMode mode) {
    switch (mode) {
    case FgMode::X2: return 2;
    case FgMode::X3: return 3;
    case FgMode::Adaptive:
    case FgMode::X4: return 4;
    case FgMode::Off: default: return 1;
    }
}

// ---------------------------------------------------------------- targets ----
static std::wstring ExeOfWindow(HWND hwnd) {
    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (!pid) return {};
    HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!proc) return {};
    wchar_t path[MAX_PATH]{};
    DWORD len = MAX_PATH;
    std::wstring full;
    if (QueryFullProcessImageNameW(proc, 0, path, &len)) full = path;
    CloseHandle(proc);
    const size_t slash = full.find_last_of(L"\\/");
    return slash == std::wstring::npos ? full : full.substr(slash + 1);
}

static std::optional<TargetWindow> DescribeCaptureTarget(HWND hwnd) {
    if (!hwnd || !IsWindow(hwnd) || !IsWindowVisible(hwnd)) return std::nullopt;
    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (!pid || pid == GetCurrentProcessId()) return std::nullopt;
    if (GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW) return std::nullopt;
    BOOL cloaked = FALSE;
    if (SUCCEEDED(DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &cloaked, sizeof(cloaked))) && cloaked)
        return std::nullopt;
    wchar_t title[256]{};
    if (!GetWindowTextW(hwnd, title, 256) || wcslen(title) < 2) return std::nullopt;
    return TargetWindow{ hwnd, title, ExeOfWindow(hwnd) };
}

std::optional<TargetWindow> Engine::DescribeTarget(HWND hwnd) {
    return DescribeCaptureTarget(hwnd);
}

// --------------------------------------------------------------- lifecycle ----
bool Engine::Start(HWND target, const Settings& s) {
    if (running_) return true;
    // Recover cleanly if a previous present thread exited after a runtime error.
    if (presentThread_.joinable() || capture_ || presenter_.Hwnd()) Stop();
    try {
    // Recreate the D3D device per session so a changed GPU selection is honoured.
    // This also guarantees WGC, FrameGen and Presenter all share the same adapter.
    dev_.Shutdown();
    if (!dev_.Init(false, s.gpuAdapterLuid)) return false;
    settings_ = s;
    settings_.targetHwnd = target;
    const auto targetInfo = DescribeTarget(target);
    if (targetInfo) {
        settings_.targetTitle = targetInfo->title;
        settings_.targetExe = targetInfo->exe;
    }
    frameGen_.Shutdown();
    frameGenInitFailed_ = false;

    // 1) Capture backend.
    capture_ = CreateCapture(dev_, target);
    if (!capture_) {
        // Desktop/monitor target or WGC unavailable -> Desktop Duplication.
        capture_ = std::make_unique<DDACapture>();
    }
    if (!capture_->Start(dev_, target)) { LOGE("capture start failed"); capture_.reset(); return false; }
    capture_->onFrame = [this](ID3D11Texture2D* surf, double t) {
        // Threadpool thread: record arrival only; the present thread pulls the surface.
        UNREFERENCED_PARAMETER(surf); UNREFERENCED_PARAMETER(t);
    };
    capW_ = capture_->Width(); capH_ = capture_->Height();
    if (!capW_ || !capH_) { LOGE("capture reported empty size"); Stop(); return false; }

    // 2) Presenter on the target's monitor.
    HMONITOR mon = MonitorFromWindow(target, MONITOR_DEFAULTTONEAREST);
    if (!presenter_.Init(dev_, mon, /*tryHdr*/ false)) { Stop(); return false; }
    if (settings_.presentMode == PresentMode::ImmediateTearing) {
        if (presenter_.TearingSupported())
            LOGI("Presentation mode: immediate (DXGI tearing enabled; VRR is driver/display dependent)");
        else
            LOGW("Presentation mode requested immediate/tearing, but DXGI does not support it; using VSync");
    } else if (settings_.presentMode == PresentMode::Default) {
        LOGI("Presentation mode: Default (Present(0, 0), no VSync or tearing flag)");
    } else {
        LOGI("Presentation mode: VSync");
    }
    presenter_.SetHud(&hud_);
    if (!hud_.Init(dev_, presenter_.Width(), presenter_.Height(), DXGI_FORMAT_R8G8B8A8_UNORM))
        LOGW("HUD init failed; continuing without overlay");

    // 3) Source texture. Spatial fitting is done by the presenter's simple
    // bilinear blit, so no CAS/RCAS/Lanczos scaler is part of the FG path.
    realTex_ = dev_.CreateTexture(capW_, capH_, DXGI_FORMAT_B8G8R8A8_UNORM,
                                  D3D11_BIND_SHADER_RESOURCE);

    ThrowIfFailed(dev_.Dev()->CreateShaderResourceView(realTex_.Get(), nullptr,
        realView_.ReleaseAndGetAddressOf()), "capture SRV");
    // 4) Optional flow-based frame generation.
    if (settings_.fgMode != FgMode::Off && !EnsureFrameGen(settings_)) {
        LOGE("Frame Generation is enabled but could not initialize; aborting start");
        Stop();
        return false;
    }

    // 5) Timestamp-driven bounded playout queue + present thread.
    stats.Reset();
    currentActivationId_ = ++activationCount_;
    const std::string targetTitle = targetInfo ? WideToUtf8(targetInfo->title) : "unknown";
    const std::string targetExe = targetInfo ? WideToUtf8(targetInfo->exe) : "unknown";
    LOGI("Activation #%llu started: target=\"%s\" exe=%s size=%ux%u FG=%ls quality=%ls pacing=%ls overlay=%ls",
         static_cast<unsigned long long>(currentActivationId_), targetTitle.c_str(), targetExe.c_str(),
         capW_, capH_, Settings::FgModeName(settings_.fgMode),
         Settings::FgQualityName(settings_.fgQuality),
         Settings::PacingPresetName(settings_.pacingPreset),
         Settings::OverlayModeName(settings_.overlayMode));
    if (settings_.generatedOnlyOutput && settings_.fgMode != FgMode::Off)
        LOGI("Output policy: generated-only (captured source textures are never submitted directly)");

    running_ = true;
    presentThread_ = std::jthread([this](std::stop_token st) { PresentLoop(st); });
    LOGI("Engine started: %ux%u -> %ux%u, FG=%d", capW_, capH_,
         presenter_.Width(), presenter_.Height(), int(settings_.fgMode != FgMode::Off));
    return true;
    } catch (const std::exception& e) {
        LOGE("Engine startup failed: %s", e.what());
        Stop();
        return false;
    } catch (...) {
        LOGE("Engine startup failed: unknown exception");
        Stop();
        return false;
    }
}

void Engine::Stop() {
    if (presentThread_.joinable()) {
        presentThread_.request_stop();
        presentThread_.join();
    }
    running_ = false;
    frameGen_.Shutdown();
    hud_.Shutdown();
    presenter_.Shutdown();
    if (capture_) { capture_->Stop(); capture_.reset(); }
    realView_.Reset();
    realTex_.Reset();
    dev_.Shutdown();
    LOGI("Engine stopped");
}

bool Engine::TargetClosed() const {
    if (auto* wgc = dynamic_cast<WGCCapture*>(capture_.get())) return wgc->TargetClosed();
    return false;
}

void Engine::ApplySettings(const Settings& s) {
    std::lock_guard<std::mutex> g(settingsMtx_);
    settings_ = s;
}

Settings Engine::CurrentSettings() const {
    std::lock_guard<std::mutex> g(settingsMtx_);
    return settings_;
}

// ------------------------------------------------------------ framegen mgmt ----
bool Engine::EnsureFrameGen(const Settings& s) {
    if (s.fgMode == FgMode::Off || frameGenInitFailed_) return false;
    try {
        if (frameGen_.Width() != 0 && (frameGen_.Width() != capW_ || frameGen_.Height() != capH_))
            frameGen_.Shutdown();
        if (frameGen_.Width() == 0) {
            if (!frameGen_.Init(dev_, capW_, capH_, s.fgQuality, s.artifactSuppression, s.gridDensity)) {
                LOGE("FrameGen initialization failed at %ux%u", capW_, capH_);
                frameGen_.Shutdown();
                frameGenInitFailed_ = true;
                return false;
            }
        }
        frameGen_.ApplySettings(s.fgQuality, s.artifactSuppression, s.gridDensity);
        return true;
    } catch (const std::exception& e) {
        LOGE("FrameGen initialization exception: %s", e.what());
        frameGen_.Shutdown();
        frameGenInitFailed_ = true;
        return false;
    }
}

// ------------------------------------------------------------- present loop ----
void Engine::PresentLoop(std::stop_token st) {
    const uint64_t activationId = currentActivationId_;
    const double activationStarted = Timer::Now();
    struct OutputSlot {
        CPtr<ID3D11Texture2D> texture;
        CPtr<ID3D11UnorderedAccessView> uav;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        bool busy = false;
    };
    struct QueuedOutput {
        size_t slot = 0;
        double pts = 0.0;
        double sourceTime = 0.0;
        bool generated = false;
        bool renderedEndpoint = false;
    };

    // Total memory bound, including temporary burst reserve.
    constexpr size_t kMaxOutputQueue = 10;
    constexpr size_t kMaxOutputSlots = 10;
    constexpr double kMinPlayoutDelay = 0.008;
    constexpr double kMaxPlayoutDelay = 0.120;

    std::vector<OutputSlot> slots;
    std::deque<QueuedOutput> output;
    std::deque<double> sourceIntervalSamples;
    MetricRing sourceJitter{ 60 };
    MetricRing presentLateness{ 60 };
    double lastSourceTime = 0.0;
    double sourceIntervalEma = 1.0 / 60.0;
    bool haveSourceIntervalEstimate = false;
    double playoutDelay = kMinPlayoutDelay;
    bool havePlayoutDelayEstimate = false;
    double lastOutputEndpointPts = 0.0;
    double lastPresentTime = 0.0;
    double nextAdaptive = 0.0;
    ResponsiveClock responsiveClock;
    uint64_t responsivePairs = 0;
    uint64_t slotMisses = 0, twoSlotPresents = 0;
    double firstSlotMiss = 0.0;
    int previousCap = -1;
    unsigned long long skippedBeforeDispatch = 0;
    bool adaptiveGenerating = false;
    struct PresentSample {
        double capture, pts, accepted;
        float flowMs, blendMs;
        bool intermediate;
        size_t depth;
        uint64_t dropped;
        double submit, slotWait;
        UINT latencyLimit;
    };
    std::deque<PresentSample> trace;
    double lastStatUpdate = Timer::Now();

    uint32_t sourceFrames = 0;
    uint32_t presents = 0;
    uint32_t generatedPresented = 0;
    uint32_t outputDropped = 0;
    uint32_t generationFailures = 0;
    uint64_t totalSourceFrames = 0;
    uint64_t totalPresents = 0;
    uint64_t totalGeneratedPresented = 0;
    uint64_t totalOutputDropped = 0;
    uint64_t totalGenerationFailures = 0;
    std::deque<double> presentTimes;  // Track actual Present() timings
    constexpr size_t kPresentTimeWindow = 300;
    auto* wgcStats = dynamic_cast<WGCCapture*>(capture_.get());
    uint64_t lastCaptureCount = wgcStats ? wgcStats->FramesArrived() : 0;
    uint64_t lastCaptureDropCount = wgcStats ? wgcStats->FramesDropped() : 0;
    const uint64_t activationCaptureStart = lastCaptureCount;
    const uint64_t activationCaptureDropStart = lastCaptureDropCount;
    const Settings initialSettings = CurrentSettings();
    FgMode activeFgMode = initialSettings.fgMode;
    bool activeGeneratedOnlyOutput =
        initialSettings.generatedOnlyOutput && initialSettings.fgMode != FgMode::Off;
    bool activeCaptureDiagnostics = initialSettings.captureDiagnostics;
    // Only metadata is retained. The final A/B textures remain owned by
    // FrameGen until Stop joins this thread. Never read back during playout.
    struct PendingDump {
        double captureA, captureB, ptsA, ptsB;
        int factor;
        bool includeEndpoint;
        bool adaptive;
        FrameSchedule schedule;
    } pendingDump{};
    unsigned long long plannedIntermediates = 0, queuedIntermediates = 0;
    unsigned long long acceptedRenderedEndpoints = 0;
    bool fgReadyLogged = false;
    bool firstGeneratedLogged = false;
    bool startupQueued = false;
    bool frameGenActive = false;
    size_t outputQueueTarget = 2;
    size_t outputQueueLimit = 2;
    size_t peakDepth = 0;
    uint64_t capacityDrops = 0, capacityIntermediate = 0;
    uint64_t lateDrops = 0, lateIntermediate = 0, recoveries = 0;
    struct PairTrace {
        double capture, ready, originalStart, start, end;
        size_t depth, target, capacity;
        int factor;
        bool adaptive;
    };
    std::deque<PairTrace> pairs;

    auto countOutputDrop = [&]() {
        ++outputDropped;
        ++totalOutputDropped;
    };

    auto releaseOutput = [&](const QueuedOutput& item) {
        if (item.slot < slots.size()) slots[item.slot].busy = false;
    };

    auto dropOldestOutput = [&](bool late = false) {
        if (output.empty()) return;
        if (late) {
            ++lateDrops;
            if (output.front().generated) ++lateIntermediate;
        } else {
            ++capacityDrops;
            if (output.front().generated) ++capacityIntermediate;
        }
        releaseOutput(output.front());
        output.pop_front();
        countOutputDrop();
    };

    auto flushOutput = [&]() {
        for (const auto& item : output) releaseOutput(item);
        output.clear();
    };

    auto makeQueueRoom = [&]() {
        while (!output.empty() && output.size() >= outputQueueLimit)
            dropOldestOutput();
    };

    auto acquireOutputSlot = [&](const D3D11_TEXTURE2D_DESC& sourceDesc,
                                 bool requireUav) -> size_t {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].busy || slots[i].format != sourceDesc.Format ||
                (requireUav && !slots[i].uav)) continue;
            D3D11_TEXTURE2D_DESC existing{};
            slots[i].texture->GetDesc(&existing);
            if (existing.Width == sourceDesc.Width && existing.Height == sourceDesc.Height)
                return i;
        }

        if (slots.size() >= kMaxOutputSlots) {
            // The mix of BGRA source and RGBA UAV slots can change. Reuse
            // an idle incompatible allocation before shedding another image.
            if (std::all_of(slots.begin(),slots.end(),[](const OutputSlot& v){ return v.busy; }))
                dropOldestOutput();
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].busy || slots[i].format != sourceDesc.Format ||
                    (requireUav && !slots[i].uav)) continue;
                D3D11_TEXTURE2D_DESC existing{};
                slots[i].texture->GetDesc(&existing);
                if (existing.Width == sourceDesc.Width && existing.Height == sourceDesc.Height)
                    return i;
            }
        }

        D3D11_TEXTURE2D_DESC desc = sourceDesc;
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.SampleDesc.Count = 1;
        desc.SampleDesc.Quality = 0;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE |
            (requireUav ? D3D11_BIND_UNORDERED_ACCESS : 0u);
        desc.CPUAccessFlags = 0;
        desc.MiscFlags = 0;

        OutputSlot slot;
        slot.format = desc.Format;
        ThrowIfFailed(dev_.Dev()->CreateTexture2D(&desc, nullptr,
                                                  slot.texture.GetAddressOf()),
                      "Create playout output texture");
        if (requireUav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
            uavDesc.Format = desc.Format;
            uavDesc.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            ThrowIfFailed(dev_.Dev()->CreateUnorderedAccessView(
                              slot.texture.Get(), &uavDesc, slot.uav.GetAddressOf()),
                          "Create playout output UAV");
        }
        if (slots.size() >= kMaxOutputSlots) {
            for (size_t i=0; i<slots.size(); ++i) {
                if (slots[i].busy) continue;
                slots[i] = std::move(slot);
                return i;
            }
            return slots.size();
        }
        slots.push_back(std::move(slot));
        return slots.size() - 1;
    };

    auto enqueueSlot = [&](size_t slotIndex, double pts, double sourceTime,
                           bool generated, bool renderedEndpoint) -> bool {
        if (slotIndex >= slots.size()) { countOutputDrop(); return false; }
        while (!output.empty() && output.size() >= outputQueueLimit)
            dropOldestOutput();
        slots[slotIndex].busy = true;
        QueuedOutput item{ slotIndex, pts, sourceTime, generated, renderedEndpoint };
        auto position = std::upper_bound(
            output.begin(), output.end(), pts,
            [](double value, const QueuedOutput& queued) { return value < queued.pts; });
        output.insert(position, item);
        peakDepth = std::max(peakDepth,output.size());
        return true;
    };

    auto queueOutput = [&](ID3D11Texture2D* source, double pts,
                           double sourceTime, bool generated) -> bool {
        if (!source) { countOutputDrop(); return false; }
        makeQueueRoom();
        D3D11_TEXTURE2D_DESC sourceDesc{};
        source->GetDesc(&sourceDesc);
        const size_t slotIndex = acquireOutputSlot(sourceDesc, false);
        if (slotIndex >= slots.size()) { countOutputDrop(); return false; }
        dev_.Ctx()->CopyResource(slots[slotIndex].texture.Get(), source);
        return enqueueSlot(slotIndex, pts, sourceTime, generated, false);
    };

    auto queueGenerated = [&](double t, double pts, double sourceTime) -> bool {
        // FrameGen writes directly into a free queue-owned UAV. This removes
        // the extra full-resolution CopyResource from the old out_ texture
        // into the playout slot for every generated frame.
        makeQueueRoom();
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = capW_; desc.Height = capH_;
        desc.MipLevels = 1; desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        const size_t slotIndex = acquireOutputSlot(desc, true);
        if (slotIndex >= slots.size()) { countOutputDrop(); return false; }
        if (!frameGen_.GenerateInto(t, slots[slotIndex].uav.Get())) {
            countOutputDrop();
            ++generationFailures;
            ++totalGenerationFailures;
            return false;
        }
        return enqueueSlot(slotIndex, pts, sourceTime, t < 1.0, t == 1.0);
    };

    // Sleep(1) is only a useful low-cost poll when the system timer resolution
    // is at least 1 ms. Scope the request to the active FG session and release
    // it on every normal/exceptional exit from this loop.
    const MMRESULT timerResolution = timeBeginPeriod(1);
    if (timerResolution != TIMERR_NOERROR)
        LOGW("timeBeginPeriod(1) failed; idle polling may have coarser wakeups");

    try {
        LOGI("Playout queue initialized: two source segments, max=%u outputs, monitor=%.2f Hz, mode=%s",
             static_cast<unsigned>(kMaxOutputQueue), presenter_.RefreshRateHz(),
             CurrentSettings().presentMode == PresentMode::VSync ? "VSync" :
             CurrentSettings().presentMode == PresentMode::Default ? "Default" : "Immediate/Tearing");

        while (!st.stop_requested()) {
            const Settings s = CurrentSettings();
            if (s.captureDiagnostics != activeCaptureDiagnostics) {
                activeCaptureDiagnostics = s.captureDiagnostics;
                pendingDump = {};
                trace.clear();
                pairs.clear();
                LOGI("Frame diagnostics %s; last valid pair is exported on stop",
                     activeCaptureDiagnostics ? "enabled" : "disabled");
            }
            const bool effectiveVSync =
                s.presentMode == PresentMode::VSync ||
                (s.presentMode == PresentMode::ImmediateTearing &&
                 !presenter_.TearingSupported());
            const bool responsiveX2 = s.pacingPreset == PacingPreset::Responsive &&
                s.fgMode == FgMode::X2 && !s.predictive;
            // A second outstanding flip can absorb a late slot signal.
            // Keep single-flip pacing for synchronized presentation.
            const UINT latencyLimit = effectiveVSync ? 1u : responsiveX2 ? 2u :
                s.pacingPreset == PacingPreset::Responsive ? 1u : 3u;
            presenter_.SetFrameLatencyLimit(latencyLimit);

            // A mode switch invalidates the temporal pair. Discard its pending
            // output and rebuild history from the next captured source frame.
            const bool requestedGeneratedOnlyOutput =
                s.generatedOnlyOutput && s.fgMode != FgMode::Off;
            const bool adaptive = s.fgMode == FgMode::Adaptive;
            const double refresh = std::max(1.0, presenter_.RefreshRateHz());
            const double targetHz = s.fpsCap > 0 ? std::min(double(s.fpsCap),refresh) : refresh;
            const bool targetChanged = previousCap >= 0 && previousCap != s.fpsCap;
            previousCap = s.fpsCap;
            if ((adaptive && targetChanged) || s.fgMode != activeFgMode ||
                requestedGeneratedOnlyOutput != activeGeneratedOnlyOutput) {
                flushOutput();
                // Changing the target must not recompile the full shader set.
                if (s.fgMode == FgMode::Off) frameGen_.Shutdown();
                else frameGen_.ResetHistory();
                nextAdaptive = 0.0;
                responsiveClock.Reset();
                adaptiveGenerating = false;
                frameGenInitFailed_ = false;
                frameGenActive = false;
                fgReadyLogged = false;
                firstGeneratedLogged = false;
                lastSourceTime = 0.0;
                haveSourceIntervalEstimate = false;
                sourceIntervalSamples.clear();
                sourceJitter.Clear();
                presentLateness.Clear();
                startupQueued = false;
                lastOutputEndpointPts = 0.0;
                havePlayoutDelayEstimate = false;
                activeFgMode = s.fgMode;
                activeGeneratedOnlyOutput = requestedGeneratedOnlyOutput;
                pendingDump = {};
                LOGI("FG/output policy changed; playout/history flushed (generated-only=%s)",
                     activeGeneratedOnlyOutput ? "yes" : "no");
            }

            // Drain capture before waiting for a DXGI presentation slot.
            double captureTime = 0.0;
            bool newReal = false;
            if (auto* wgc = dynamic_cast<WGCCapture*>(capture_.get())) {
                newReal = wgc->CopyPendingSurface(realTex_.Get(), &captureTime,
                    s.pacingPreset == PacingPreset::Smooth);
            } else if (capture_ && capture_->IsMonitor()) {
                newReal = capture_->PollFrame(realTex_.Get(), &captureTime);
            }

            if (newReal) {
                pendingDump = {}; // history is about to rotate
                if (!(captureTime > 0.0) || !std::isfinite(captureTime))
                    captureTime = Timer::Now();

                ++sourceFrames;
                ++totalSourceFrames;
                stats.OnSourceFrame(captureTime);

                const double previousSourceTime = lastSourceTime;
                const double delta = previousSourceTime > 0.0
                    ? captureTime - previousSourceTime : 0.0;
                const bool discontinuity = previousSourceTime > 0.0 &&
                    (delta <= 0.0 || delta > 0.250);

                const bool validSourceDelta = delta > 0.001 && delta < 0.250;
                if (validSourceDelta) {
                    sourceIntervalSamples.push_back(delta);
                    while (sourceIntervalSamples.size() > 3)
                        sourceIntervalSamples.pop_front();
                    std::vector<double> orderedIntervals(
                        sourceIntervalSamples.begin(), sourceIntervalSamples.end());
                    std::sort(orderedIntervals.begin(), orderedIntervals.end());
                    const double robustDelta = orderedIntervals[orderedIntervals.size() / 2];
                    if (!haveSourceIntervalEstimate) {
                        sourceIntervalEma = robustDelta;
                        haveSourceIntervalEstimate = true;
                        sourceJitter.Push(0.0);
                    } else {
                        // Median-of-three rejects isolated capture jitter while
                        // the EMA follows sustained source-rate changes quickly.
                        sourceJitter.Push(std::abs(robustDelta - sourceIntervalEma));
                        const double boundedDelta = std::clamp(
                            robustDelta, sourceIntervalEma * 0.50, sourceIntervalEma * 1.50);
                        sourceIntervalEma = sourceIntervalEma * 0.70 + boundedDelta * 0.30;
                    }
                }

                const int configuredFactor = FrameFactor(s.fgMode);
                const double ratio = sourceIntervalEma * targetHz;
                if (!adaptive || !validSourceDelta || sourceIntervalEma > .100 || ratio <= 1.0)
                    adaptiveGenerating = false;
                else if (ratio > 1.03)
                    adaptiveGenerating = true;
                const int factor = adaptive ? (adaptiveGenerating
                    ? std::clamp(int(std::ceil(ratio)),2,4) : 1) : configuredFactor;
                const int outputFactor = (!adaptive && s.fgMode != FgMode::Off && s.predictive)
                    ? factor + 1 : factor;
                const double queueSegments = s.pacingPreset == PacingPreset::Responsive ? 1.0
                    : s.pacingPreset == PacingPreset::Smooth ? 2.5 : 2.0;
                outputQueueTarget = static_cast<size_t>(std::clamp(
                    static_cast<int>(std::ceil(outputFactor * queueSegments)), outputFactor + 1,
                    static_cast<int>(kMaxOutputQueue)));
                outputQueueLimit = BurstCapacity(outputQueueTarget, outputFactor, kMaxOutputQueue);
                // A live target change must not evict queued frames. Enforce
                // capacity on insertion, after the new segment is known.
                const double outputInterval = sourceIntervalEma /
                    static_cast<double>(std::max(1, outputFactor));

                if (validSourceDelta) {
                    const double requiredDelay = RecommendedPlayoutDelay(
                        sourceIntervalEma, outputFactor,
                        frameGen_.FlowGpuMs(), frameGen_.BlendGpuMs(),
                        presenter_.RefreshRateHz(),
                        kMinPlayoutDelay, kMaxPlayoutDelay);
                    // Keep a small pacing lead, then grow it only when recent
                    // capture jitter or actual present lateness warrants it.
                    // If the output queue is already full for the next segment,
                    // extra delay cannot improve throughput and only adds lag.
                    const bool queueHasHeadroom =
                        output.size() + static_cast<size_t>(std::max(1, outputFactor))
                            < outputQueueTarget;
                    const double jitterP95 = sourceJitter.Count() >= 12
                        ? sourceJitter.Percentile(0.95) : 0.0;
                    const double lateP95 = presentLateness.Count() >= 12
                        ? presentLateness.Percentile(0.95) : 0.0;
                    const double minHeadroom = outputInterval *
                        (s.pacingPreset == PacingPreset::Responsive ? 0.20
                         : s.pacingPreset == PacingPreset::Smooth ? 1.25 : 0.75);
                    const double maxHeadroom = outputInterval *
                        (s.pacingPreset == PacingPreset::Responsive ? 0.75
                         : s.pacingPreset == PacingPreset::Smooth ? 2.00 : 1.50);
                    const double jitterScale = s.pacingPreset == PacingPreset::Responsive ? 0.5 : 1.0;
                    const double adaptiveHeadroom = queueHasHeadroom
                        ? std::clamp(minHeadroom + std::max(jitterP95, lateP95) * jitterScale,
                                     minHeadroom, maxHeadroom)
                        : minHeadroom;
                    const double targetDelay = std::clamp(
                        requiredDelay + adaptiveHeadroom,
                        kMinPlayoutDelay, kMaxPlayoutDelay);
                    if (!havePlayoutDelayEstimate) {
                        playoutDelay = targetDelay;
                        havePlayoutDelayEstimate = true;
                    } else {
                        const double response = targetDelay > playoutDelay ? 0.25 : 0.04;
                        playoutDelay += (targetDelay - playoutDelay) * response;
                    }
                }

                if (discontinuity) {
                    frameGen_.ResetHistory();
                    flushOutput();
                    haveSourceIntervalEstimate = false;
                    sourceIntervalSamples.clear();
                    sourceJitter.Clear();
                    presentLateness.Clear();
                    startupQueued = false;
                    lastOutputEndpointPts = 0.0;
                    havePlayoutDelayEstimate = false;
                    LOGW("Capture discontinuity %.1f ms; reset temporal and output queues",
                         delta * 1000.0);
                }

                ID3D11Texture2D* currentEndpoint = realTex_.Get();
                bool frameGenReady = false;
                if (s.fgMode != FgMode::Off && factor > 1) {
                    if (!frameGenActive) {
                        frameGen_.ResetHistory();
                        frameGenActive = true;
                        fgReadyLogged = false;
                    }
                    if (EnsureFrameGen(s)) {
                        frameGen_.OnNewRealFrame(realTex_, realView_, delta);
                        frameGenReady = frameGen_.Ready();
                        if (frameGenReady && !fgReadyLogged) {
                            LOGI("FrameGen temporal history ready (%ux%u)", capW_, capH_);
                            fgReadyLogged = true;
                        }
                        if (frameGen_.CurrentFrame())
                            currentEndpoint = frameGen_.CurrentFrame();
                    }
                } else {
                    if (frameGenActive) frameGen_.ResetHistory();
                    frameGenActive = false;
                    // FG is off: pass the captured frame directly to the presenter.
                    frameGenReady = false;
                }

                // In generated-only mode captured source textures are strictly
                // inputs to temporal history/flow estimation. Even the segment
                // endpoints are rendered through GenerateInto() into queue-owned
                // output textures before they reach Presenter. If FG is disabled
                // or initialization failed, fall back to source output rather
                // than freezing the window.
                const bool generatedOnlyOutput =
                    s.generatedOnlyOutput && s.fgMode != FgMode::Off &&
                    factor > 1 && !frameGenInitFailed_;

                if (!frameGenReady || s.fgMode == FgMode::Off || !validSourceDelta ||
                    discontinuity || !startupQueued || factor <= 1) {
                    nextAdaptive = 0.0;
                    responsiveClock.Reset();
                    // This is a standalone source frame (startup, FG-off, or
                    // discontinuity), not an interpolation segment.
                    double endpointPts = captureTime + playoutDelay;
                    if (validSourceDelta && startupQueued && !discontinuity &&
                        lastOutputEndpointPts > 0.0) {
                        const double predictedEndpoint =
                            lastOutputEndpointPts + sourceIntervalEma;
                        const double phaseError = captureTime + playoutDelay - predictedEndpoint;
                        const double maxCorrection = sourceIntervalEma * 0.50;
                        endpointPts = predictedEndpoint + std::clamp(
                            phaseError * 0.15, -maxCorrection, maxCorrection);
                    }
                    if (!generatedOnlyOutput)
                        queueOutput(currentEndpoint, endpointPts, captureTime, false);
                    lastOutputEndpointPts = endpointPts;
                    startupQueued = true;
                } else {
                    // Keep the output cadence smooth while phase-locking its
                    // endpoint to capture time. Without phase correction, a
                    // sustained source-rate change makes queued PTS drift into
                    // the future and looks like generation has frozen.
                    const double originalStart = lastOutputEndpointPts > 0.0
                        ? lastOutputEndpointPts
                        : previousSourceTime + playoutDelay;
                    const double readyAt = Timer::Now();
                    double startPts, endpointPts;
                    if (s.pacingPreset == PacingPreset::Responsive && !adaptive && outputFactor == 2) {
                        auto plan = responsiveClock.Schedule(originalStart, captureTime, readyAt,
                            delta, refresh, output.size(), kMaxPlayoutDelay);
                        startPts = plan.start;
                        endpointPts = plan.end;
                        if (plan.recovered) ++recoveries;
                        ++responsivePairs;
                    } else {
                        responsiveClock.Reset();
                        startPts = adaptive ? originalStart : RecoverSegmentStart(
                            originalStart,sourceIntervalEma,outputFactor,readyAt,captureTime,
                            kMaxPlayoutDelay,output.empty());
                        const bool recovered = startPts > originalStart;
                        if (recovered) ++recoveries;
                        const double predictedEndpoint = startPts + sourceIntervalEma;
                        const double phaseError = captureTime + playoutDelay - predictedEndpoint;
                        const double maxCorrection = sourceIntervalEma * 0.50;
                        endpointPts = recovered ? predictedEndpoint : std::max(
                            startPts + outputInterval,
                            predictedEndpoint + std::clamp(
                                phaseError * 0.15, -maxCorrection, maxCorrection));
                    }
                    if (activeCaptureDiagnostics) {
                        if (pairs.size() >= 4096) pairs.pop_front();
                        pairs.push_back({captureTime,readyAt,originalStart,startPts,endpointPts,
                                         output.size(),outputQueueTarget,outputQueueLimit,
                                         outputFactor,adaptive});
                    }
                    const FrameSchedule schedule = adaptive
                        ? FramePacingScheduler::Adaptive(startPts,endpointPts,targetHz,
                                                        nextAdaptive,generatedOnlyOutput)
                        : generatedOnlyOutput
                        ? FramePacingScheduler::BuildGeneratedOnlySegment(
                            startPts, endpointPts, outputFactor)
                        : FramePacingScheduler::BuildSegment(
                            startPts, endpointPts, outputFactor);
                    if (activeCaptureDiagnostics && schedule.count > 0) {
                        pendingDump = {previousSourceTime, captureTime, startPts,
                                       endpointPts, outputFactor, generatedOnlyOutput, adaptive, schedule};
                    }
                    for (size_t i = 0; i < schedule.count; ++i) {
                        const ScheduledFrame& scheduled = schedule.frames[i];
                        if (scheduled.generated) {
                            const bool intermediate = scheduled.t < 1.0;
                            if (intermediate) ++plannedIntermediates;
                            if (FramePacingScheduler::Superseded(schedule,i,Timer::Now())) {
                                ++skippedBeforeDispatch;
                                countOutputDrop();
                                continue;
                            }
                            const bool queued = queueGenerated(scheduled.t, scheduled.pts, captureTime);
                            if (queued && intermediate) ++queuedIntermediates;
                            if (queued && intermediate && !firstGeneratedLogged) {
                                LOGI("FrameGen generated first scheduled sample (factor=%d, t=%.3f)",
                                     outputFactor, scheduled.t);
                                firstGeneratedLogged = true;
                            }
                        } else if (!generatedOnlyOutput) {
                            queueOutput(currentEndpoint, scheduled.pts, captureTime, false);
                        }
                    }
                    lastOutputEndpointPts = endpointPts;
                }

                lastSourceTime = captureTime;
            }

            const double now = Timer::Now();
            // The adaptive clock already enforces the target. An additional
            // cap relative to the last Present would accumulate wake-up jitter.
            const double capInterval = s.fpsCap > 0 && !(adaptive && frameGenActive)
                ? 1.0 / static_cast<double>(s.fpsCap) : 0.0;

            const double minPresentInterval = responsiveX2 && !effectiveVSync
                ? ResponsiveSubmitInterval(refresh, capInterval) : capInterval;
            size_t dueCount = 0;
            while (dueCount < output.size() && output[dueCount].pts <= now)
                ++dueCount;

            bool didPresent = false;
            const bool eligible = dueCount > 0 && now - lastPresentTime >= minPresentInterval;
            if (!eligible) {
                firstSlotMiss = 0.0;
            } else if (!presenter_.TryAcquireFrameSlot()) {
                if (firstSlotMiss == 0.0) firstSlotMiss = now;
                ++slotMisses;
            } else {
                const double slotWait = firstSlotMiss > 0.0 ? now - firstSlotMiss : 0.0;
                firstSlotMiss = 0.0;
                while (dueCount > 1) {
                    dropOldestOutput(true);
                    --dueCount;
                }

                const QueuedOutput item = output.front();
                ID3D11Texture2D* frame = slots[item.slot].texture.Get();

                HudState hud = stats.Snapshot();
                hud.extendedOverlay = s.overlayMode == OverlayMode::Extended;
                hud.sessionSeconds = static_cast<float>(std::max(0.0, now - activationStarted));
                hud.qualityLabel = Settings::FgQualityName(s.fgQuality);
                hud.generationFailures = static_cast<float>(generationFailures);
                if (s.fgMode == FgMode::Off) {
                    hud.fgLabel = L"OFF";
                } else {
                    const int hudFactor = FrameFactor(s.fgMode) + (s.predictive ? 1 : 0);
                    hud.fgLabel = L"x" + std::to_wstring(hudFactor);
                }
                if (adaptive) hud.fgLabel = L"Auto " + std::to_wstring(int(std::round(targetHz)));
                hud.outputQueueDepth = static_cast<float>(output.size());
                hud.outputQueueTarget = static_cast<float>(outputQueueLimit);
                if (wgcStats)
                    hud.captureQueueDepth = static_cast<float>(wgcStats->PendingCount());

                const bool useVSync =
                    s.presentMode == PresentMode::VSync ||
                    (s.presentMode == PresentMode::ImmediateTearing &&
                     !presenter_.TearingSupported());
                const bool allowTearing =
                    s.presentMode == PresentMode::ImmediateTearing &&
                    presenter_.TearingSupported();
                const double submit = Timer::Now();
                const bool accepted = s.showHud
                    ? presenter_.Present(frame, useVSync, allowTearing, &hud)
                    : presenter_.Present(frame, useVSync, allowTearing, nullptr);

                if (accepted) {
                    ++presents;
                    ++totalPresents;
                    if (responsiveX2 && presenter_.OutputQueueTarget() == 2u) ++twoSlotPresents;
                    if (item.renderedEndpoint) ++acceptedRenderedEndpoints;
                    if (item.generated) {
                        ++generatedPresented;
                        ++totalGeneratedPresented;
                    }
                    const double presentedAt = Timer::Now();
                    presentTimes.push_back(presentedAt);
                    if (presentTimes.size() > kPresentTimeWindow) {
                        presentTimes.pop_front();
                    }
                    presentLateness.Push(std::max(0.0, presentedAt - item.pts));
                    stats.OnPresent(presentedAt);
                    stats.OnFrameLatency(std::max(0.0, presentedAt - item.sourceTime));
                    if (activeCaptureDiagnostics) {
                        if (trace.size() >= 4096) trace.pop_front();
                        trace.push_back({item.sourceTime,item.pts,presentedAt,
                            frameGen_.FlowGpuMs(),frameGen_.BlendGpuMs(),item.generated,
                            output.size(),totalOutputDropped,submit,slotWait,presenter_.OutputQueueTarget()});
                    }
                    lastPresentTime = presentedAt;

                    releaseOutput(item);
                    output.pop_front();
                    didPresent = true;
                }
            }

            const double statsNow = Timer::Now();
            if (statsNow - lastStatUpdate >= 1.0) {
                const double elapsed = std::max(statsNow - lastStatUpdate, 1e-3);
                const double consumedRate = double(sourceFrames) / elapsed;
                double captureRate = consumedRate;
                double captureDroppedRate = 0.0;
                if (wgcStats) {
                    const uint64_t captureCount = wgcStats->FramesArrived();
                    const uint64_t droppedCount = wgcStats->FramesDropped();
                    captureRate = double(captureCount - lastCaptureCount) / elapsed;
                    captureDroppedRate = double(droppedCount - lastCaptureDropCount) / elapsed;
                    lastCaptureCount = captureCount;
                    lastCaptureDropCount = droppedCount;
                }

                // Calculate true Output FPS based on actual Present() timings
                double outFps = 0.0;
                if (presentTimes.size() >= 2) {
                    const double timeSpan = presentTimes.back() - presentTimes.front();
                    if (timeSpan > 1e-6) {
                        outFps = double(presentTimes.size() - 1) / timeSpan;
                    }
                } else if (presents > 0) {
                    outFps = double(presents) / elapsed;  // Fallback to counter-based
                }

                stats.SetSrcFps(static_cast<float>(captureRate));
                stats.SetConsumedFps(static_cast<float>(consumedRate));
                stats.SetDroppedFps(static_cast<float>(captureDroppedRate));
                stats.SetOutFps(static_cast<float>(outFps));
                stats.SetGenFps(static_cast<float>(double(generatedPresented) / elapsed));
                stats.SetRepeatFps(0.0f);
                stats.SetCaptureQueueDepth(wgcStats
                    ? static_cast<float>(wgcStats->PendingCount()) : 0.0f);
                stats.SetOutputQueueDepth(static_cast<float>(output.size()));
                stats.SetOutputQueueDroppedFps(static_cast<float>(double(outputDropped) / elapsed));
                stats.SetFlowGpuMs(frameGen_.FlowGpuMs());
                stats.SetBlendGpuMs(frameGen_.BlendGpuMs());

                if (outputDropped >= 30) {
                    LOGW("Playout shed %u stale/late frames in %.1f s (queue=%zu/%zu, submit=%.1f fps)",
                         outputDropped, elapsed, output.size(), outputQueueLimit, outFps);
                }
                if (generationFailures > 0) {
                    LOGE("Frame generation failed %u times in %.1f s; temporal history may need rebuilding",
                         generationFailures, elapsed);
                }

                sourceFrames = 0;
                presents = 0;
                generatedPresented = 0;
                outputDropped = 0;
                generationFailures = 0;
                lastStatUpdate = statsNow;

                if (TargetClosed()) {
                    LOGI("target closed; present loop exits (UI thread will finalize)");
                    break;
                }
            }

            if (!newReal && !didPresent) {
                // Sleep(0) only yields to equal-priority threads and can leave
                // this loop spinning at 100% CPU while waiting for the next
                // source frame/deadline. WGC delivers frames asynchronously;
                // a 1 ms bounded poll keeps capture latency low without busy-waiting.
                Sleep(1);
            }
        }
    } catch (const std::exception& e) {
        LOGE("Present loop aborted: %s", e.what());
        running_ = false;
        frameGen_.Shutdown();
        hud_.Shutdown();
        presenter_.Shutdown();
    } catch (...) {
        LOGE("Present loop aborted: unknown exception");
        running_ = false;
        frameGen_.Shutdown();
        hud_.Shutdown();
        presenter_.Shutdown();
    }
    if (timerResolution == TIMERR_NOERROR) timeEndPeriod(1);
    LOGI("Skipped before GPU submission=%llu", skippedBeforeDispatch);
    LOGI("Intermediate slots: planned=%llu queued=%llu PresentAccepted=%llu "
         "unsubmitted=%llu (includes flush/stop); rendered endpoints accepted=%llu",
         plannedIntermediates, queuedIntermediates, totalGeneratedPresented,
         plannedIntermediates - totalGeneratedPresented, acceptedRenderedEndpoints);
    output.clear();
    slots.clear();

    const double activationSeconds = std::max(1e-3, Timer::Now() - activationStarted);
    const uint64_t capturedFrames = wgcStats
        ? wgcStats->FramesArrived() - activationCaptureStart : totalSourceFrames;
    const uint64_t captureDropped = wgcStats
        ? wgcStats->FramesDropped() - activationCaptureDropStart : 0;
    const ActivationStatsSummary summary = stats.ActivationSummary();
    LOGI("Activation #%llu summary: %.1f s; capture=%llu (%.1f fps, dropped=%llu), consumed=%llu (%.1f fps, intervals=%llu, 1%% low=%.1f); output=%llu (%.1f fps, intervals=%llu, 1%% low=%.1f), generated=%llu (%.1f fps); FT output avg/p50/p95/p99=%.2f/%.2f/%.2f/%.2f ms; source avg/p95/p99=%.2f/%.2f/%.2f ms; latency samples=%llu p50/p95=%.2f/%.2f ms; output shed=%llu, generation failures=%llu; GPU flow/blend EMA=%.2f/%.2f ms",
         static_cast<unsigned long long>(activationId), activationSeconds,
         static_cast<unsigned long long>(capturedFrames), capturedFrames / activationSeconds,
         static_cast<unsigned long long>(captureDropped),
         static_cast<unsigned long long>(totalSourceFrames), totalSourceFrames / activationSeconds,
         static_cast<unsigned long long>(summary.sourceFrameTime.samples),
         summary.sourceFrameTime.onePercentLowFps,
         static_cast<unsigned long long>(totalPresents), totalPresents / activationSeconds,
         static_cast<unsigned long long>(summary.outputFrameTime.samples),
         summary.outputFrameTime.onePercentLowFps,
         static_cast<unsigned long long>(totalGeneratedPresented),
         totalGeneratedPresented / activationSeconds,
         summary.outputFrameTime.averageMs, summary.outputFrameTime.p50Ms,
         summary.outputFrameTime.p95Ms, summary.outputFrameTime.p99Ms,
         summary.sourceFrameTime.averageMs, summary.sourceFrameTime.p95Ms,
         summary.sourceFrameTime.p99Ms,
         static_cast<unsigned long long>(summary.captureToPresentLatency.samples),
         summary.captureToPresentLatency.p50Ms, summary.captureToPresentLatency.p95Ms,
         static_cast<unsigned long long>(totalOutputDropped),
           static_cast<unsigned long long>(totalGenerationFailures),
           frameGen_.FlowGpuMs(), frameGen_.BlendGpuMs());

    // Keep diagnostic GPU work and disk I/O outside activation timings.
    if (activeCaptureDiagnostics && (!trace.empty() || pendingDump.factor > 1)) {
        try {
            // Activation counters restart with the process. Reserve a fresh
            // directory so a timing-only export cannot inherit an old image.
            const auto root = std::filesystem::path(AppDataDir()) / "diagnostics";
            std::filesystem::create_directories(root);
            auto number = activationId;
            auto activation = root / ("activation_" + std::to_string(number));
            while (!std::filesystem::create_directory(activation)) {
                activation = root / ("activation_" + std::to_string(++number));
            }
            const auto dir = activation / "segment_0001";
            std::filesystem::create_directory(dir);
            const auto directory = dir.wstring();
            std::ofstream timing(dir / "present.csv");
            timing << "capture_b_s,deadline_s,present_return_s,late_ms,flow_gpu_ema_ms,blend_gpu_ema_ms,intermediate,queue_depth,drops_total,submit_s,slot_wait_ms,presenter_ms,dxgi_limit\n"
                   << std::fixed << std::setprecision(7);
            for (const auto& row : trace)
                timing << row.capture << ',' << row.pts << ',' << row.accepted << ','
                       << (row.accepted-row.pts)*1000.0 << ',' << row.flowMs << ',' << row.blendMs
                       << ',' << row.intermediate << ',' << row.depth << ',' << row.dropped
                       << ',' << row.submit << ',' << row.slotWait * 1000.0
                       << ',' << (row.accepted - row.submit) * 1000.0 << ',' << row.latencyLimit << '\n';
            std::ofstream pairLog(dir / "pairs.csv");
            pairLog << "capture_b_s,ready_s,original_start_s,start_s,end_s,depth_before,target,capacity,factor,adaptive\n"
                    << std::fixed << std::setprecision(7);
            for (const auto& pair : pairs)
                pairLog << pair.capture << ',' << pair.ready << ',' << pair.originalStart << ','
                        << pair.start << ',' << pair.end << ',' << pair.depth << ',' << pair.target
                        << ',' << pair.capacity << ',' << pair.factor << ',' << pair.adaptive << '\n';
            std::ofstream report(dir / "runtime.txt");
            report << "activation_seconds=" << activationSeconds << "\nrefresh_hz=" << presenter_.RefreshRateHz()
                   << "\nconsumed=" << totalSourceFrames << "\ncapture_drops=" << captureDropped
                   << "\npresent_accepted=" << totalPresents << "\nintermediate_planned=" << plannedIntermediates
                   << "\nintermediate_queued=" << queuedIntermediates << "\nintermediate_accepted=" << totalGeneratedPresented
                   << "\nskipped_before_dispatch=" << skippedBeforeDispatch << "\noutput_drops=" << totalOutputDropped
                   << "\ncapacity_drops=" << capacityDrops << "\ncapacity_intermediate=" << capacityIntermediate
                   << "\nlate_drops=" << lateDrops << "\nlate_intermediate=" << lateIntermediate
                   << "\nresponsive_clock_pairs=" << responsivePairs
                   << "\nslot_poll_misses=" << slotMisses
                   << "\nresponsive_two_slot_presents=" << twoSlotPresents
                   << "\nclock_recoveries=" << recoveries << "\npeak_queue_depth=" << peakDepth
                   << "\ngeneration_failures=" << totalGenerationFailures
                   << "\noutput_p50_ms=" << summary.outputFrameTime.p50Ms
                   << "\noutput_p95_ms=" << summary.outputFrameTime.p95Ms
                   << "\noutput_p99_ms=" << summary.outputFrameTime.p99Ms << '\n';
            if (!timing.flush() || !report.flush() || !pairLog.flush()) LOGW("Unable to save timing report");
            if (pendingDump.factor <= 1 || !frameGen_.Ready()) {
                LOGI("Saved timing only, no valid interpolation pair: %ls", directory.c_str());
            } else if (frameGen_.DumpDiagnosticSegment(directory, pendingDump.captureA,
                    pendingDump.captureB, pendingDump.ptsA, pendingDump.ptsB,
                    pendingDump.factor, pendingDump.includeEndpoint,
                    pendingDump.adaptive ? &pendingDump.schedule : nullptr)) {
                LOGI("Frame diagnostics saved: %ls", directory.c_str());
            } else {
                LOGW("Frame diagnostics export failed on stop");
            }
        } catch (...) {
            LOGW("Frame diagnostics export threw on stop");
        }
    }
}

} // namespace fs
