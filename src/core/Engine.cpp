#include "core/Engine.h"
#include "capture/DDACapture.h"
#include "capture/WGCCapture.h"
#include "util/Common.h"
#include "util/Log.h"
#include "util/Timer.h"
#include <dwmapi.h>
#include <psapi.h>

#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "dwmapi.lib")

namespace fs {

Engine& Engine::I() {
    static Engine e;
    return e;
}

static int FrameFactor(FgMode mode) {
    switch (mode) {
    case FgMode::X2: return 2;
    case FgMode::X3: return 3;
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

std::vector<TargetWindow> Engine::EnumerateTargets() {
    std::vector<TargetWindow> out;
    EnumWindows([](HWND h, LPARAM lp) -> BOOL {
        auto* list = reinterpret_cast<std::vector<TargetWindow>*>(lp);
        if (!IsWindowVisible(h)) return TRUE;
        // Never offer our own window as a scaling target.
        DWORD pid = 0;
        GetWindowThreadProcessId(h, &pid);
        if (pid == GetCurrentProcessId()) return TRUE;
        if (GetWindowLongW(h, GWL_EXSTYLE) & WS_EX_TOOLWINDOW) return TRUE;
        // Skip cloaked UWP ghosts.
        BOOL cloaked = FALSE;
        if (SUCCEEDED(DwmGetWindowAttribute(h, DWMWA_CLOAKED, &cloaked, sizeof(cloaked))) && cloaked)
            return TRUE;
        wchar_t title[256]{};
        if (!GetWindowTextW(h, title, 256)) return TRUE;
        if (wcslen(title) < 2) return TRUE;
        list->push_back({ h, title, ExeOfWindow(h) });
        return TRUE;
    }, reinterpret_cast<LPARAM>(&out));

    std::sort(out.begin(), out.end(), [](const TargetWindow& a, const TargetWindow& b) {
        return a.title < b.title;
    });
    return out;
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
    frameGen_.Shutdown();
    frameGenInitFailed_ = false;

    lastPresented_.Reset();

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
    } else {
        LOGI("Presentation mode: VSync");
    }
    presenter_.SetHud(&hud_);
    if (!hud_.Init(dev_, presenter_.Width(), presenter_.Height(), DXGI_FORMAT_B8G8R8A8_UNORM))
        LOGW("HUD init failed; continuing without overlay");

    // 3) Source texture. Spatial fitting is done by the presenter's simple
    // bilinear blit, so no CAS/RCAS/Lanczos scaler is part of the FG path.
    realTex_ = dev_.CreateTexture(capW_, capH_, DXGI_FORMAT_B8G8R8A8_UNORM,
                                  D3D11_BIND_SHADER_RESOURCE);

    // 4) Optional flow-based frame generation.
    if (settings_.fgMode != FgMode::Off && !EnsureFrameGen(settings_)) {
        LOGE("Frame Generation is enabled but could not initialize; aborting start");
        Stop();
        return false;
    }

    // 5) Pacer + present thread.
    {
        std::lock_guard<std::mutex> g(settingsMtx_);
        pacer_ = PacerMath(s.predictive ? 1.04 : 1.0, FrameFactor(s.fgMode));
    }
    stats.Reset();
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
    realTex_.Reset();
    lastPresented_.Reset();
    dev_.Shutdown();
    LOGI("Engine stopped");
}

bool Engine::TargetClosed() const {
    if (auto* wgc = dynamic_cast<WGCCapture*>(capture_.get())) return wgc->TargetClosed();
    return false;
}

void Engine::ApplySettings(const Settings& s) {
    std::lock_guard<std::mutex> g(settingsMtx_);
    // Slider/HUD/FPS-cap changes must not discard the current temporal segment.
    // Rebuild pacing only when the FG factor or prediction policy actually changes.
    if (s.fgMode != settings_.fgMode || s.predictive != settings_.predictive)
        pacer_ = PacerMath(s.predictive ? 1.04 : 1.0, FrameFactor(s.fgMode));
    settings_ = s;
}

Settings Engine::CurrentSettings() const {
    std::lock_guard<std::mutex> g(settingsMtx_);
    return settings_;
}

TickDecision Engine::TickPacer(double now) {
    std::lock_guard<std::mutex> g(settingsMtx_);
    return pacer_.Tick(now);
}

double Engine::pacerLatestArrival() {
    std::lock_guard<std::mutex> g(settingsMtx_);
    return pacer_.LatestArrival();
}

// ------------------------------------------------------------ framegen mgmt ----
bool Engine::EnsureFrameGen(const Settings& s) {
    if (s.fgMode == FgMode::Off || frameGenInitFailed_) return false;
    try {
        if (frameGen_.Width() != 0 && (frameGen_.Width() != capW_ || frameGen_.Height() != capH_))
            frameGen_.Shutdown();
        if (frameGen_.Width() == 0) {
            if (!frameGen_.Init(dev_, capW_, capH_, s.fgQuality, s.artifactSuppression)) {
                LOGE("FrameGen initialization failed at %ux%u", capW_, capH_);
                frameGen_.Shutdown();
                frameGenInitFailed_ = true;
                return false;
            }
        }
        frameGen_.ApplySettings(s.fgQuality, s.artifactSuppression);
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
    double lastRealArrival = 0.0;
    double lastStatUpdate = Timer::Now();
    uint32_t sourceFrames = 0; // source frames consumed by the engine
    uint32_t presents = 0;      // successful DXGI Present submissions
    uint32_t generated = 0;     // generated frames successfully submitted
    uint32_t repeated = 0;      // successful HOLD/repeat submissions
    auto* wgcStats = dynamic_cast<WGCCapture*>(capture_.get());
    uint64_t lastCaptureCount = wgcStats ? wgcStats->FramesArrived() : 0;
    uint64_t lastDroppedCount = wgcStats ? wgcStats->FramesDropped() : 0;
    FgMode activeFgMode = CurrentSettings().fgMode;
    bool fgReadyLogged = false;
    bool firstGeneratedLogged = false;

    try {
    while (!st.stop_requested()) {
        // Read a consistent settings snapshot before waiting. FPS cap changes
        // therefore take effect without restarting the capture session.
        const Settings s = CurrentSettings();
        const bool immediatePresent =
            s.presentMode == PresentMode::ImmediateTearing && presenter_.TearingSupported();
        const double minInterval = s.fpsCap > 0 ? 1.0 / s.fpsCap : 0.0;
        double now = presenter_.WaitTick(minInterval);

        // --- drain the newest capture frame -------------------------------
        const double previousSourceTime = lastRealArrival;
        bool newReal = false;
        if (auto* wgc = dynamic_cast<WGCCapture*>(capture_.get())) {
            double tArr = 0.0;
            if (wgc->CopyPendingSurface(realTex_.Get(), &tArr)) {
                lastRealArrival = tArr > 0.0 ? tArr : Timer::Now();
                newReal = true;
            }
        } else if (capture_ && capture_->IsMonitor()) {
            double captureTime = 0.0;
            if (capture_->PollFrame(realTex_.Get(), &captureTime)) {
                lastRealArrival = captureTime > 0.0 ? captureTime : Timer::Now();
                newReal = true;
            }
        }

        if (s.fgMode != activeFgMode) {
            // A mode transition invalidates the old temporal pair. Rebuild
            // history using only frames captured under the new mode.
            frameGen_.Shutdown();
            frameGenInitFailed_ = false;
            fgReadyLogged = false;
            firstGeneratedLogged = false;
            activeFgMode = s.fgMode;
        }

        if (newReal) {
            const double sourceGap = previousSourceTime > 0.0
                ? lastRealArrival - previousSourceTime : 0.0;
            if (sourceGap > 0.250) {
                // Do not estimate optical flow across a pause, alt-tab or a
                // capture stall. Keep allocations, but require a fresh pair.
                frameGen_.ResetHistory();
                LOGW("Capture discontinuity %.1f ms; resetting FrameGen history", sourceGap * 1000.0);
            }
            { std::lock_guard<std::mutex> g(settingsMtx_); pacer_.OnSourceFrame(lastRealArrival); }
            stats.OnSourceFrame(lastRealArrival);
            ++sourceFrames;
            if (s.fgMode != FgMode::Off) {
                if (EnsureFrameGen(s)) {
                    frameGen_.OnNewRealFrame(realTex_.Get());
                    if (frameGen_.Ready() && !fgReadyLogged) {
                        LOGI("FrameGen temporal history ready (%ux%u)", capW_, capH_);
                        fgReadyLogged = true;
                    }
                }
            }
        }

        // Capture draining and flow recomputation above can take measurable
        // CPU/GPU submission time. Sample QPC again immediately before pacing
        // so generated t follows the frame that will actually be submitted.
        now = Timer::Now();

        // --- decide what this display tick shows ---------------------------
        const TickDecision d = TickPacer(now);

        // In immediate/VRR mode, do not enqueue the same surface again just
        // because another display tick occurred. The scanout retains the last
        // image until a genuinely new real/generated sample is ready. This
        // avoids filling the flip queue with duplicate HOLD presents.
        if (immediatePresent && d.kind == TickDecision::Kind::Skip) {
            Sleep(1); // avoid a hot loop when the waitable object is already signaled
            continue;
        }

        ID3D11Texture2D* frame = nullptr;
        bool repeatFrame = (d.kind == TickDecision::Kind::Skip);
        bool generatedFrame = false;

        if (d.kind == TickDecision::Kind::Real) {
            // First endpoint of a new temporal pair. If it was already shown
            // as the previous pair's right endpoint, PacerMath returns Skip.
            frame = (s.fgMode != FgMode::Off && frameGen_.Ready())
                ? frameGen_.PreviousFrame() : realTex_.Get();
        } else if (d.kind == TickDecision::Kind::Current) {
            frame = (s.fgMode != FgMode::Off && frameGen_.Ready())
                ? frameGen_.CurrentFrame() : realTex_.Get();
        } else if (d.kind == TickDecision::Kind::Generated) {
            if (s.fgMode != FgMode::Off && frameGen_.Ready()) {
                frame = frameGen_.Generate(d.t);
                generatedFrame = (frame != nullptr);
                if (frame && !firstGeneratedLogged) {
                    LOGI("FrameGen produced first generated frame (t=%.3f)", d.t);
                    firstGeneratedLogged = true;
                }
            }
        } else {
            // Skip is a display refresh slot with no new temporal sample.
            // Re-submit the retained image to keep the flip-model waitable
            // swapchain paced; this is counted as HOLD, not as new output.
            frame = lastPresented_.Get();
        }

        // If FG is warming up or a generated sample failed, retain the last
        // valid output. Never count that as a newly generated frame.
        if (!frame && !immediatePresent) {
            frame = lastPresented_.Get();
            repeatFrame = (frame != nullptr);
        }
        if (!frame) {
            // Startup warm-up: wait for the next capture without spinning on
            // an already-signaled waitable swapchain object.
            Sleep(1);
            continue;
        }

        const double submit = Timer::Now();
        const HudState priorHud = stats.Snapshot();
        HudState hud = priorHud;
        hud.fgLabel = Settings::FgModeName(s.fgMode);
        hud.outputQueueTarget = float(presenter_.OutputQueueTarget());
        if (auto* wgc = dynamic_cast<WGCCapture*>(capture_.get()))
            hud.captureQueueDepth = float(wgc->PendingCount());

        const bool useVSync = !immediatePresent;
        const bool presentAccepted = s.showHud
            ? presenter_.Present(frame, useVSync, &hud)
            : presenter_.Present(frame, useVSync, nullptr);

        if (presentAccepted) {
            ++presents;
            if (repeatFrame) {
                ++repeated;
            } else {
                if (lastRealArrival > 0.0)
                    stats.OnFrameLatency(submit - lastRealArrival);
                if (generatedFrame) ++generated;
            }
            stats.OnPresent(submit);
            lastPresented_ = frame;
        }

        // --- ~1 Hz stats update ---------------------------------------------
        const double statsNow = Timer::Now();
        if (statsNow - lastStatUpdate >= 1.0) {
            // Report measured throughput over the whole statistics window.
            // The old HUD used 1 / last source-frame interval, which is not an
            // FPS average and can look frozen at (for example) 55.0 indefinitely.
            const double statsElapsed = std::max(statsNow - lastStatUpdate, 1e-3);
            const double consumedRate = double(sourceFrames) / statsElapsed;
            double captureRate = consumedRate;
            double droppedRate = 0.0;
            if (wgcStats) {
                const uint64_t captureCount = wgcStats->FramesArrived();
                const uint64_t droppedCount = wgcStats->FramesDropped();
                captureRate = double(captureCount - lastCaptureCount) / statsElapsed;
                droppedRate = double(droppedCount - lastDroppedCount) / statsElapsed;
                lastCaptureCount = captureCount;
                lastDroppedCount = droppedCount;
            }
            stats.SetSrcFps(float(captureRate));
            stats.SetConsumedFps(float(consumedRate));
            stats.SetDroppedFps(float(droppedRate));
            stats.SetOutFps(float(double(presents) / statsElapsed));
            stats.SetGenFps(float(double(generated) / statsElapsed));
            stats.SetRepeatFps(float(double(repeated) / statsElapsed));
            if (wgcStats)
                stats.SetCaptureQueueDepth(float(wgcStats->PendingCount()));
            else
                stats.SetCaptureQueueDepth(0.0f);
            sourceFrames = 0;
            presents = 0;
            generated = 0;
            repeated = 0;
            lastStatUpdate = statsNow;
            if (TargetClosed()) {
                LOGI("target closed; present loop exits (UI thread will finalize)");
                break;   // never Stop() from this thread: it would join itself
            }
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
}

} // namespace fs
