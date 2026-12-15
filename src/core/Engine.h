// FlowScale — engine orchestration: capture -> framegen -> timestamped playout queue -> present.
//
// Thread rules (docs/ARCHITECTURE.md):
//   * the present thread owns the D3D11 immediate context and every pass;
//   * the UI thread only mutates an atomic settings snapshot and start/stop flags;
//   * WGC delivers surfaces on threadpool threads — we only store refs there.
#pragma once
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>
#include "capture/ICapture.h"
#include "core/Settings.h"
#include "core/Stats.h"
#include "framegen/FrameGen.h"
#include "gfx/Device.h"
#include "gfx/Hud.h"
#include "gfx/Presenter.h"

namespace fs {

struct TargetWindow {
    HWND        hwnd = nullptr;
    std::wstring title;
    std::wstring exe;
};

class Engine {
public:
    static Engine& I();

    bool Start(HWND target, const Settings& s);
    void Stop();
    bool Running() const { return running_.load(std::memory_order_relaxed); }

    // UI thread: swap the settings snapshot; picked up by the render thread.
    void ApplySettings(const Settings& s);
    Settings CurrentSettings() const;

    // Validate and describe a foreground window for automatic capture tracking.
    static std::optional<TargetWindow> DescribeTarget(HWND hwnd);

    bool TargetClosed() const;

    Stats stats;

private:
    Engine() = default;
    void PresentLoop(std::stop_token st);
    bool EnsureFrameGen(const Settings& s);     // lazy (re)init at capture size

    Device            dev_;
    std::unique_ptr<ICapture> capture_;
    Presenter         presenter_;
    Hud               hud_;
    FrameGen          frameGen_;
    bool              frameGenInitFailed_ = false; // retry only after mode change or next session

    CPtr<ID3D11ShaderResourceView> realView_;
    CPtr<ID3D11Texture2D> realTex_;   // latest captured frame at source size (BGRA)
    uint32_t capW_ = 0, capH_ = 0;

    std::jthread      presentThread_;
    std::atomic<bool> running_{ false };
    uint64_t activationCount_ = 0;
    uint64_t currentActivationId_ = 0;
    mutable std::mutex settingsMtx_;
    Settings          settings_;
};

} // namespace fs
