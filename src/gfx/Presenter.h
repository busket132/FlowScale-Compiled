// FlowScale — borderless fullscreen presenter with waitable-swapchain pacing.
//
// The presenter owns a WS_POPUP topmost window covering the monitor that contains
// the target window, and a flip-model swapchain with a frame-latency waitable
// object. The engine polls capture independently and checks for a free present
// slot only when a timestamped output frame is due.
#pragma once
#include "gfx/Device.h"
#include "gfx/Hud.h"
#include "core/Stats.h"
#include "util/Common.h"
#include <array>

namespace fs {

class Presenter {
public:
    ~Presenter();

    // Creates the window + swapchain on `monitor` at desktop resolution.
    bool Init(Device& dev, HMONITOR monitor, bool tryHdr);
    void Shutdown();

    // Non-blocking test for a free flip-model presentation slot. When DXGI
    // waitable pacing is available, this reserves the signaled slot for Present.
    bool TryAcquireFrameSlot();
    bool HasWaitableSlot() const { return waitable_ != nullptr; }
    void SetFrameLatencyLimit(UINT maxLatency);
    // Legacy blocking helpers (kept for diagnostic/test builds).
    double WaitTick();
    // Optional additional frame cap (seconds between frames); returns actual wait time.
    double WaitTick(double minInterval);

    // Copies `frame` to the backbuffer, draws the HUD if wired, and presents.
    void SetHud(Hud* hud) { hud_ = hud; }
    // Returns true only when DXGI accepted the submission (SUCCEEDED HRESULT).
    bool Present(ID3D11Texture2D* frame, bool vsync, bool allowTearing,
                 const HudState* hudState = nullptr);
    UINT OutputQueueTarget() const { return outputQueueTarget_; }
    bool TearingSupported() const { return tearingSupported_; }
    double RefreshRateHz() const { return refreshRateHz_; }

    HWND      Hwnd()     const { return hwnd_; }
    uint32_t  Width()    const { return width_; }
    uint32_t  Height()   const { return height_; }
    bool      HdrActive()const { return hdr_; }

private:
    bool CreateSwapchain(bool tryHdr);
    static LRESULT CALLBACK WndProc(HWND, UINT, WPARAM, LPARAM);

    Device*  dev_ = nullptr;
    HWND     hwnd_ = nullptr;
    uint32_t width_ = 0, height_ = 0;
    double   refreshRateHz_ = 60.0;
    bool     hdr_ = false;
    bool     tearingSupported_ = false;
    bool     tearingFallbackLogged_ = false;
    bool     waitableErrorLogged_ = false;
    bool     frameSlotReserved_ = false;
    UINT     outputQueueTarget_ = 1;
    Hud*     hud_ = nullptr;

    bool CreateBlitResources();
    ID3D11ShaderResourceView* EnsureSourceView(ID3D11Texture2D* frame);
    struct SourceViewEntry {
        CPtr<ID3D11Texture2D> texture;
        CPtr<ID3D11ShaderResourceView> view;
    };

    CPtr<IDXGISwapChain1>        swap_;
    CPtr<IDXGISwapChain2>        swap2_;      // waitable + frame latency control
    HANDLE                       waitable_ = nullptr;
    CPtr<ID3D11Texture2D>        backbuf_;
    CPtr<ID3D11RenderTargetView> backbufRtv_;
    // Generated output alternates between a small fixed set of playout
    // textures. Cache their SRVs so we do not recreate a view every frame.
    std::array<SourceViewEntry, 12> sourceViewCache_{};
    size_t sourceViewNext_ = 0;
    CPtr<ID3D11VertexShader>     blitVs_;
    CPtr<ID3D11PixelShader>      blitPs_;
    CPtr<ID3D11SamplerState>     blitSampler_;
};

} // namespace fs
