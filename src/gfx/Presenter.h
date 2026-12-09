// FlowScale — borderless fullscreen presenter with waitable-swapchain pacing.
//
// The presenter owns a WS_POPUP topmost window covering the monitor that contains
// the target window, and a flip-model swapchain with up to 3 buffers / 2 queued
// frames when the waitable-object interface is available. The
// present thread calls WaitTick() every display period — that wait is the pacing
// source for the whole engine.
#pragma once
#include "gfx/Device.h"
#include "gfx/Hud.h"
#include "core/Stats.h"
#include "util/Common.h"

namespace fs {

class Presenter {
public:
    ~Presenter();

    // Creates the window + swapchain on `monitor` at desktop resolution.
    bool Init(Device& dev, HMONITOR monitor, bool tryHdr);
    void Shutdown();

    // Blocks until the swapchain allows the next present; returns tick time (Timer::Now()).
    double WaitTick();
    // Optional additional frame cap (seconds between frames); returns actual wait time.
    double WaitTick(double minInterval);

    // Copies `frame` to the backbuffer, draws the HUD if wired, and presents.
    void SetHud(Hud* hud) { hud_ = hud; }
    // Returns true only when DXGI accepted the submission (SUCCEEDED HRESULT).
    bool Present(ID3D11Texture2D* frame, bool vsync, const HudState* hudState = nullptr);
    UINT OutputQueueTarget() const { return outputQueueTarget_; }
    bool TearingSupported() const { return tearingSupported_; }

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
    bool     hdr_ = false;
    bool     tearingSupported_ = false;
    bool     tearingFallbackLogged_ = false;
    UINT     outputQueueTarget_ = 1;
    Hud*     hud_ = nullptr;

    bool CreateBlitResources();
    bool EnsureSourceView(ID3D11Texture2D* frame);

    CPtr<IDXGISwapChain1>        swap_;
    CPtr<IDXGISwapChain2>        swap2_;      // waitable + frame latency control
    HANDLE                       waitable_ = nullptr;
    CPtr<ID3D11Texture2D>        backbuf_;
    CPtr<ID3D11RenderTargetView> backbufRtv_;
    CPtr<ID3D11Texture2D>        cachedSource_;
    CPtr<ID3D11ShaderResourceView> sourceSrv_;
    CPtr<ID3D11VertexShader>     blitVs_;
    CPtr<ID3D11PixelShader>      blitPs_;
    CPtr<ID3D11SamplerState>     blitSampler_;
};

} // namespace fs
