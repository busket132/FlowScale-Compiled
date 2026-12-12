#include "gfx/Presenter.h"
#include "util/Log.h"
#include "util/Timer.h"
#include <dxgi1_5.h>
#include <dwmapi.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <vector>

#pragma comment(lib, "dwmapi.lib")

namespace fs {

static const wchar_t* kPresenterClass = L"FlowScalePresenterWnd";

// EnumDisplaySettings reports an integer refresh rate on many drivers (for
// example 59 instead of 59.94). QueryDisplayConfig exposes the active target
// timing as a rational number, which is the better clock for pacing decisions.
static double QueryPreciseRefreshRate(const wchar_t* gdiDeviceName, double fallback) {
    if (!gdiDeviceName || !*gdiDeviceName) return fallback;

    UINT32 pathCount = 0, modeCount = 0;
    LONG status = GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &pathCount, &modeCount);
    if (status != ERROR_SUCCESS || pathCount == 0) return fallback;

    std::vector<DISPLAYCONFIG_PATH_INFO> paths(pathCount);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(modeCount);
    status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &pathCount, paths.data(),
                                &modeCount, modes.empty() ? nullptr : modes.data(), nullptr);
    if (status != ERROR_SUCCESS) return fallback;

    for (UINT32 i = 0; i < pathCount; ++i) {
        const auto& path = paths[i];
        if (!(path.flags & DISPLAYCONFIG_PATH_ACTIVE)) continue;

        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        source.header.size = sizeof(source);
        source.header.adapterId = path.sourceInfo.adapterId;
        source.header.id = path.sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS) continue;
        if (_wcsicmp(source.viewGdiDeviceName, gdiDeviceName) != 0) continue;

        const auto rate = path.targetInfo.refreshRate;
        if (rate.Numerator == 0 || rate.Denominator == 0) continue;
        const double hz = static_cast<double>(rate.Numerator) /
                          static_cast<double>(rate.Denominator);
        if (std::isfinite(hz) && hz >= 10.0 && hz <= 1000.0) return hz;
    }
    return fallback;
}

Presenter::~Presenter() { Shutdown(); }

LRESULT CALLBACK Presenter::WndProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_NCHITTEST:          return HTTRANSPARENT; // pass input through to the captured app
    case WM_SETCURSOR:
        // The presenter covers the game window. Keep the desktop cursor from
        // being drawn over its frame even when the game hides its own cursor.
        SetCursor(nullptr);
        return TRUE;
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE) ShowWindow(h, SW_MINIMIZE);
        return 0;
    case WM_DESTROY:            return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

bool Presenter::Init(Device& dev, HMONITOR monitor, bool tryHdr) {
    dev_ = &dev;

    static bool classRegistered = false;
    if (!classRegistered) {
        WNDCLASSEXW wc{ sizeof(wc) };
        wc.lpfnWndProc = WndProc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.hCursor = nullptr;
        wc.lpszClassName = kPresenterClass;
        if (!RegisterClassExW(&wc)) { LOGE("RegisterClassEx failed"); return false; }
        classRegistered = true;
    }

    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(monitor, &mi)) { LOGE("GetMonitorInfo failed"); return false; }
    const LONG mx = mi.rcMonitor.left, my = mi.rcMonitor.top;
    width_  = static_cast<uint32_t>(mi.rcMonitor.right - mx);
    height_ = static_cast<uint32_t>(mi.rcMonitor.bottom - my);

    // Query the active mode of the actual target monitor, not the primary
    // display. Prefer QueryDisplayConfig's rational timing (e.g. 60000/1001)
    // over DEVMODE's integer dmDisplayFrequency.
    DEVMODEW displayMode{};
    displayMode.dmSize = sizeof(displayMode);
    double refreshFallback = 60.0;
    if (EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &displayMode) &&
        displayMode.dmDisplayFrequency >= 24 && displayMode.dmDisplayFrequency <= 1000) {
        refreshFallback = static_cast<double>(displayMode.dmDisplayFrequency);
    } else {
        LOGW("Could not query integer target monitor refresh rate; assuming 60 Hz");
    }
    refreshRateHz_ = QueryPreciseRefreshRate(mi.szDevice, refreshFallback);

    hwnd_ = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE |
                                WS_EX_LAYERED | WS_EX_TRANSPARENT,
                            kPresenterClass, L"FlowScale", WS_POPUP,
                            mx, my, static_cast<int>(width_), static_cast<int>(height_),
                            nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    if (!hwnd_) { LOGE("Create presenter window failed"); return false; }
    if (!SetLayeredWindowAttributes(hwnd_, 0, 255, LWA_ALPHA)) {
        LOGE("SetLayeredWindowAttributes for click-through presenter failed");
        Shutdown();
        return false;
    }

    if (!CreateSwapchain(tryHdr)) { Shutdown(); return false; }

    ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
    SetWindowPos(hwnd_, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    LOGI("Presenter %ux%u on monitor %p (%.2f Hz, HDR=%d, DXGI queue target=%u)",
         width_, height_, (void*)monitor, refreshRateHz_, hdr_, outputQueueTarget_);
    return true;
}

bool Presenter::CreateSwapchain(bool tryHdr) {
    // DXGI only permits ALLOW_TEARING when both the factory reports support
    // and the swapchain was created with DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.
    tearingSupported_ = false;
    CPtr<IDXGIFactory5> factory5;
    if (dev_->Factory() &&
        SUCCEEDED(dev_->Factory()->QueryInterface(IID_PPV_ARGS(factory5.GetAddressOf())))) {
        BOOL allowTearing = FALSE;
        const HRESULT featureHr = factory5->CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTearing, sizeof(allowTearing));
        tearingSupported_ = SUCCEEDED(featureHr) && allowTearing != FALSE;
    }
    LOGI("DXGI_PRESENT_ALLOW_TEARING capability: %s",
         tearingSupported_ ? "available" : "unavailable (VSync fallback)");

    DXGI_SWAP_CHAIN_DESC1 d{};
    d.Width = width_; d.Height = height_;
    // FrameGen writes RGBA8 output. Matching the SDR swapchain format lets
    // generated frames take the direct CopyResource path instead of a
    // full-screen format-conversion blit on every generated frame.
    d.Format = tryHdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    // Three flip buffers support flip-model presentation. The waitable object
    // and maximum latency below keep only one frame queued for display.
    d.BufferCount = 3;
    d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    d.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT |
              (tearingSupported_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u);

    CPtr<IDXGIFactory2> f = dev_->Factory();
    HRESULT hr = f->CreateSwapChainForHwnd(dev_->Dev(), hwnd_, &d, nullptr, nullptr, swap_.GetAddressOf());
    if (FAILED(hr) && tearingSupported_) {
        // Some older/quirky driver stacks advertise tearing support but reject
        // the flag on swapchain creation. Retry a normal flip chain so the app
        // still starts; VRR mode will then fall back to VSync.
        LOGW("Swapchain creation with ALLOW_TEARING failed (0x%08lX); retrying without VRR flag",
             (unsigned long)hr);
        tearingSupported_ = false;
        d.Flags &= ~DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        swap_.Reset();
        hr = f->CreateSwapChainForHwnd(dev_->Dev(), hwnd_, &d, nullptr, nullptr, swap_.GetAddressOf());
    }
    if (FAILED(hr)) { LOGE("CreateSwapChainForHwnd failed 0x%08lX", (unsigned long)hr); return false; }

    ThrowIfFailed(f->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER), "MakeWindowAssociation");

    hdr_ = false;
    if (tryHdr) {
        // Accept the float16 swapchain only when the display advertises advanced color.
        CPtr<IDXGISwapChain3> s3;
        if (SUCCEEDED(swap_.As(&s3))) {
            UINT n = 0;
            if (SUCCEEDED(s3->CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, &n))
                && (n & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT)) {
                ThrowIfFailed(s3->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020), "SetColorSpace1");
                hdr_ = true;
            }
        }
        if (!hdr_) LOGW("HDR requested but display/driver declined; running SDR float16 path");
    }

    // Keep at most one frame in flight. A deeper queue hides short stalls but
    // converts them into extra display latency and stale frames.
    outputQueueTarget_ = 1;
    if (SUCCEEDED(swap_.As(&swap2_))) {
        const HRESULT latencyHr = swap2_->SetMaximumFrameLatency(1);
        if (FAILED(latencyHr))
            LOGW("SetMaximumFrameLatency(1) failed: 0x%08lX", (unsigned long)latencyHr);

        waitable_ = swap2_->GetFrameLatencyWaitableObject();
        if (!waitable_) {
            LOGW("DXGI frame-latency waitable object unavailable; presentation slot will not be gated");
        } else {
            LOGI("DXGI frame-latency waitable enabled (maximum in-flight frames: 1)");
        }
    } else {
        LOGW("IDXGISwapChain2 unavailable; frame-latency waitable object disabled");
    }

    ThrowIfFailed(swap_->GetBuffer(0, IID_PPV_ARGS(backbuf_.ReleaseAndGetAddressOf())), "GetBuffer");
    ThrowIfFailed(dev_->Dev()->CreateRenderTargetView(backbuf_.Get(), nullptr,
                                                       backbufRtv_.GetAddressOf()),
                   "Create presenter RTV");
    if (!CreateBlitResources()) return false;
    return true;
}

bool Presenter::CreateBlitResources() {
    // Minimal output fit: one fullscreen triangle and a linear-clamp sample.
    // This replaces the old CAS/RCAS/Lanczos scaler chain; frame generation
    // remains independent of any spatial upscaler.
    static constexpr char kVs[] = R"(
        struct VOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
        VOut VSMain(uint id : SV_VertexID) {
            float2 p = float2((id << 1) & 2, id & 2);
            VOut o;
            o.pos = float4(p * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
            o.uv = p;
            return o;
        }
    )";
    static constexpr char kPs[] = R"(
        Texture2D<float4> image : register(t0);
        SamplerState linearClamp : register(s0);
        float4 PSMain(float4 pos : SV_POSITION, float2 uv : TEXCOORD0) : SV_TARGET {
            return image.Sample(linearClamp, uv);
        }
    )";

    CPtr<ID3DBlob> vsCode, psCode, errors;
    HRESULT hr = D3DCompile(kVs, sizeof(kVs) - 1, "FlowScaleBlitVS", nullptr, nullptr,
                            "VSMain", "vs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                            vsCode.GetAddressOf(), errors.ReleaseAndGetAddressOf());
    if (FAILED(hr)) {
        LOGE("Presenter vertex shader compile failed: %s", errors ?
             static_cast<const char*>(errors->GetBufferPointer()) : "unknown error");
        return false;
    }

    hr = D3DCompile(kPs, sizeof(kPs) - 1, "FlowScaleBlitPS", nullptr, nullptr,
                    "PSMain", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                    psCode.GetAddressOf(), errors.ReleaseAndGetAddressOf());
    if (FAILED(hr)) {
        LOGE("Presenter pixel shader compile failed: %s", errors ?
             static_cast<const char*>(errors->GetBufferPointer()) : "unknown error");
        return false;
    }

    hr = dev_->Dev()->CreateVertexShader(vsCode->GetBufferPointer(), vsCode->GetBufferSize(),
                                         nullptr, blitVs_.GetAddressOf());
    if (FAILED(hr)) { LOGE("Create presenter VS failed 0x%08lX", (unsigned long)hr); return false; }
    hr = dev_->Dev()->CreatePixelShader(psCode->GetBufferPointer(), psCode->GetBufferSize(),
                                        nullptr, blitPs_.GetAddressOf());
    if (FAILED(hr)) { LOGE("Create presenter PS failed 0x%08lX", (unsigned long)hr); return false; }

    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    hr = dev_->Dev()->CreateSamplerState(&sd, blitSampler_.GetAddressOf());
    if (FAILED(hr)) { LOGE("Create presenter sampler failed 0x%08lX", (unsigned long)hr); return false; }
    return true;
}

ID3D11ShaderResourceView* Presenter::EnsureSourceView(ID3D11Texture2D* frame) {
    if (!frame) return nullptr;

    for (auto& entry : sourceViewCache_) {
        if (entry.texture.Get() == frame && entry.view) return entry.view.Get();
    }

    D3D11_TEXTURE2D_DESC td{};
    frame->GetDesc(&td);
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D.MostDetailedMip = 0;
    sd.Texture2D.MipLevels = td.MipLevels;

    auto& entry = sourceViewCache_[sourceViewNext_++ % sourceViewCache_.size()];
    entry.view.Reset();
    entry.texture.Reset();

    const HRESULT hr = dev_->Dev()->CreateShaderResourceView(frame, &sd,
                                                              entry.view.GetAddressOf());
    if (FAILED(hr)) {
        LOGE("Create presenter source SRV failed 0x%08lX", (unsigned long)hr);
        return nullptr;
    }
    entry.texture = frame;
    return entry.view.Get();
}

void Presenter::SetFrameLatencyLimit(UINT maxLatency) {
    maxLatency = std::clamp(maxLatency, 1u, 16u);
    if (!swap2_ || outputQueueTarget_ == maxLatency) return;

    const HRESULT hr = swap2_->SetMaximumFrameLatency(maxLatency);
    if (FAILED(hr)) {
        LOGW("SetMaximumFrameLatency(%u) failed: 0x%08lX",
             maxLatency, (unsigned long)hr);
        return;
    }
    outputQueueTarget_ = maxLatency;
    LOGI("DXGI maximum frame latency set to %u", maxLatency);
}

bool Presenter::TryAcquireFrameSlot() {
    if (frameSlotReserved_) return true;
    if (!waitable_) return true;

    const DWORD result = WaitForSingleObject(waitable_, 0);
    if (result == WAIT_OBJECT_0) {
        frameSlotReserved_ = true;
        return true;
    }
    if (result == WAIT_FAILED) {
        if (!waitableErrorLogged_) {
            LOGW("Waiting for DXGI frame slot failed: %lu; disabling waitable pacing",
                 GetLastError());
            waitableErrorLogged_ = true;
        }
        CloseHandle(waitable_);
        waitable_ = nullptr;
        return true;
    }
    return false;
}

double Presenter::WaitTick() { return WaitTick(0.0); }

double Presenter::WaitTick(double minInterval) {
    const double t0 = Timer::Now();
    if (waitable_) {
        // Waitable flip-model chain: block until the bounded output queue has room.
        WaitForSingleObject(waitable_, 100);
    }
    if (minInterval > 0.0) {
        const double target = t0 + minInterval;
        double spin = Timer::Now();
        while (spin < target) { Sleep(1); spin = Timer::Now(); }
    }
    return Timer::Now();
}

bool Presenter::Present(ID3D11Texture2D* frame, bool vsync, bool allowTearing,
                         const HudState* hudState) {
    if (!swap_ || !frame || !dev_) return false;
    ID3D11DeviceContext* ctx = dev_->Ctx();

    D3D11_TEXTURE2D_DESC srcDesc{};
    frame->GetDesc(&srcDesc);
    D3D11_TEXTURE2D_DESC dstDesc{};
    backbuf_->GetDesc(&dstDesc);

    // Fast path: exact-size, same-format output needs no sampling or scaling.
    if (srcDesc.Width == dstDesc.Width && srcDesc.Height == dstDesc.Height &&
        srcDesc.Format == dstDesc.Format) {
        ctx->CopyResource(backbuf_.Get(), frame);
    } else {
        // Fit the captured window proportionally into the output monitor.
        // Bilinear sampling is intentionally the only spatial resampling mode.
        ID3D11ShaderResourceView* sourceView = EnsureSourceView(frame);
        if (!sourceView) return false;

        const float sx = float(width_) / float(std::max(1u, srcDesc.Width));
        const float sy = float(height_) / float(std::max(1u, srcDesc.Height));
        const float scale = std::min(sx, sy);
        const float fitW = float(srcDesc.Width) * scale;
        const float fitH = float(srcDesc.Height) * scale;
        D3D11_VIEWPORT vp{};
        vp.TopLeftX = (float(width_) - fitW) * 0.5f;
        vp.TopLeftY = (float(height_) - fitH) * 0.5f;
        vp.Width = fitW;
        vp.Height = fitH;
        vp.MinDepth = 0.0f;
        vp.MaxDepth = 1.0f;

        const float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        ctx->OMSetRenderTargets(1, backbufRtv_.GetAddressOf(), nullptr);
        ctx->ClearRenderTargetView(backbufRtv_.Get(), black);
        ctx->RSSetViewports(1, &vp);
        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(blitVs_.Get(), nullptr, 0);
        ctx->PSSetShader(blitPs_.Get(), nullptr, 0);
        ctx->PSSetShaderResources(0, 1, &sourceView);
        ctx->PSSetSamplers(0, 1, blitSampler_.GetAddressOf());
        ctx->Draw(3, 0);

        ID3D11ShaderResourceView* nullSrv = nullptr;
        ctx->PSSetShaderResources(0, 1, &nullSrv);
        ctx->OMSetRenderTargets(0, nullptr, nullptr);
    }

    // HUD Drawing BEFORE Present (but after main render)
    // This allows GPU to process while CPU waits for Present
    if (hud_ && hudState) hud_->Draw(backbuf_.Get(), *hudState);

    // NOTE: Do NOT flush here! Flush blocks CPU waiting for GPU.
    // Let D3D11 manage the command queue internally.
    // ctx->Flush();  ← REMOVED: was causing CPU stalls

    const UINT syncInterval = vsync ? 1u : 0u;
    const UINT presentFlags = (!vsync && allowTearing && tearingSupported_)
        ? DXGI_PRESENT_ALLOW_TEARING : 0u;

    // Match the selected presentation mode. Tearing is only valid for an
    // unsynchronized Present on a swap chain created with ALLOW_TEARING.
    HRESULT hr = swap_->Present(syncInterval, presentFlags);
    if (hr == DXGI_ERROR_INVALID_CALL && presentFlags != 0) {
        // Runtime/driver validation is the final authority. If a tearing Present
        // is rejected despite the feature query, permanently downgrade this
        // session to VSync rather than getting stuck in an invalid-call loop.
        if (!tearingFallbackLogged_) {
            LOGW("DXGI rejected ALLOW_TEARING at Present; disabling VRR-compatible path and retrying VSync");
            tearingFallbackLogged_ = true;
        }
        tearingSupported_ = false;
        hr = swap_->Present(1, 0);
    }
    if (FAILED(hr)) {
        frameSlotReserved_ = false;
        LOGE("Swapchain Present failed 0x%08lX", (unsigned long)hr);
        return false;
    }
    frameSlotReserved_ = false;
    return true;
}

void Presenter::Shutdown() {
    for (auto& entry : sourceViewCache_) {
        entry.view.Reset();
        entry.texture.Reset();
    }
    sourceViewNext_ = 0;
    backbufRtv_.Reset();
    blitVs_.Reset();
    blitPs_.Reset();
    blitSampler_.Reset();
    backbuf_.Reset();
    if (waitable_) { CloseHandle(waitable_); waitable_ = nullptr; }
    frameSlotReserved_ = false;
    swap2_.Reset();
    swap_.Reset();
    outputQueueTarget_ = 1;
    refreshRateHz_ = 60.0;
    tearingSupported_ = false;
    tearingFallbackLogged_ = false;
    waitableErrorLogged_ = false;
    if (hwnd_) { DestroyWindow(hwnd_); hwnd_ = nullptr; }
    dev_ = nullptr;
}

} // namespace fs
