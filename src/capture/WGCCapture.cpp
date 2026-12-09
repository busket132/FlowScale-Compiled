// FlowScale — Windows.Graphics.Capture backend (per-window capture, Win10 1903+).
//
// FRAME-OWNERSHIP NOTE: the frame pool is free-threaded, so FrameArrived fires on
// an OS threadpool thread. The app is initialized as an MTA (see main.cpp), which
// makes the projected WinRT objects free-threaded too, so the pending frame is
// simply stored as a refcounted copy and consumed on the present thread.
#include "capture/WGCCapture.h"
#include "util/Log.h"
#include "util/Timer.h"
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <inspectable.h>
// The native interop headers declare classic COM interfaces inside the GLOBAL
// ::Windows namespace. Include them AFTER the C++/WinRT headers and NEVER add
// "using namespace winrt;" in this file: it would make the name 'Windows'
// ambiguous between ::Windows and winrt::Windows (MSVC C2872). Projected types
// below are reached through the namespace aliases + using-declarations instead.
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <dxgi1_2.h>
#include <roapi.h>                      // RoGetActivationFactory
#include <wrl/wrappers/corewrappers.h>  // Microsoft::WRL::Wrappers::HStringReference

namespace fs {

namespace wgc  = winrt::Windows::Graphics::Capture;
namespace wgdx = winrt::Windows::Graphics::DirectX;
namespace wgdd = winrt::Windows::Graphics::DirectX::Direct3D11;

// Using-declarations (NOT directives): import individual names without dragging
// the whole winrt::Windows namespace next to the native ::Windows namespace.
using wgc::Direct3D11CaptureFrame;
using wgc::Direct3D11CaptureFramePool;
using wgc::GraphicsCaptureItem;
using wgdx::DirectXPixelFormat;

namespace {

// MinUpdateInterval is exposed by IGraphicsCaptureSession5 starting with
// Windows 11 24H2. Declare the small ABI surface locally so the project can
// still build with older Windows SDKs; QueryInterface keeps the runtime path
// optional on older Windows versions.
struct WgcAbiTimeSpan {
    INT64 Duration;
};

MIDL_INTERFACE("67C0EA62-1F85-5061-925A-239BE0AC09CB")
IGraphicsCaptureSessionRateControl : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_MinUpdateInterval(WgcAbiTimeSpan* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_MinUpdateInterval(WgcAbiTimeSpan value) = 0;
};

// Cursor control is available from Windows 10 version 2004. Query it at
// runtime so older supported WGC systems continue to work without the option.
MIDL_INTERFACE("2C39AE40-7D2E-5044-804E-8B6799D4CF9E")
IGraphicsCaptureSessionCursorControl : public IInspectable {
    virtual HRESULT STDMETHODCALLTYPE get_IsCursorCaptureEnabled(BYTE* value) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsCursorCaptureEnabled(BYTE value) = 0;
};

void DisableCursorCapture(const wgc::GraphicsCaptureSession& session) {
    CPtr<IGraphicsCaptureSessionCursorControl> cursorControl;
    const HRESULT queryHr = winrt::get_unknown(session)->QueryInterface(
        IID_PPV_ARGS(cursorControl.GetAddressOf()));
    if (queryHr == E_NOINTERFACE) {
        LOGI("WGC cursor capture control unavailable; keeping the OS default");
        return;
    }
    if (FAILED(queryHr)) {
        LOGW("WGC cursor capture query failed: 0x%08lX", (unsigned long)queryHr);
        return;
    }

    const HRESULT setHr = cursorControl->put_IsCursorCaptureEnabled(BYTE{ 0 });
    if (FAILED(setHr)) {
        LOGW("WGC cursor capture disable failed: 0x%08lX", (unsigned long)setHr);
    } else {
        LOGI("WGC cursor capture disabled");
    }
}

double TargetMonitorRefreshRate(HWND hwnd) {
    const HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    MONITORINFOEXW monitorInfo{};
    monitorInfo.cbSize = sizeof(monitorInfo);
    if (!GetMonitorInfoW(monitor, &monitorInfo)) return 60.0;

    DEVMODEW displayMode{};
    displayMode.dmSize = sizeof(displayMode);
    if (EnumDisplaySettingsW(monitorInfo.szDevice, ENUM_CURRENT_SETTINGS, &displayMode) &&
        displayMode.dmDisplayFrequency >= 24 && displayMode.dmDisplayFrequency <= 1000) {
        return static_cast<double>(displayMode.dmDisplayFrequency);
    }
    return 60.0;
}

void LimitCaptureRateToMonitor(const wgc::GraphicsCaptureSession& session, HWND hwnd) {
    CPtr<IGraphicsCaptureSessionRateControl> rateControl;
    const HRESULT queryHr = winrt::get_unknown(session)->QueryInterface(
        IID_PPV_ARGS(rateControl.GetAddressOf()));
    if (queryHr == E_NOINTERFACE) {
        LOGI("WGC MinUpdateInterval unavailable; keeping the OS default");
        return;
    }
    if (FAILED(queryHr)) {
        LOGW("WGC MinUpdateInterval query failed: 0x%08lX", (unsigned long)queryHr);
        return;
    }

    // Keep a small headroom over the monitor refresh. MinUpdateInterval is a
    // minimum spacing, not a phase-locked display clock; matching it exactly to
    // 60 Hz can make WGC underdeliver when capture/compositor scheduling jitters.
    // The headroom still prevents copying every uncapped game frame only to
    // discard most of them later in the playout queue.
    const double refreshRateHz = TargetMonitorRefreshRate(hwnd);
    constexpr double kCaptureHeadroom = 1.10;
    const double captureLimitHz = refreshRateHz * kCaptureHeadroom;
    const double minIntervalMs = 1000.0 / captureLimitHz;
    const INT64 interval100ns = static_cast<INT64>(10'000'000.0 / captureLimitHz + 0.5);
    const HRESULT setHr = rateControl->put_MinUpdateInterval(WgcAbiTimeSpan{ interval100ns });
    if (FAILED(setHr)) {
        LOGW("WGC MinUpdateInterval(%.3f ms) failed: 0x%08lX",
             minIntervalMs, (unsigned long)setHr);
    } else {
        LOGI("WGC capture limited to %.2f Hz (monitor %.2f Hz, %.3f ms minimum interval)",
             captureLimitHz, refreshRateHz, minIntervalMs);
    }
}

} // namespace

// ---- WinRT <-> D3D interop helpers (documented COM interfaces, header-only) ----
// NOTE: windows.graphics.capture.interop.h is WIDL-generated and declares the
// interface at GLOBAL scope (no Windows::Graphics::Capture namespace), while
// windows.graphics.directx.direct3d11.interop.h uses the namespace form.
using CaptureItemInterop = ::IGraphicsCaptureItemInterop;

static CaptureItemInterop* CaptureInterop() {
    static CPtr<CaptureItemInterop> interop = [] {
        CPtr<CaptureItemInterop> p;
        // No HRESULT check on purpose: if this fails (no COM apartment, ancient OS)
        // p stays null and WgcAvailable() reports false, falling back to DDA.
        RoGetActivationFactory(
            Microsoft::WRL::Wrappers::HStringReference(
                L"Windows.Graphics.Capture.GraphicsCaptureItem").Get(),
            IID_PPV_ARGS(p.GetAddressOf()));
        return p;
    }();
    return interop.Get();
}

static wgdd::IDirect3DDevice MakeDirect3DDevice(ID3D11Device* dev) {
    // Do not cache this globally: Engine recreates its D3D11 device when the
    // session stops or the user selects another GPU. A cached WinRT wrapper
    // would keep WGC attached to the previous adapter and cause cross-device
    // copies / stale device references on the next run.
    CPtr<IDXGIDevice> dxgi;
    ThrowIfFailed(dev->QueryInterface(IID_PPV_ARGS(dxgi.GetAddressOf())), "QI dxgidevice");
    winrt::com_ptr<::IInspectable> inspectable;
    ThrowIfFailed(CreateDirect3D11DeviceFromDXGIDevice(dxgi.Get(), inspectable.put()),
                  "CreateDirect3D11DeviceFromDXGIDevice");
    return inspectable.as<wgdd::IDirect3DDevice>();
}

bool WgcAvailable() {
    try {
        return CaptureInterop() != nullptr;
    } catch (...) { return false; }
}

bool WGCCapture::Start(Device& dev, HWND hwnd) {
    try {
        framesArrived_.store(0, std::memory_order_relaxed);
        framesDropped_.store(0, std::memory_order_relaxed);
        ctx_ = dev.Ctx();
        item_ = nullptr;
        auto* interop = CaptureInterop();
        if (!interop) { LOGE("WGC: interop factory unavailable"); return false; }
        // REFIID overload: winrt::put_abi returns void**, which IID_PPV_ARGS rejects.
        winrt::check_hresult(interop->CreateForWindow(hwnd, winrt::guid_of<GraphicsCaptureItem>(),
                                                      winrt::put_abi(item_)));
        if (!item_) { LOGE("WGC: CreateForWindow failed"); return false; }

        auto size = item_.Size();
        width_ = uint32_t(size.Width); height_ = uint32_t(size.Height);

        // Free-threaded pool: FrameArrived fires on a threadpool thread.
        pool_ = Direct3D11CaptureFramePool::CreateFreeThreaded(MakeDirect3DDevice(dev.Dev()),
                                                               DirectXPixelFormat::B8G8R8A8UIntNormalized,
                                                               3, size);
        // TypedEventHandler<FramePool, IInspectable> — the handler must accept both args.
        arrived_ = pool_.FrameArrived(winrt::auto_revoke, [this](auto&& sender, auto&&) {
            auto enqueueFrame = [this](const Direct3D11CaptureFrame& frame) {
                if (!frame) return;
                framesArrived_.fetch_add(1, std::memory_order_relaxed);
                const auto qpcTime = frame.SystemRelativeTime().count();
                const double timestamp = qpcTime > 0
                    ? static_cast<double>(qpcTime) / 10'000'000.0 : Timer::Now();

                std::lock_guard<std::mutex> g(pendingMtx_);
                // Bounded FIFO: preserve short-term temporal continuity, but
                // discard the oldest stale frame rather than allowing latency
                // to grow without bound. Pool size is 3, queue capacity is 2.
                if (pendingFrames_.size() >= kPendingCapacity) {
                    pendingFrames_.pop_front();
                    framesDropped_.fetch_add(1, std::memory_order_relaxed);
                }
                pendingFrames_.push_back(PendingFrame{ frame, timestamp });
            };

            enqueueFrame(sender.TryGetNextFrame());
            while (auto newer = sender.TryGetNextFrame()) enqueueFrame(newer);
        });

        closedRevoker_ = item_.Closed(winrt::auto_revoke, [this](auto&&, auto&&) {
            closed_.store(true, std::memory_order_relaxed);
        });

        // The session (pool.CreateCaptureSession(item)) owns capture start/stop:
        // Direct3D11CaptureFramePool itself has neither StartCapture nor StopCapture.
        session_ = pool_.CreateCaptureSession(item_);
        DisableCursorCapture(session_);
        LimitCaptureRateToMonitor(session_, hwnd);

        // Keep the pool resized to the window while content size changes.
        auto contentSize = item_.Size();
        if (contentSize.Width != int(width_) || contentSize.Height != int(height_))
            RecreateFramePool(dev, contentSize);

        session_.StartCapture();
        LOGI("WGC capturing %ls (%ux%u)", item_.DisplayName().c_str(), width_, height_);
        return true;
    } catch (const winrt::hresult_error& e) {
        LOGE("WGC start failed: %ls", e.message().c_str());
        return false;
    }
}

void WGCCapture::RecreateFramePool(Device& dev, const winrt::Windows::Graphics::SizeInt32& size) {
    pool_.Recreate(MakeDirect3DDevice(dev.Dev()), DirectXPixelFormat::B8G8R8A8UIntNormalized, 3, size);
    width_ = uint32_t(size.Width); height_ = uint32_t(size.Height);
    LOGI("WGC frame pool recreated at %ux%u", width_, height_);
}

bool WGCCapture::CopyPendingSurface(ID3D11Texture2D* destination, double* arrivalTimeOut) {
    if (!destination || !ctx_) return false;

    Direct3D11CaptureFrame frame{ nullptr };
    double captureTime = 0.0;
    {
        std::lock_guard<std::mutex> g(pendingMtx_);
        if (pendingFrames_.empty()) return false;

        // The engine is a real-time consumer: processing an old queued frame
        // after a newer one has arrived only adds latency. Keep the newest
        // surface and account for every superseded frame.
        const std::size_t stale = pendingFrames_.size() - 1;
        if (stale)
            framesDropped_.fetch_add(static_cast<uint64_t>(stale), std::memory_order_relaxed);

        frame = pendingFrames_.back().frame;
        captureTime = pendingFrames_.back().time;
        pendingFrames_.clear();
    }
    if (!frame) return false;

    // Keep `frame` alive until CopyResource has been submitted. Releasing a WGC
    // frame returns its surface to the frame pool; extracting a texture COM
    // pointer alone does not stop that pool from recycling the underlying frame.
    auto access = frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
    CPtr<ID3D11Texture2D> source;
    ThrowIfFailed(access->GetInterface(IID_PPV_ARGS(source.GetAddressOf())),
                  "GetInterface(capture surface)");

    D3D11_TEXTURE2D_DESC srcDesc{}, dstDesc{};
    source->GetDesc(&srcDesc);
    destination->GetDesc(&dstDesc);
    if (srcDesc.Width != dstDesc.Width || srcDesc.Height != dstDesc.Height ||
        srcDesc.Format != dstDesc.Format) {
        LOGE("WGC surface mismatch: source %ux%u format %u, destination %ux%u format %u",
             srcDesc.Width, srcDesc.Height, unsigned(srcDesc.Format),
             dstDesc.Width, dstDesc.Height, unsigned(dstDesc.Format));
        return false;
    }

    ctx_->CopyResource(destination, source.Get());
    if (arrivalTimeOut) *arrivalTimeOut = captureTime;
    return true;
}

void WGCCapture::Stop() {
    if (arrived_) arrived_.revoke();
    if (closedRevoker_) closedRevoker_.revoke();
    // Closing the session stops frame delivery; then drop the pool and item.
    if (session_) { try { session_.Close(); } catch (...) {} session_ = nullptr; }
    pool_ = nullptr;
    item_ = nullptr;
    ctx_.Reset();
    std::lock_guard<std::mutex> g(pendingMtx_);
    pendingFrames_.clear();
}

std::unique_ptr<ICapture> CreateCapture(Device& dev, HWND hwnd) {
    UNREFERENCED_PARAMETER(dev);
    wchar_t cls[64];
    GetClassNameW(hwnd, cls, 64);
    const bool isDesktop = _wcsicmp(cls, L"Progman") == 0 || _wcsicmp(cls, L"WorkerW") == 0;
    if (!isDesktop && WgcAvailable()) return std::make_unique<WGCCapture>();
    return nullptr;    // Engine falls back to DDA for desktop/monitor targets
}

} // namespace fs
