#include "gfx/Hud.h"
#include "util/Log.h"
#include <d2d1_1.h>
#include <dwrite.h>
#include <wincodec.h>
#include <algorithm>

#pragma comment(lib, "d2d1.lib")
#pragma comment(lib, "dwrite.lib")

namespace fs {

bool Hud::Init(Device& dev, uint32_t width, uint32_t height, DXGI_FORMAT fmt) {
    dev_ = &dev; w_ = width; h_ = height;

    ThrowIfFailed(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED,
                                    factory_.GetAddressOf()), "D2D1CreateFactory");

    // D2D shares the D3D11 device via DXGI.
    CPtr<IDXGIDevice> dxgiDev;
    ThrowIfFailed(dev.Dev()->QueryInterface(IID_PPV_ARGS(dxgiDev.GetAddressOf())), "QI dxgidevice");
    ThrowIfFailed(factory_->CreateDevice(dxgiDev.Get(), d2dDev_.GetAddressOf()), "D2D CreateDevice");
    ThrowIfFailed(d2dDev_->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE,
                                               ctx_.GetAddressOf()), "D2D CreateDeviceContext");

    ThrowIfFailed(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                                      reinterpret_cast<IUnknown**>(dwrite_.GetAddressOf())),
                  "DWriteCreateFactory");

    const D2D1_SIZE_F size = { float(width), float(height) };
    ThrowIfFailed(dwrite_->CreateTextFormat(L"Segoe UI", nullptr,
                 DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL,
                 DWRITE_FONT_STRETCH_NORMAL, 26.0f, L"en-us", fmtBig_.GetAddressOf()), "TextFormat big");
    ThrowIfFailed(dwrite_->CreateTextFormat(L"Segoe UI", nullptr,
                 DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STYLE_NORMAL,
                 DWRITE_FONT_STRETCH_NORMAL, 14.0f, L"en-us", fmtSmall_.GetAddressOf()), "TextFormat small");
    ThrowIfFailed(dwrite_->CreateTextFormat(L"Segoe UI", nullptr,
                 DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL,
                 DWRITE_FONT_STRETCH_NORMAL, 12.0f, L"en-us", fmtTiny_.GetAddressOf()), "TextFormat tiny");

    ThrowIfFailed(ctx_->CreateSolidColorBrush(D2D1::ColorF(0xF2F2F2, 1.0f), brushWhite_.GetAddressOf()), "Brush");
    ThrowIfFailed(ctx_->CreateSolidColorBrush(D2D1::ColorF(0x4FC3F7, 1.0f), brushAccent_.GetAddressOf()), "Brush accent");
    ThrowIfFailed(ctx_->CreateSolidColorBrush(D2D1::ColorF(0xAEB2BC, 1.0f), brushLabel_.GetAddressOf()), "Brush label");
    ThrowIfFailed(ctx_->CreateSolidColorBrush(D2D1::ColorF(0x0E1014, 0.66f), brushBg_.GetAddressOf()), "Brush background");

    UNREFERENCED_PARAMETER(fmt);
    return true;
}

void Hud::EnsureBitmap(ID3D11Texture2D* backbuffer) {
    if (bitmap_ && cachedBackbuffer_.Get() == backbuffer) return;
    bitmap_.Reset();
    cachedBackbuffer_ = backbuffer;
    D3D11_TEXTURE2D_DESC d{};
    backbuffer->GetDesc(&d);
    D2D1_BITMAP_PROPERTIES1 bp = D2D1::BitmapProperties1(
        D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
        D2D1::PixelFormat(d.Format, D2D1_ALPHA_MODE_IGNORE));
    CPtr<IDXGISurface> surf;
    if (FAILED(backbuffer->QueryInterface(IID_PPV_ARGS(surf.GetAddressOf())))) {
        cachedBackbuffer_.Reset();
        return;
    }
    if (FAILED(ctx_->CreateBitmapFromDxgiSurface(surf.Get(), &bp, bitmap_.GetAddressOf()))) {
        cachedBackbuffer_.Reset();
        return;
    }
    w_ = d.Width; h_ = d.Height;
}

void Hud::Draw(ID3D11Texture2D* target, const HudState& s) {
    EnsureBitmap(target);
    if (!bitmap_) return;

    ctx_->SetTarget(bitmap_.Get());
    ctx_->BeginDraw();

    const bool extended = s.extendedOverlay;
    const float cardRight = extended ? 748.f : 438.f;
    const float cardBottom = extended ? 204.f : 170.f;
    ctx_->FillRoundedRectangle({ { 8.f, 8.f, cardRight, cardBottom }, 12.f, 12.f }, brushBg_.Get());

    const D2D1_RECT_F rBaseLbl = { 26.f, 20.f, 170.f, 36.f };
    const D2D1_RECT_F rBaseVal = { 26.f, 36.f, 180.f, 76.f };
    const float genLeft = extended ? 250.f : 190.f;
    const D2D1_RECT_F rGenLbl = { genLeft, 20.f, cardRight - 18.f, 36.f };
    const D2D1_RECT_F rGenVal = { genLeft, 36.f, cardRight - 18.f, 76.f };

    ctx_->DrawTextW(L"CAPTURE", 7, fmtTiny_.Get(), rBaseLbl, brushLabel_.Get());
    wchar_t num[32];
    swprintf_s(num, L"%.0f", double(s.srcFps));
    ctx_->DrawTextW(num, UINT32(wcslen(num)), fmtBig_.Get(), rBaseVal, brushWhite_.Get());

    const std::wstring genLabel = s.fgLabel.empty()
        ? L"GENERATED" : L"GENERATED " + s.fgLabel;
    ctx_->DrawTextW(genLabel.c_str(), UINT32(genLabel.size()), fmtTiny_.Get(), rGenLbl, brushLabel_.Get());
    if (s.genFps > 0.5f) {
        swprintf_s(num, L"+%.0f", double(s.genFps));
        ctx_->DrawTextW(num, UINT32(wcslen(num)), fmtBig_.Get(), rGenVal, brushAccent_.Get());
    } else {
        ctx_->DrawTextW(L"OFF", 3, fmtBig_.Get(), rGenVal, brushLabel_.Get());
    }

    wchar_t lines[7][192]{};
    if (!extended) {
        swprintf_s(lines[0], L"PRESENT %.0f/s  \x00B7  1%% low %.0f fps  \x00B7  FT p99 %.1f ms",
                   double(s.outFps), double(s.output1LowFps), double(s.outputFrameP99Ms));
        swprintf_s(lines[1], L"SOURCE used %.0f/s  \x00B7  1%% low %.0f fps",
                   double(s.consumedFps), double(s.source1LowFps));
        swprintf_s(lines[2], L"GEN +%.0f/s  \x00B7  cap drop %.0f/s  \x00B7  out drop %.0f/s",
                   double(s.genFps), double(s.droppedFps), double(s.outputQueueDroppedFps));
        swprintf_s(lines[3], L"LATENCY p50/p95 %.1f/%.1f ms  \x00B7  readyQ %.0f (aim %.0f)",
                   double(s.latencyP50), double(s.latencyP95),
                   double(s.outputQueueDepth), double(s.outputQueueTarget));
        swprintf_s(lines[4], L"GPU flow %.1f ms  \x00B7  blend %.1f ms",
                   double(s.flowGpuMs), double(s.blendGpuMs));
    } else {
        swprintf_s(lines[0], L"SOURCE used %.0f/s  \x00B7  1%% low %.0f fps  \x00B7  frame avg/p95/p99 %.2f/%.2f/%.2f ms",
                   double(s.consumedFps), double(s.source1LowFps), double(s.sourceFrameAvgMs),
                   double(s.sourceFrameP95Ms), double(s.sourceFrameP99Ms));
        swprintf_s(lines[1], L"PRESENT %.0f/s  \x00B7  1%% low %.0f fps  \x00B7  frame avg/p50/p95/p99 %.2f/%.2f/%.2f/%.2f ms",
                   double(s.outFps), double(s.output1LowFps), double(s.outputFrameAvgMs),
                   double(s.outputFrameP50Ms), double(s.outputFrameP95Ms), double(s.outputFrameP99Ms));
        swprintf_s(lines[2], L"CAPTURE delivered %.0f/s  \x00B7  dropped %.0f/s  \x00B7  queue %.0f/2",
                   double(s.srcFps), double(s.droppedFps), double(s.captureQueueDepth));
        swprintf_s(lines[3], L"FRAME GEN +%.0f/s  \x00B7  %ls  \x00B7  quality %ls  \x00B7  failures %.0f",
                   double(s.genFps), s.fgLabel.c_str(), s.qualityLabel.c_str(), double(s.generationFailures));
        swprintf_s(lines[4], L"LATENCY capture-to-present p50/p95 %.2f/%.2f ms",
                   double(s.latencyP50), double(s.latencyP95));
        swprintf_s(lines[5], L"READY %.0f  \x00B7  aim %.0f  \x00B7  cap %.0f  \x00B7  DXGI limit %.0f  \x00B7  shed %.0f/s",
                   double(s.outputQueueDepth), double(s.outputQueueTarget),
                   double(s.outputQueueCapacity), double(s.dxgiFrameLimit),
                   double(s.outputQueueDroppedFps));
        swprintf_s(lines[6], L"GPU flow %.2f ms  \x00B7  blend %.2f ms  \x00B7  activation %.0f s",
                   double(s.flowGpuMs), double(s.blendGpuMs), double(s.sessionSeconds));
    }

    const int lineCount = extended ? 7 : 5;
    for (int i = 0; i < lineCount; ++i) {
        const float y = 78.f + 16.f * static_cast<float>(i);
        const D2D1_RECT_F rect = { 26.f, y, cardRight - 18.f, y + 16.f };
        ctx_->DrawTextW(lines[i], UINT32(wcslen(lines[i])), fmtTiny_.Get(), rect, brushLabel_.Get());
    }

    ctx_->EndDraw();
    ctx_->SetTarget(nullptr);
}

void Hud::Resize(uint32_t width, uint32_t height, ID3D11Texture2D* backbuffer) {
    w_ = width; h_ = height;
    EnsureBitmap(backbuffer);
}

void Hud::Shutdown() {
    bitmap_.Reset(); cachedBackbuffer_.Reset();
    ctx_.Reset(); d2dDev_.Reset(); factory_.Reset();
    fmtBig_.Reset(); fmtSmall_.Reset(); fmtTiny_.Reset(); dwrite_.Reset();
    brushWhite_.Reset(); brushAccent_.Reset(); brushLabel_.Reset(); brushBg_.Reset();
}

} // namespace fs
