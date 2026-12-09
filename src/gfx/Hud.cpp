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

    // Translucent rounded pill, LS-style: two stat blocks (BASE / GENERATED)
    // plus three compact diagnostic lines. Drawn onto the presented frame.
    const D2D1_ROUNDED_RECT pill = { { 8.f, 8.f, 438.f, 152.f }, 12.f, 12.f };
    ctx_->FillRoundedRectangle(pill, brushBg_.Get());

    const D2D1_RECT_F rBaseLbl = { 26.f, 20.f, 160.f, 36.f };
    const D2D1_RECT_F rBaseVal = { 26.f, 36.f, 170.f, 76.f };
    const D2D1_RECT_F rGenLbl  = { 190.f, 20.f, 420.f, 36.f };
    const D2D1_RECT_F rGenVal  = { 190.f, 36.f, 420.f, 76.f };
    const D2D1_RECT_F rSub1 = { 26.f, 78.f, 420.f, 94.f };
    const D2D1_RECT_F rSub2 = { 26.f, 94.f, 420.f, 110.f };
    const D2D1_RECT_F rSub3 = { 26.f, 110.f, 420.f, 126.f };
    const D2D1_RECT_F rSub4 = { 26.f, 126.f, 420.f, 142.f };

    ctx_->DrawTextW(L"CAPTURE", 7, fmtTiny_.Get(), rBaseLbl, brushLabel_.Get());
    wchar_t num[32];
    swprintf_s(num, L"%.0f", double(s.srcFps));
    ctx_->DrawTextW(num, UINT32(wcslen(num)), fmtBig_.Get(), rBaseVal, brushWhite_.Get());

    const std::wstring genLabel = s.fgLabel.empty()
        ? L"GENERATED" : L"GENERATED " + s.fgLabel;
    ctx_->DrawTextW(genLabel.c_str(), UINT32(genLabel.size()),
                    fmtTiny_.Get(), rGenLbl, brushLabel_.Get());
    if (s.genFps > 0.5f) {
        swprintf_s(num, L"+%.0f", double(s.genFps));
        ctx_->DrawTextW(num, UINT32(wcslen(num)), fmtBig_.Get(), rGenVal, brushAccent_.Get());
    } else {
        ctx_->DrawTextW(L"OFF", 3, fmtBig_.Get(), rGenVal, brushLabel_.Get());
    }

    wchar_t sub1[128], sub2[128], sub3[96], sub4[96];
    const float newFps = std::max(0.0f, s.outFps - s.repeatFps);
    swprintf_s(sub1, L"used %.0f   qdrop %.0f/s   submit %.0f/s",
               double(s.consumedFps), double(s.droppedFps), double(s.outFps));
    swprintf_s(sub2, L"new %.0f/s   hold %.0f/s   capQ %.0f/2",
               double(newFps), double(s.repeatFps), double(s.captureQueueDepth));
    swprintf_s(sub3, L"outQ %.0f/%.0f drop %.0f/s p95 %.1f ms",
               double(s.outputQueueDepth), double(s.outputQueueTarget),
               double(s.outputQueueDroppedFps), double(s.latencyP95));
    swprintf_s(sub4, L"GPU flow %.1f ms  blend %.1f ms",
               double(s.flowGpuMs), double(s.blendGpuMs));
    ctx_->DrawTextW(sub1, UINT32(wcslen(sub1)), fmtSmall_.Get(), rSub1, brushLabel_.Get());
    ctx_->DrawTextW(sub2, UINT32(wcslen(sub2)), fmtSmall_.Get(), rSub2, brushLabel_.Get());
    ctx_->DrawTextW(sub3, UINT32(wcslen(sub3)), fmtSmall_.Get(), rSub3, brushLabel_.Get());
    ctx_->DrawTextW(sub4, UINT32(wcslen(sub4)), fmtSmall_.Get(), rSub4, brushLabel_.Get());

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
