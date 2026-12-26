// FlowScale — LS-style control window, fully D2D-rendered (see MainWindow.h).
//
// Painting model: WM_PAINT -> a D2D hwnd render target redraws the whole
// window (background, sidebar, panels, sliders, switches, accent button).
// Native widgets survive only where the OS is genuinely better: the GPU,
// frame-gen, quality, pacing and presentation combo boxes plus the FPS-cap edit — both
// restyled dark via owner-draw + the DarkMode_Explorer theme class.
#include "app/MainWindow.h"
#include "util/Common.h"
#include "util/Log.h"
#include <commctrl.h>
#include <windowsx.h>
#include <uxtheme.h>
#include <algorithm>
#include <array>
#include <cwctype>

#pragma comment(lib, "uxtheme.lib")

namespace fs {

// Resizable top-level window. Keep this style identical in Create() and WM_CREATE.
constexpr DWORD kMainWindowStyle = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU |
                                   WS_MINIMIZEBOX | WS_THICKFRAME | WS_MAXIMIZEBOX | WS_CLIPCHILDREN;
constexpr DWORD kMainWindowExStyle = WS_EX_APPWINDOW;

// ------------------------------------------------------------------ palette --
namespace pal {
    constexpr unsigned Bg      = 0x1B1C21;   // window background
    constexpr unsigned Sidebar = 0x212228;
    constexpr unsigned Panel   = 0x24252B;
    constexpr unsigned Hover   = 0x2D2E35;
    constexpr unsigned PanelIn = 0x2A2B31;   // inset controls
    constexpr unsigned Border  = 0x2F3038;
    constexpr unsigned Accent  = 0x3B82F6;
    constexpr unsigned AccentH = 0x4C8DFF;
    constexpr unsigned Stop    = 0xE5484D;
    constexpr unsigned StopH   = 0xF06065;
    constexpr unsigned Text    = 0xEDEDF0;
    constexpr unsigned Text2   = 0x9A9BA3;
    constexpr unsigned Text3   = 0x6B6C75;
    constexpr unsigned Sel     = 0x28394E;   // selected profile row
    constexpr unsigned Track   = 0x3A3B42;   // slider track / switch off
    constexpr unsigned ComboTx = 0xE4E4E8;
}

// Layout metrics (logical 96-dpi pixels).
namespace lay {
    constexpr int Pad        = 26;   // main column side padding
    constexpr int PanelRad   = 10;
    constexpr int PanelPad   = 16;
    constexpr int FirstPanelY = 84;
    constexpr int TargetH  = 84;
    constexpr int OutputH  = 132;
#if defined(FS_SURFACE_LIVE_AB)
    constexpr int FgH      = 312;
#else
    constexpr int FgH      = 278;
#endif
    constexpr int OverlayH = 150;
    constexpr int Gap      = 10;
}

static bool InR(const RECT& r, int x, int y) {
    return x >= r.left && x < r.right && y >= r.top && y < r.bottom;
}
static D2D1_RECT_F RF(const RECT& r) {
    return { float(r.left), float(r.top), float(r.right), float(r.bottom) };
}

namespace {
constexpr size_t kBuiltinPresetCount = 5;
constexpr UINT kMsgPresetCommit = WM_APP + 31;
constexpr UINT kMsgPresetCancel = WM_APP + 32;

struct BuiltinPreset {
    const wchar_t* name;
    Settings settings;
};

Settings PresetSettings(FgMode mode, FgQuality quality, PacingPreset pacing,
                        PresentMode present = PresentMode::VSync) {
    Settings s;
    s.fgMode = mode;
    s.fgQuality = quality;
    s.pacingPreset = pacing;
    s.presentMode = present;
    s.predictive = false;
    s.gpuAdapterLuid = 0;
    s.fpsCap = 0;
    return s;
}

const std::array<BuiltinPreset, kBuiltinPresetCount>& BuiltinPresets() {
    static const std::array<BuiltinPreset, kBuiltinPresetCount> presets{{
        { L"Default", Settings{} },
        { L"Gaming: x2 low latency", PresetSettings(FgMode::X2, FgQuality::Performance,
            PacingPreset::Responsive, PresentMode::ImmediateTearing) },
        { L"Gaming: x2 balanced", PresetSettings(FgMode::X2, FgQuality::Balanced, PacingPreset::Balanced) },
        { L"Gaming: x2 smooth", PresetSettings(FgMode::X2, FgQuality::Balanced, PacingPreset::Smooth) },
        { L"Video: adaptive", PresetSettings(FgMode::Adaptive, FgQuality::Balanced, PacingPreset::Smooth) },
    }};
    return presets;
}

LRESULT CALLBACK PresetNameEditProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    const auto oldProc = reinterpret_cast<WNDPROC>(GetWindowLongPtrW(h, GWLP_USERDATA));
    if (msg == WM_KEYDOWN && wp == VK_RETURN) {
        PostMessageW(GetParent(h), kMsgPresetCommit, 0, 0);
        return 0;
    }
    if (msg == WM_KEYDOWN && wp == VK_ESCAPE) {
        PostMessageW(GetParent(h), kMsgPresetCancel, 0, 0);
        return 0;
    }
    return oldProc ? CallWindowProcW(oldProc, h, msg, wp, lp)
                   : DefWindowProcW(h, msg, wp, lp);
}

std::wstring TrimPresetName(std::wstring name) {
    const auto notSpace = [](wchar_t c) { return !std::iswspace(c); };
    const auto first = std::find_if(name.begin(), name.end(), notSpace);
    const auto last = std::find_if(name.rbegin(), name.rend(), notSpace).base();
    if (first >= last) return {};
    return std::wstring(first, last);
}
}

// ---------------------------------------------------------------- lifecycle --
bool MainWindow::Create(HINSTANCE hInst) {
    inst_ = hInst;

    INITCOMMONCONTROLSEX icc{ sizeof(icc), ICC_STANDARD_CLASSES };
    InitCommonControlsEx(&icc);

    WNDCLASSEXW wc{ sizeof(wc) };
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = nullptr;                    // everything is D2D-painted
    wc.lpszClassName = kClass;
    wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    RegisterClassExW(&wc);

    profiles_.Load();
    ui_ = Settings{};

    const DWORD style = kMainWindowStyle;
    RECT r{ 0, 0, kClientW, kClientH };            // 96-dpi size; re-scaled on WM_CREATE
    AdjustWindowRectEx(&r, style, FALSE, kMainWindowExStyle);
    hwnd_ = CreateWindowExW(kMainWindowExStyle, kClass, L"FlowScale", style,
                            CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
                            nullptr, nullptr, hInst, this);
    if (!hwnd_) return false;

    ShowWindow(hwnd_, SW_SHOW);
    UpdateWindow(hwnd_);
    return true;
}

int MainWindow::Run() {
    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    return static_cast<int>(m.wParam);
}

LRESULT CALLBACK MainWindow::WndProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    MainWindow* self = nullptr;
    if (msg == WM_NCCREATE) {
        self = static_cast<MainWindow*>(reinterpret_cast<LPCREATESTRUCTW>(lp)->lpCreateParams);
        SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<MainWindow*>(GetWindowLongPtrW(h, GWLP_USERDATA));
    }
    const LRESULT r = self ? self->Handle(h, msg, wp, lp) : DefWindowProcW(h, msg, wp, lp);
    return msg == WM_NCCREATE && !self ? DefWindowProcW(h, msg, wp, lp) : r;
}

LRESULT MainWindow::Handle(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_CREATE: {
        // WM_CREATE runs inside CreateWindowExW — store the hwnd now (children
        // below need a valid parent), then re-scale the window to the real DPI.
        hwnd_ = h;
        dpi_ = GetDpiForWindow(h);
        const DWORD style = kMainWindowStyle;
        RECT r{ 0, 0, Dp(kClientW), Dp(kClientH) };
        AdjustWindowRectExForDpi(&r, style, FALSE, kMainWindowExStyle, dpi_);
        SetWindowPos(h, nullptr, 0, 0, r.right - r.left, r.bottom - r.top,
                     SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
        D2DInit();
        building_ = true;
        BuildChildren();
        RefreshProfileRows();
        ui_ = LoadPreset(0);
        RefreshGpuList();
        TrackActiveWindow();
        SyncComboSelections();
        building_ = false;
        // Global hotkeys (work while any app has focus):
        RegisterHotKey(h, 1, MOD_CONTROL | MOD_ALT, 'S');   // start / stop
        RegisterHotKey(h, 2, MOD_CONTROL | MOD_ALT, 'G');   // cycle frame-gen mode
        RegisterHotKey(h, 3, MOD_CONTROL | MOD_ALT, 'H');   // toggle FPS overlay
        SetTimer(h, kTimerStatus, 1000, nullptr);
        SetTimer(h, kTimerTrack, 200, nullptr);
        UpdateStatus();
        return 0;
    }

    case WM_GETMINMAXINFO: {
        // Keep the full designed layout visible; the user can enlarge the
        // window, but cannot shrink it below the original client dimensions.
        auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
        RECT minRect{ 0, 0, Dp(kClientW), Dp(kClientH) };
        const DWORD style = DWORD(GetWindowLongPtrW(h, GWL_STYLE));
        const DWORD exStyle = DWORD(GetWindowLongPtrW(h, GWL_EXSTYLE));
        AdjustWindowRectExForDpi(&minRect, style, FALSE, exStyle, dpi_ ? dpi_ : 96);
        mmi->ptMinTrackSize.x = minRect.right - minRect.left;
        mmi->ptMinTrackSize.y = minRect.bottom - minRect.top;
        return 0;
    }

    case WM_DPICHANGED: {
        // Keep the window and every child control in the same physical-pixel
        // coordinate space when moving between monitors with different DPI.
        const UINT newDpi = HIWORD(wp) ? HIWORD(wp) : LOWORD(wp);
        dpi_ = newDpi ? newDpi : 96;

        const RECT* suggested = reinterpret_cast<const RECT*>(lp);
        if (suggested) {
            SetWindowPos(h, nullptr,
                         suggested->left, suggested->top,
                         suggested->right - suggested->left,
                         suggested->bottom - suggested->top,
                         SWP_NOZORDER | SWP_NOACTIVATE);
        }

        D2DCreateDpiResources();

        // Existing native controls keep the old HFONT until explicitly updated.
        const int controlIds[] = { IDC_GPU, IDC_FGMODE, IDC_FPS_CAP, IDC_PRESENT_MODE,
                                   IDC_PACING, IDC_OVERLAY_MODE, IDC_GPU_SCHED, IDC_PRESET_NAME };
        for (int id : controlIds) {
            if (HWND control = GetDlgItem(h, id))
                SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(gfont_), TRUE);
        }

        Layout();
        InvalidateRect(h, nullptr, FALSE);
        return 0;
    }

    case WM_SIZE: {
        if (wp == SIZE_MINIMIZED) return 0;

        RECT client{};
        GetClientRect(h, &client);
        if (rt_) {
            const D2D1_SIZE_U size{ UINT(client.right - client.left),
                                    UINT(client.bottom - client.top) };
            if (FAILED(rt_->Resize(&size))) rt_.Reset();
        }

        // Reposition native combo/edit controls and recalculate all D2D hit
        // regions whenever the client area changes.
        Layout();
        InvalidateRect(h, nullptr, FALSE);
        return 0;
    }

    case WM_PAINT: {
        // Always pair WM_PAINT with BeginPaint/EndPaint. The old ValidateRect-only
        // path left native owner-drawn child controls with unreliable update
        // regions; together with the missing WS_CLIPCHILDREN this made ComboBoxes
        // appear only after mouse-hover forced a repaint.
        PAINTSTRUCT ps{};
        BeginPaint(h, &ps);
        try {
            RTEnsure();
            RTPaint();
        } catch (const std::exception& e) {
            LOGE("MainWindow paint failed: %s", e.what());
            rt_.Reset();
        } catch (...) {
            LOGE("MainWindow paint failed: unknown exception");
            rt_.Reset();
        }
        EndPaint(h, &ps);
        return 0;
    }

    case WM_ERASEBKGND:
        return 1;                                          // D2D covers every pixel

    case WM_TIMER:
        if (wp == kTimerCount) CountTick();
        else if (wp == kTimerStatus) {
            UpdateStatus();
            SaveCurrentPreset();
        }
        else if (wp == kTimerTrack) TrackActiveWindow();
        return 0;

    case kMsgPresetCommit:
        CommitSavePreset();
        return 0;

    case kMsgPresetCancel:
        CancelSavePreset();
        return 0;

    case WM_HOTKEY: {
        if (wp == 1) {                                     // start / stop (with countdown)
            if (countdown_) CancelCountdown(L"Start cancelled");
            else if (running_) StopEngine();
            else BeginCountdown();
        } else if (wp == 2) {                              // cycle frame-gen mode
            ui_.fgMode = FgMode((int(ui_.fgMode) + 1) % 5);
            building_ = true;
            SyncComboSelections();
            building_ = false;
            ApplySettingsLive();
        } else if (wp == 3) {                              // toggle FPS overlay
            ui_.showHud = !ui_.showHud;
            ApplySettingsLive();
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }

    case WM_COMMAND: {
        const int id = LOWORD(wp), code = HIWORD(wp);
        if (code == CBN_SELCHANGE && id == IDC_GPU) {
            // Device changes require a full D3D/WGC/Presenter rebuild; the GPU
            // selector is disabled while running and takes effect on next start.
            if (!Engine::I().Running()) {
                ApplySettingsLive();
                statusText_ = L"GPU selection will take effect on next start";
            }
            InvalidateRect(hwnd_, nullptr, FALSE);
        } else if (code == CBN_SELCHANGE &&
                   (id == IDC_FGMODE || id == IDC_PACING ||
                    id == IDC_OVERLAY_MODE || id == IDC_PRESENT_MODE ||
                    id == IDC_GPU_SCHED)) {
            if (id == IDC_FGMODE) {
                int selected = ComboBox_GetCurSel(GetDlgItem(hwnd_,IDC_FGMODE));
                if (selected >= 0) ui_.fgMode = FgMode(selected);
                InvalidateRect(hwnd_, nullptr, FALSE);
            }
            if (id == IDC_PRESENT_MODE) {
                const int selected = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_PRESENT_MODE));
                if (selected >= 0)
                    ui_.presentMode = static_cast<PresentMode>(std::clamp(selected, 0, 2));
            }
            ApplySettingsLive();
            if (id == IDC_PRESENT_MODE)
                statusText_ = ui_.presentMode == PresentMode::ImmediateTearing
                    ? L"VRR-compatible Present selected; actual VRR depends on Windows, driver and display"
                    : ui_.presentMode == PresentMode::Default
                        ? L"Default presentation selected (no VSync or tearing flag)"
                        : L"VSync presentation selected";
        } else if (id == IDC_FPS_CAP && code == EN_CHANGE) {
            ApplySettingsLive();
        }
        return 0;
    }

    case WM_MEASUREITEM:
        reinterpret_cast<MEASUREITEMSTRUCT*>(lp)->itemHeight = UINT(Dp(24));
        return TRUE;

    case WM_DRAWITEM:
        DrawComboItem(reinterpret_cast<const DRAWITEMSTRUCT*>(lp));
        return TRUE;

    case WM_CTLCOLOREDIT:
    case WM_CTLCOLORLISTBOX:
    case WM_CTLCOLORSTATIC: {
        HDC dc = reinterpret_cast<HDC>(wp);
        SetTextColor(dc, pal::ComboTx);
        SetBkColor(dc, pal::Panel);
        return reinterpret_cast<LRESULT>(gdiPanelBrush_);
    }

    case WM_MOUSEMOVE: {
        const int x = short(LOWORD(lp)), y = short(HIWORD(lp));
        if (drag_) { SetSliderFromX(drag_, x); return 0; }
        const int hit = HitTest(x, y);
        if (hit != hover_) { hover_ = hit; InvalidateRect(hwnd_, nullptr, FALSE); }
        return 0;
    }

    case WM_LBUTTONDOWN: {
        const int x = short(LOWORD(lp)), y = short(HIWORD(lp));
        const int hit = HitTest(x, y);
        if (hit == HIT_SL_FLOW_SCALE) {
            drag_ = hit;
            SetCapture(hwnd_);
            SetSliderFromX(hit, x);
        } else if (hit == HIT_SCALE) {
            if (countdown_) CancelCountdown(L"Start cancelled");
            else if (running_) StopEngine();
            else BeginCountdown();
        } else if (hit == HIT_PLUS) {
            BeginSavePreset();
        } else if (hit == HIT_MINUS) {
            DeleteSelectedProfile();
        } else if (hit == HIT_SW_HUD) {
            ui_.showHud = !ui_.showHud;
            ApplySettingsLive();
        } else if (hit == HIT_SW_DIAGNOSTICS) {
            ui_.captureDiagnostics = !ui_.captureDiagnostics;
            ApplySettingsLive();
        } else if (hit == HIT_SW_NEURAL_HLSL) {
            ui_.neuralHlsl = !ui_.neuralHlsl;
            ApplySettingsLive();
        } else if (hit == HIT_SW_NEURAL_PERF) {
            ui_.neuralPerformance = !ui_.neuralPerformance;
            ApplySettingsLive();
#if defined(FS_SURFACE_LIVE_AB)
        } else if (hit == HIT_SW_SURFACE_LIVE_AB) {
            if (!Engine::I().Running() && countdown_ == 0)
                surfaceLiveAb_ = !surfaceLiveAb_;
#endif
        } else if (hit >= HIT_PROFILE) {
            SelectProfile(hit - HIT_PROFILE);
        }
        InvalidateRect(hwnd_, nullptr, FALSE);
        return 0;
    }

    case WM_LBUTTONUP:
        if (drag_) { drag_ = 0; ReleaseCapture(); }
        return 0;

    case WM_MOUSEWHEEL: {
        POINT pt{ GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
        ScreenToClient(hwnd_, &pt);
        RECT crc{};
        GetClientRect(hwnd_, &crc);
        const int listTop = Dp(120);
        const int listBottom = crc.bottom - Dp(168);
        if (pt.x < Dp(kSidebarW) && pt.y >= listTop && pt.y < listBottom &&
            profileNames_.size() > geo_.profileRows.size()) {
            const int direction = GET_WHEEL_DELTA_WPARAM(wp) > 0 ? -1 : 1;
            const int maxOffset = std::max(0, int(profileNames_.size() - geo_.profileRows.size()));
            profileScrollOffset_ = std::clamp(profileScrollOffset_ + direction, 0, maxOffset);
            Layout();
            InvalidateRect(hwnd_, nullptr, FALSE);
            return 0;
        }
        break;
    }

    case WM_CAPTURECHANGED:
        drag_ = 0;
        return 0;

    case WM_SETCURSOR:
        if (LOWORD(lp) == HTCLIENT) {
            POINT pt;
            GetCursorPos(&pt);
            ScreenToClient(hwnd_, &pt);
            SetCursor(LoadCursorW(nullptr, HitTest(pt.x, pt.y) != HIT_NONE ? IDC_HAND : IDC_ARROW));
            return TRUE;
        }
        break;

    case WM_DESTROY:
        SaveCurrentPreset();
        KillTimer(h, kTimerStatus);
        KillTimer(h, kTimerCount);
        KillTimer(h, kTimerTrack);
        UnregisterHotKey(h, 1); UnregisterHotKey(h, 2); UnregisterHotKey(h, 3);
        Engine::I().Stop();
        presetNameEdit_ = nullptr; // child HWND is destroyed with its parent
        if (gfont_) { DeleteObject(gfont_); gfont_ = nullptr; }
        if (gdiPanelBrush_) { DeleteObject(gdiPanelBrush_); gdiPanelBrush_ = nullptr; }
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

// --------------------------------------------------------------- D2D setup --
void MainWindow::D2DInit() {
    ThrowIfFailed(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, d2d_.GetAddressOf()),
                  "D2D1CreateFactory");
    ThrowIfFailed(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                                      reinterpret_cast<IUnknown**>(dwrite_.GetAddressOf())),
                  "DWriteCreateFactory");

    D2DCreateDpiResources();
}

void MainWindow::D2DCreateDpiResources() {
    // All layout coordinates are converted to physical pixels by Dp()/Dpf().
    // The D2D render target is pinned to 96 DPI, so one D2D unit equals one
    // physical pixel and native child HWNDs line up with the painted UI.
    auto mk = [&](float px, DWRITE_FONT_WEIGHT w, DWRITE_TEXT_ALIGNMENT ta,
                  DWRITE_PARAGRAPH_ALIGNMENT pa) {
        CPtr<IDWriteTextFormat> f;
        ThrowIfFailed(dwrite_->CreateTextFormat(L"Segoe UI", nullptr, w, DWRITE_FONT_STYLE_NORMAL,
                                                DWRITE_FONT_STRETCH_NORMAL, Dpf(px), L"en-us",
                                                f.GetAddressOf()), "CreateTextFormat");
        f->SetTextAlignment(ta);
        f->SetParagraphAlignment(pa);
        return f;
    };
    fTitle_   = mk(17.f, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_ALIGNMENT_LEADING,
                   DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
    fSection_ = mk(12.f, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_ALIGNMENT_LEADING,
                   DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
    fLabel_   = mk(12.f, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING,
                   DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
    fSmall_   = mk(12.f, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING,
                   DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
    fTiny_    = mk(11.f, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING,
                   DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
    fValue_   = mk(12.f, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_TRAILING,
                   DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
    fButton_  = mk(14.f, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_ALIGNMENT_CENTER,
                   DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
    fCount_   = mk(22.f, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_ALIGNMENT_CENTER,
                   DWRITE_PARAGRAPH_ALIGNMENT_CENTER);

    // GDI font for native controls must be recreated at the new monitor DPI.
    if (gfont_) {
        DeleteObject(gfont_);
        gfont_ = nullptr;
    }
    gfont_ = CreateFontW(-int(Dp(13)), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                         CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
    if (!gdiPanelBrush_)
        gdiPanelBrush_ = CreateSolidBrush(pal::Panel);
}

void MainWindow::RTEnsure() {
    if (rt_) return;
    RECT crc{};
    GetClientRect(hwnd_, &crc);
    const D2D1_SIZE_U size{ UINT(crc.right - crc.left), UINT(crc.bottom - crc.top) };
    ThrowIfFailed(d2d_->CreateHwndRenderTarget(D2D1::RenderTargetProperties(),
                                               D2D1::HwndRenderTargetProperties(hwnd_, size),
                                               rt_.GetAddressOf()),
                  "CreateHwndRenderTarget");

    // Dp()/Dpf() already convert all layout values to physical pixels.
    // Leaving the HWND render target at the monitor's DPI would scale those
    // coordinates a second time and misalign D2D artwork with native controls.
    rt_->SetDpi(96.0f, 96.0f);
    brushCache_.clear();
}

CPtr<ID2D1SolidColorBrush> MainWindow::Brush(unsigned rgb, float a) {
    const unsigned key = rgb | (unsigned(a * 255.f) << 24);
    for (auto& kv : brushCache_) if (kv.first == key) return kv.second;
    CPtr<ID2D1SolidColorBrush> b;
    ThrowIfFailed(rt_->CreateSolidColorBrush(D2D1::ColorF(rgb, a), b.GetAddressOf()),
                  "CreateSolidColorBrush");
    brushCache_.push_back({ key, b });
    return b;
}

void MainWindow::FillRound(const RECT& r, float rad, unsigned rgb, float a) {
    rt_->FillRoundedRectangle({ RF(r), rad, rad }, Brush(rgb, a).Get());
}

void MainWindow::Txt(const RECT& r, const wchar_t* s, const CPtr<IDWriteTextFormat>& f, unsigned rgb, float a) {
    rt_->DrawTextW(s, UINT32(wcslen(s)), f.Get(), RF(r), Brush(rgb, a).Get());
}

void MainWindow::DrawSlider(const RECT& tr, float t, bool hot) {
    t = std::clamp(t, 0.0f, 1.0f);
    const float cy = (tr.top + tr.bottom) / 2.f;
    const RECT line{ tr.left, int(cy - Dpf(2)), tr.right, int(cy + Dpf(2)) };
    FillRound(line, Dpf(2), pal::Track);
    const int fx = tr.left + int(t * float(tr.right - tr.left));
    if (fx > line.left + 2)
        FillRound({ tr.left, line.top, fx, line.bottom }, Dpf(2), hot ? pal::AccentH : pal::Accent);
    const float r = hot ? Dpf(7.5f) : Dpf(6.5f);
    rt_->FillEllipse({ { float(fx), cy }, r, r }, Brush(pal::Text).Get());
}

void MainWindow::DrawSwitch(const RECT& sw, bool on, bool hot) {
    FillRound(sw, Dpf(10), on ? pal::Accent : (hot ? 0x46474F : pal::Track));
    const float cy = (sw.top + sw.bottom) / 2.f;
    const float cx = on ? sw.right - Dpf(10) : sw.left + Dpf(10);
    rt_->FillEllipse({ { cx, cy }, Dpf(6.5f), Dpf(6.5f) }, Brush(pal::Text).Get());
}

void MainWindow::HoverGlyphButton(const RECT& r, const wchar_t* glyph, bool hot) {
    if (hot) FillRound(r, Dpf(6), pal::Hover);
    Txt(r, glyph, fLabel_, hot ? pal::Text : pal::Text2);
}

void MainWindow::DrawComboItem(const DRAWITEMSTRUCT* di) const {
    static HBRUSH bPanel = CreateSolidBrush(pal::Panel);
    static HBRUSH bAcc   = CreateSolidBrush(pal::Accent);
    const bool picked = (di->itemState & ODS_SELECTED) && !(di->itemState & ODS_COMBOBOXEDIT);
    FillRect(di->hDC, &di->rcItem, picked ? bAcc : bPanel);
    UINT item = di->itemID;
    if (item == UINT(-1) && (di->itemState & ODS_COMBOBOXEDIT)) {
        const LRESULT current = SendMessageW(di->hwndItem, CB_GETCURSEL, 0, 0);
        if (current == CB_ERR) return;
        item = static_cast<UINT>(current);
    }
    if (item == UINT(-1)) return;
    wchar_t buf[256]{};
    SendMessageW(di->hwndItem, CB_GETLBTEXT, item, reinterpret_cast<LPARAM>(buf));
    SetBkMode(di->hDC, TRANSPARENT);
    SetTextColor(di->hDC, picked ? 0xFFFFFF : pal::ComboTx);
    RECT rc = di->rcItem;
    rc.left += Dp(10);
    ::DrawTextW(di->hDC, buf, -1, &rc, UINT(DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS));
}

// ------------------------------------------------------------------ layout --
void MainWindow::MoveChild(int id, int x, int y, int w, int h) {
    HWND c = GetDlgItem(hwnd_, id);
    if (c) SetWindowPos(c, nullptr, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
}

void MainWindow::Layout() {
    RECT crc{};
    GetClientRect(hwnd_, &crc);
    const int mx = Dp(kSidebarW) + Dp(lay::Pad);
    const int mw = crc.right - mx - Dp(lay::Pad);
    const int sw = Dp(38);                               // switch width

    geo_.scaleBtn = { mx + mw - Dp(132), Dp(24), mx + mw, Dp(64) };

    int y = Dp(lay::FirstPanelY);
    y += Dp(lay::TargetH + lay::Gap); // Active-window status panel has no child controls.
    // OUTPUT / GPU selector. The selected adapter owns capture, FrameGen and
    // presentation; changing it rebuilds the D3D device on the next start.
    {
        const int p = y;
        MoveChild(IDC_GPU, mx + Dp(lay::PanelPad), p + Dp(44),
                  mw - 2 * Dp(lay::PanelPad), Dp(26));
        MoveChild(IDC_PRESENT_MODE, mx + Dp(lay::PanelPad), p + Dp(96),
                  mw - 2 * Dp(lay::PanelPad), Dp(26));
    }
    y += Dp(lay::OutputH + lay::Gap);
    {   // FRAME GENERATION (lsfg-vk style)
        const int p = y;
        const int halfGap = Dp(10);
        const int half = (mw - 2 * Dp(lay::PanelPad) - halfGap) / 2;
        MoveChild(IDC_FGMODE, mx + Dp(lay::PanelPad), p + Dp(48), half, Dp(26));
        MoveChild(IDC_PACING, mx + Dp(lay::PanelPad) + half + halfGap, p + Dp(48), half, Dp(26));
        geo_.slFlowScale = { mx + Dp(lay::PanelPad), p + Dp(106),
                             mx + mw - Dp(lay::PanelPad), p + Dp(126) };
        geo_.swNeuralHlsl = { mx + mw - Dp(lay::PanelPad) - sw, p + Dp(142),
                              mx + mw - Dp(lay::PanelPad),      p + Dp(142) + Dp(20) };
        geo_.swNeuralPerf = { mx + mw - Dp(lay::PanelPad) - sw, p + Dp(176),
                              mx + mw - Dp(lay::PanelPad),      p + Dp(176) + Dp(20) };
        geo_.swDiagnostics = { mx + mw - Dp(lay::PanelPad) - sw, p + Dp(210),
                               mx + mw - Dp(lay::PanelPad),      p + Dp(210) + Dp(20) };
        MoveChild(IDC_GPU_SCHED, mx + Dp(lay::PanelPad) + Dp(122), p + Dp(240),
                  mw - 2 * Dp(lay::PanelPad) - Dp(122), Dp(26));
#if defined(FS_SURFACE_LIVE_AB)
        geo_.swSurfaceLiveAb = { mx + mw - Dp(lay::PanelPad) - sw, p + Dp(278),
                                 mx + mw - Dp(lay::PanelPad),      p + Dp(278) + Dp(20) };
#endif
        y += Dp(lay::FgH + lay::Gap);
    }
    {   // OVERLAY
        const int p = y;
        geo_.swHud = { mx + mw - Dp(lay::PanelPad) - sw, p + Dp(36),
                       mx + mw - Dp(lay::PanelPad),      p + Dp(36) + Dp(20) };
        MoveChild(IDC_OVERLAY_MODE, mx + Dp(lay::PanelPad) + Dp(122), p + Dp(68),
                  mw - 2 * Dp(lay::PanelPad) - Dp(122), Dp(26));
        MoveChild(IDC_FPS_CAP, mx + mw - Dp(lay::PanelPad) - Dp(70), p + Dp(112), Dp(70), Dp(22));
        y += Dp(lay::OverlayH + lay::Gap);
    }

    // Sidebar preset list. It scrolls independently so custom presets remain
    // reachable even after the list grows beyond the sidebar height.
    const int listTop = Dp(120);
    const int listBottom = crc.bottom - Dp(168);
    const int rowHeight = Dp(34);
    const int rowStep = Dp(38);
    const int visibleRows = std::max(0, (listBottom - listTop - rowHeight) / rowStep + 1);
    const int maxOffset = std::max(0, int(profileNames_.size()) - visibleRows);
    profileScrollOffset_ = std::clamp(profileScrollOffset_, 0, maxOffset);
    const int rowCount = std::min(visibleRows,
        std::max(0, int(profileNames_.size()) - profileScrollOffset_));
    geo_.profileRows.assign(static_cast<size_t>(rowCount), RECT{});
    for (int i = 0; i < rowCount; ++i) {
        const int py = listTop + i * rowStep;
        geo_.profileRows[static_cast<size_t>(i)] = {
            Dp(20), py, Dp(kSidebarW) - Dp(20), py + rowHeight
        };
    }
    if (presetNameEdit_ && !geo_.profileRows.empty()) {
        const RECT& r = geo_.profileRows.front();
        SetWindowPos(presetNameEdit_, HWND_TOP, r.left, r.top,
                     r.right - r.left, r.bottom - r.top, SWP_NOACTIVATE);
    }
    // sidebar header buttons
    geo_.plus  = { Dp(kSidebarW) - Dp(20) - Dp(24), Dp(84), Dp(kSidebarW) - Dp(20), Dp(84) + Dp(24) };
    geo_.minus = { geo_.plus.left - Dp(30),          Dp(84), geo_.plus.left - Dp(6),  Dp(84) + Dp(24) };
}

void MainWindow::BuildChildren() {
    auto mk = [&](const wchar_t* cls, DWORD extra, int id) {
        HWND c = CreateWindowExW(0, cls, nullptr, WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_TABSTOP | extra,
                                 0, 0, 10, 10, hwnd_,
                                 reinterpret_cast<HMENU>(static_cast<intptr_t>(id)), inst_, nullptr);
        if (c) {
            SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(gfont_), TRUE);
            SetWindowTheme(c, L"DarkMode_Explorer", nullptr);
        }
    };
    const DWORD combo = DWORD(CBS_DROPDOWNLIST) | DWORD(CBS_OWNERDRAWFIXED) | DWORD(CBS_HASSTRINGS);
    mk(L"COMBOBOX", combo | DWORD(WS_VSCROLL), IDC_GPU);
    mk(L"COMBOBOX", combo, IDC_PRESENT_MODE);
    mk(L"COMBOBOX", combo, IDC_FGMODE);
    mk(L"COMBOBOX", combo, IDC_PACING);
    mk(L"COMBOBOX", combo, IDC_OVERLAY_MODE);
    mk(L"COMBOBOX", combo, IDC_GPU_SCHED);
    mk(L"EDIT", DWORD(WS_BORDER) | DWORD(ES_CENTER) | DWORD(ES_NUMBER), IDC_FPS_CAP);
    SetDlgItemTextW(hwnd_, IDC_FPS_CAP, L"0");

    for (int m = 0; m <= 4; ++m)
        ComboBox_AddString(GetDlgItem(hwnd_, IDC_FGMODE), Settings::FgModeName(FgMode(m)));
    for (int p = 0; p <= 2; ++p)
        ComboBox_AddString(GetDlgItem(hwnd_, IDC_PACING), Settings::PacingPresetName(PacingPreset(p)));
    for (int m = 0; m <= 1; ++m)
        ComboBox_AddString(GetDlgItem(hwnd_, IDC_OVERLAY_MODE), Settings::OverlayModeName(OverlayMode(m)));
    // Order: index 0=mode 4 (recommended), 1=mode 3 (single-GPU alt), 2=mode 2, 3=mode 1
    for (int mode : {4, 3, 2, 1})
        ComboBox_AddString(GetDlgItem(hwnd_, IDC_GPU_SCHED), Settings::GpuSchedName(mode));
    ComboBox_AddString(GetDlgItem(hwnd_, IDC_PRESENT_MODE), L"VSync (wait for vertical refresh)");
    ComboBox_AddString(GetDlgItem(hwnd_, IDC_PRESENT_MODE), L"Adaptive VRR (immediate + tearing)");
    ComboBox_AddString(GetDlgItem(hwnd_, IDC_PRESENT_MODE), L"Default (no VSync, no tearing)");
}

// ---------------------------------------------------------------- painting --
void MainWindow::RTPaint() {
    rt_->BeginDraw();
    D2D1_COLOR_F bg = D2D1::ColorF(pal::Bg);
    rt_->Clear(&bg);
    PaintSidebar();
    PaintMain();
    if (FAILED(rt_->EndDraw())) rt_.Reset();             // device lost: recreate next frame
}

void MainWindow::PaintSidebar() {
    RECT crc{};
    GetClientRect(hwnd_, &crc);
    const int W = Dp(kSidebarW);
    FillRound({ 0, 0, W, crc.bottom }, 0, pal::Sidebar);
    rt_->DrawLine({ float(W) + .5f, 0 }, { float(W) + .5f, float(crc.bottom) }, Brush(pal::Border).Get(), 1.f);

    // logo block
    const RECT logo{ Dp(24), Dp(20), Dp(24) + Dp(28), Dp(20) + Dp(28) };
    FillRound(logo, Dpf(8), pal::Accent);
    Txt(logo, L"F", fButton_, pal::Text);
    Txt({ Dp(24) + Dp(38), Dp(18), W - Dp(12), Dp(42) }, L"FlowScale", fTitle_, pal::Text);
    Txt({ Dp(24) + Dp(38), Dp(44), W - Dp(12), Dp(60) }, L"v" FS_VERSION, fTiny_, pal::Text3);

    // Presets caption + add/delete
    Txt({ Dp(24), Dp(88), geo_.minus.left, Dp(106) }, L"PRESETS", fTiny_, pal::Text3);
    HoverGlyphButton(geo_.plus, L"+", hover_ == HIT_PLUS);
    HoverGlyphButton(geo_.minus, L"\x2013", hover_ == HIT_MINUS);

    // preset rows
    for (size_t i = 0; i < geo_.profileRows.size(); ++i) {
        const size_t index = static_cast<size_t>(profileScrollOffset_) + i;
        const RECT& r = geo_.profileRows[i];
        const bool editingFirstRow = presetNameEdit_ && i == 0;
        const bool sel = int(index) == selProfile_;
        if (sel && !editingFirstRow) FillRound(r, Dpf(8), pal::Sel);
        else if (hover_ == HIT_PROFILE + int(index)) FillRound(r, Dpf(8), pal::Hover);
        if (editingFirstRow) continue;
        Txt({ r.left + Dp(12), r.top, r.right - Dp(8), r.bottom },
            profileNames_[index].c_str(), fLabel_, sel ? pal::Text : pal::Text2);
    }

    // hotkeys legend
    const int by = crc.bottom - Dp(150);
    rt_->DrawLine({ float(Dp(20)), float(by - Dp(12)) },
                  { float(W - Dp(20)), float(by - Dp(12)) }, Brush(pal::Border).Get(), 1.f);
    static const wchar_t* keys[] = {
        L"Ctrl+Alt+S   Start / Stop",
        L"Ctrl+Alt+G   Cycle frame gen",
        L"Ctrl+Alt+H   Toggle overlay",
    };
    for (int i = 0; i < 3; ++i)
        Txt({ Dp(24), by + i * Dp(18), W - Dp(12), by + i * Dp(18) + Dp(16) }, keys[i], fTiny_, pal::Text3);

}

void MainWindow::PaintMain() {
    RECT crc{};
    GetClientRect(hwnd_, &crc);
    const int mx = Dp(kSidebarW) + Dp(lay::Pad);
    const int mw = crc.right - mx - Dp(lay::Pad);

    // header: profile name + status
    const int ti = std::clamp(selProfile_, 0, int(profileNames_.size()) - 1);
    Txt({ mx, Dp(22), mx + mw - Dp(160), Dp(46) }, profileNames_[ti].c_str(), fTitle_, pal::Text);
    Txt({ mx, Dp(48), mx + mw - Dp(160), Dp(68) }, statusText_.c_str(), fSmall_, pal::Text2);

    // accent SCALE / countdown / STOP button
    const bool hot = hover_ == HIT_SCALE;
    const unsigned bg = (running_ || countdown_) ? (hot ? pal::StopH : pal::Stop)
                                                 : (hot ? pal::AccentH : pal::Accent);
    FillRound(geo_.scaleBtn, Dpf(8), bg);
    if (countdown_ > 0) {
        Txt(geo_.scaleBtn, std::to_wstring(countdown_).c_str(), fCount_, pal::Text);
    } else if (running_) {
        Txt(geo_.scaleBtn, L"STOP", fButton_, pal::Text);
    } else {
        Txt(geo_.scaleBtn, L"SCALE", fButton_, pal::Text);
    }

    auto panel = [&](int y, int h, const wchar_t* title) {
        const RECT r{ mx, y, mx + mw, y + h };
        FillRound(r, Dpf(lay::PanelRad), pal::Panel);
        rt_->DrawRoundedRectangle({ RF(r), Dpf(lay::PanelRad), Dpf(lay::PanelRad) },
                                  Brush(pal::Border).Get(), 1.f);
        Txt({ mx + Dp(lay::PanelPad), y + Dp(12), mx + mw - Dp(lay::PanelPad), y + Dp(30) },
            title, fSection_, pal::Text);
    };
    auto caption = [&](int x, int y, int w, const wchar_t* s) {
        Txt({ x, y, x + w, y + Dp(16) }, s, fTiny_, pal::Text3);
    };

    int y = Dp(lay::FirstPanelY);

    // ---- ACTIVE WINDOW ----
    panel(y, Dp(lay::TargetH), running_ ? L"CAPTURE TARGET" : L"ACTIVE WINDOW");
    {
        const wchar_t* title = activeTarget_ ? activeTarget_->title.c_str()
            : L"Activate an app to track it automatically";
        Txt({ mx + Dp(lay::PanelPad), y + Dp(35), mx + mw - Dp(lay::PanelPad), y + Dp(54) },
            title, fLabel_, activeTarget_ ? pal::Text2 : pal::Text3);
        if (activeTarget_ && !activeTarget_->exe.empty())
            Txt({ mx + Dp(lay::PanelPad), y + Dp(56), mx + mw - Dp(lay::PanelPad), y + Dp(72) },
                activeTarget_->exe.c_str(), fTiny_, pal::Text3);
    }
    y += Dp(lay::TargetH + lay::Gap);

    // ---- OUTPUT / GPU ----
    panel(y, Dp(lay::OutputH), L"OUTPUT / PROCESSING GPU");
    Txt({ mx + Dp(lay::PanelPad), y + Dp(29), mx + mw - Dp(lay::PanelPad), y + Dp(42) },
        L"Processing GPU (applies on next start)", fTiny_, pal::Text3);
    Txt({ mx + Dp(lay::PanelPad), y + Dp(78), mx + mw - Dp(lay::PanelPad), y + Dp(91) },
        L"Presentation synchronization", fTiny_, pal::Text3);
    y += Dp(lay::OutputH + lay::Gap);

    // ---- FRAME GENERATION (lsfg-vk style) ----
    panel(y, Dp(lay::FgH), L"FRAME GENERATION");
    {
        const int p = y;
        const int halfGap = Dp(10);
        const int half = (mw - 2 * Dp(lay::PanelPad) - halfGap) / 2;
        caption(mx + Dp(lay::PanelPad), p + Dp(30), half, L"Multiplier");
        caption(mx + Dp(lay::PanelPad) + half + halfGap, p + Dp(30), half, L"Pacing");

        wchar_t v[32];
        const int pct = int(ui_.flowScale * 100.f + 0.5f);
        swprintf_s(v, L"%d%%", pct);
        caption(mx + Dp(lay::PanelPad), p + Dp(82), mw / 2, L"Flow scale");
        Txt({ geo_.slFlowScale.left, p + Dp(82), geo_.slFlowScale.right, p + Dp(98) }, v, fValue_, pal::Text2);
        const float sliderNorm = std::clamp((ui_.flowScale - 0.25f) / 0.75f, 0.0f, 1.0f);
        DrawSlider(geo_.slFlowScale, sliderNorm, hover_ == HIT_SL_FLOW_SCALE || drag_ == HIT_SL_FLOW_SCALE);

        Txt({ mx + Dp(lay::PanelPad), p + Dp(138), geo_.swNeuralHlsl.left - Dp(8), p + Dp(160) },
            L"Neural HLSL (FlowMaskLite)", fLabel_,
            ui_.neuralHlsl ? pal::Text : pal::Text2);
        DrawSwitch(geo_.swNeuralHlsl, ui_.neuralHlsl, hover_ == HIT_SW_NEURAL_HLSL);

        Txt({ mx + Dp(lay::PanelPad), p + Dp(172), geo_.swNeuralPerf.left - Dp(8), p + Dp(194) },
            L"Performance mode (lighter neural model)", fLabel_,
            ui_.neuralPerformance ? pal::Text : pal::Text2);
        DrawSwitch(geo_.swNeuralPerf, ui_.neuralPerformance, hover_ == HIT_SW_NEURAL_PERF);

        Txt({ mx + Dp(lay::PanelPad), p + Dp(206), geo_.swDiagnostics.left - Dp(8), p + Dp(228) },
            L"Save frame / flow diagnostics on stop", fLabel_,
            ui_.captureDiagnostics ? pal::Text : pal::Text2);
        DrawSwitch(geo_.swDiagnostics, ui_.captureDiagnostics, hover_ == HIT_SW_DIAGNOSTICS);
        caption(mx + Dp(lay::PanelPad), p + Dp(245), Dp(116), L"GPU queue (test)");
#if defined(FS_SURFACE_LIVE_AB)
        const bool locked = running_ || countdown_ != 0;
        Txt({ mx + Dp(lay::PanelPad), p + Dp(274), geo_.swSurfaceLiveAb.left - Dp(8), p + Dp(296) },
            locked ? L"Live Surface A/B (locked until Stop)" : L"Live Surface A/B (Balanced x2)",
            fLabel_, locked ? pal::Text3 : surfaceLiveAb_ ? pal::Text : pal::Text2);
        DrawSwitch(geo_.swSurfaceLiveAb, surfaceLiveAb_, !locked && hover_ == HIT_SW_SURFACE_LIVE_AB);
#endif
    }
    y += Dp(lay::FgH + lay::Gap);

    // ---- OVERLAY ----
    panel(y, Dp(lay::OverlayH), L"OVERLAY");
    {
        const int p = y;
        Txt({ mx + Dp(lay::PanelPad), p + Dp(34), geo_.swHud.left - Dp(10), p + Dp(58) },
            L"Show FPS overlay \x00B7 BASE + GENERATED", fLabel_, pal::Text2);
        DrawSwitch(geo_.swHud, ui_.showHud, hover_ == HIT_SW_HUD);
        caption(mx + Dp(lay::PanelPad), p + Dp(73), Dp(110), L"Overlay detail");
        caption(mx + Dp(lay::PanelPad), p + Dp(112), mw - Dp(120), ui_.fgMode == FgMode::Adaptive ? L"Target FPS (0 = refresh)" : L"FPS cap (0 = off)");
    }
}

// ------------------------------------------------------------ interaction --
int MainWindow::HitTest(int x, int y) const {
    if (InR(geo_.scaleBtn, x, y)) return HIT_SCALE;
    if (InR(geo_.plus, x, y))     return HIT_PLUS;
    if (InR(geo_.minus, x, y))    return HIT_MINUS;
    if (InR(geo_.slFlowScale, x, y))   return HIT_SL_FLOW_SCALE;
    if (InR(geo_.swHud, x, y))         return HIT_SW_HUD;
    if (InR(geo_.swDiagnostics, x, y)) return HIT_SW_DIAGNOSTICS;
    if (InR(geo_.swNeuralHlsl, x, y))  return HIT_SW_NEURAL_HLSL;
    if (InR(geo_.swNeuralPerf, x, y))  return HIT_SW_NEURAL_PERF;
#if defined(FS_SURFACE_LIVE_AB)
    if (!running_ && countdown_ == 0 && InR(geo_.swSurfaceLiveAb, x, y))
        return HIT_SW_SURFACE_LIVE_AB;
#endif
    RECT crc{};
    GetClientRect(hwnd_, &crc);                          // same cutoff as PaintSidebar
    for (size_t i = 0; i < geo_.profileRows.size(); ++i) {
        if (presetNameEdit_ && i == 0) continue;
        if (InR(geo_.profileRows[i], x, y))
            return HIT_PROFILE + profileScrollOffset_ + int(i);
    }
    return HIT_NONE;
}

float MainWindow::SliderT(const RECT& track, int x) const {
    const float w = float(track.right - track.left);
    return std::clamp((float(x - track.left)) / w, 0.0f, 1.0f);
}

void MainWindow::SetSliderFromX(int hit, int x) {
    switch (hit) {
    case HIT_SL_FLOW_SCALE: {
        const float raw = 0.25f + 0.75f * SliderT(geo_.slFlowScale, x);
        ui_.flowScale = std::clamp(std::round(raw * 20.0f) / 20.0f, 0.25f, 1.0f);
        break;
    }
    default: return;
    }
    ApplySettingsLive();
    InvalidateRect(hwnd_, nullptr, FALSE);
}

// --------------------------------------------------------------- data glue --
void MainWindow::SyncComboSelections() {
    int gpuSelection = 0; // automatic
    if (ui_.gpuAdapterLuid != 0) {
        for (size_t i = 0; i < gpuAdapters_.size(); ++i) {
            if (gpuAdapters_[i].luid == ui_.gpuAdapterLuid) {
                gpuSelection = static_cast<int>(i + 1);
                break;
            }
        }
    }
    ComboBox_SetCurSel(GetDlgItem(hwnd_, IDC_GPU), gpuSelection);
    ComboBox_SetCurSel(GetDlgItem(hwnd_, IDC_PRESENT_MODE), int(ui_.presentMode));
    ComboBox_SetCurSel(GetDlgItem(hwnd_, IDC_FGMODE), int(ui_.fgMode));
    ComboBox_SetCurSel(GetDlgItem(hwnd_, IDC_PACING), int(ui_.pacingPreset));
    ComboBox_SetCurSel(GetDlgItem(hwnd_, IDC_OVERLAY_MODE), int(ui_.overlayMode));
    const int schedIdx = std::clamp(4 - std::clamp(ui_.gpuSchedulingMode, 1, 4), 0, 3);
    ComboBox_SetCurSel(GetDlgItem(hwnd_, IDC_GPU_SCHED), schedIdx);
    SetDlgItemInt(hwnd_, IDC_FPS_CAP, UINT(std::max(0, ui_.fpsCap)), FALSE);
}

void MainWindow::CollectSettings(Settings& s) const {
    s = ui_;
#if defined(FS_SURFACE_LIVE_AB)
    s.surfaceLiveAb = surfaceLiveAb_;
#endif
    const int gpu = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_GPU));
    const int m = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_FGMODE));
    const int pacing = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_PACING));
    const int overlay = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_OVERLAY_MODE));
    const int schedSel = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_GPU_SCHED));
    const int pm = ComboBox_GetCurSel(GetDlgItem(hwnd_, IDC_PRESENT_MODE));
    s.gpuAdapterLuid = (gpu > 0 && static_cast<size_t>(gpu - 1) < gpuAdapters_.size())
        ? gpuAdapters_[static_cast<size_t>(gpu - 1)].luid : 0;
    if (m >= 0) s.fgMode = FgMode(m);
    if (pacing >= 0) s.pacingPreset = static_cast<PacingPreset>(std::clamp(pacing, 0, 2));
    if (overlay >= 0) s.overlayMode = static_cast<OverlayMode>(std::clamp(overlay, 0, 1));
    if (schedSel >= 0) s.gpuSchedulingMode = std::clamp(4 - schedSel, 1, 4);
    if (pm >= 0) s.presentMode = static_cast<PresentMode>(std::clamp(pm, 0, 2));
    s.fpsCap = int(GetDlgItemInt(hwnd_, IDC_FPS_CAP, nullptr, FALSE));
    s.targetHwnd = nullptr;
}

void MainWindow::ApplySettingsLive() {
    if (building_) return;
    Settings s;
    CollectSettings(s);
    presetDirty_ = true;
    if (Engine::I().Running()) Engine::I().ApplySettings(s);
}

bool MainWindow::SaveCurrentPreset() {
    if (!presetDirty_ || profileNames_.empty()) return true;
    Profile preset{profileNames_[static_cast<size_t>(selProfile_)], {}};
    CollectSettings(preset.settings);
    auto updated = profiles_;
    updated.Upsert(preset);
    if (!updated.Save()) {
        statusText_ = L"Could not save preset changes. See flowscale.log.";
        InvalidateRect(hwnd_, nullptr, FALSE);
        return false;
    }
    profiles_ = std::move(updated);
    presetDirty_ = false;
    return true;
}

Settings MainWindow::LoadPreset(int index) const {
    const auto& name = profileNames_[static_cast<size_t>(index)];
    for (const auto& preset : profiles_.All()) {
        if (_wcsicmp(name.c_str(), preset.name.c_str()) == 0) return preset.settings;
    }
    return BuiltinPresets()[static_cast<size_t>(index)].settings;
}

void MainWindow::RefreshGpuList() {
    HWND combo = GetDlgItem(hwnd_, IDC_GPU);
    if (!combo) return;
    gpuAdapters_ = Device::EnumerateAdapters();
    ComboBox_ResetContent(combo);
    ComboBox_AddString(combo, L"Automatic (prefer NVIDIA discrete GPU)");
    for (const auto& adapter : gpuAdapters_) {
        std::wstring label = adapter.name;
        if (adapter.dedicatedVideoMemory >= (512ull << 20)) {
            const uint64_t gb = (adapter.dedicatedVideoMemory + (512ull << 20)) >> 30;
            label += L"  (" + std::to_wstring(gb) + L" GB VRAM)";
        } else {
            label += L"  (integrated/shared memory)";
        }
        ComboBox_AddString(combo, label.c_str());
    }
    ComboBox_SetCurSel(combo, 0);
    if (gpuAdapters_.empty()) {
        LOGW("No hardware DXGI adapters were enumerated; automatic selection will use the system default");
    } else {
        LOGI("Enumerated %zu hardware GPU adapter(s)", gpuAdapters_.size());
        for (const auto& adapter : gpuAdapters_)
            LOGI("GPU option: %ls (LUID 0x%016llX, vendor 0x%04X)", adapter.name.c_str(),
                 static_cast<unsigned long long>(adapter.luid), adapter.vendorId);
    }
}

void MainWindow::TrackActiveWindow() {
    if (Engine::I().Running() || !hwnd_) return;
    HWND foreground = GetForegroundWindow();
    if (!foreground) return;

    DWORD pid = 0;
    GetWindowThreadProcessId(foreground, &pid);
    if (pid == GetCurrentProcessId()) {
        if (activeTarget_ && !IsWindow(activeTarget_->hwnd)) {
            activeTarget_.reset();
            InvalidateRect(hwnd_, nullptr, FALSE);
        }
        return; // Keep the last external foreground window while using FlowScale.
    }

    if (HWND root = GetAncestor(foreground, GA_ROOT)) foreground = root;
    auto candidate = Engine::DescribeTarget(foreground);
    const bool changed = candidate.has_value() != activeTarget_.has_value() ||
        (candidate && activeTarget_ &&
         (candidate->hwnd != activeTarget_->hwnd || candidate->title != activeTarget_->title ||
          candidate->exe != activeTarget_->exe));
    if (!changed) return;
    activeTarget_ = std::move(candidate);
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void MainWindow::RefreshProfileRows() {
    profileNames_.clear();
    for (const auto& preset : BuiltinPresets()) profileNames_.push_back(preset.name);
    for (const auto& p : profiles_.All()) {
        const auto alreadyListed = std::any_of(profileNames_.begin(), profileNames_.end(),
            [&](const std::wstring& name) { return _wcsicmp(name.c_str(), p.name.c_str()) == 0; });
        if (!alreadyListed) profileNames_.push_back(p.name);
    }
    if (selProfile_ >= int(profileNames_.size())) selProfile_ = 0;
    Layout();
}

void MainWindow::SelectProfile(int idx) {
    if (idx < 0 || idx >= int(profileNames_.size())) return;
    if (!SaveCurrentPreset()) return;
    selProfile_ = idx;
    ui_ = LoadPreset(idx);
    ui_.targetHwnd = nullptr;
    ui_.targetTitle.clear();
    ui_.targetExe.clear();
    const int visible = std::max(1, int(geo_.profileRows.size()));
    if (selProfile_ < profileScrollOffset_) profileScrollOffset_ = selProfile_;
    else if (selProfile_ >= profileScrollOffset_ + visible)
        profileScrollOffset_ = selProfile_ - visible + 1;
    Layout();
    building_ = true;
    SyncComboSelections();
    building_ = false;
    if (Engine::I().Running()) {
        Settings settings;
        CollectSettings(settings);
        Engine::I().ApplySettings(settings);
    }
    statusText_ = L"Preset loaded: " + profileNames_[static_cast<size_t>(idx)];
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void MainWindow::BeginSavePreset() {
    if (presetNameEdit_) {
        SetFocus(presetNameEdit_);
        return;
    }
    if (geo_.profileRows.empty() || !SaveCurrentPreset()) return;
    const RECT& r = geo_.profileRows.front();
    presetNameEdit_ = CreateWindowExW(0, L"EDIT", L"My preset",
        WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | ES_AUTOHSCROLL,
        r.left, r.top, r.right - r.left, r.bottom - r.top, hwnd_,
        reinterpret_cast<HMENU>(static_cast<intptr_t>(IDC_PRESET_NAME)), inst_, nullptr);
    if (!presetNameEdit_) {
        statusText_ = L"Could not open preset name field";
        return;
    }
    SendMessageW(presetNameEdit_, WM_SETFONT, reinterpret_cast<WPARAM>(gfont_), TRUE);
    SetWindowTheme(presetNameEdit_, L"DarkMode_Explorer", nullptr);
    SetWindowLongPtrW(presetNameEdit_, GWLP_USERDATA,
        SetWindowLongPtrW(presetNameEdit_, GWLP_WNDPROC,
                          reinterpret_cast<LONG_PTR>(PresetNameEditProc)));
    SetFocus(presetNameEdit_);
    SendMessageW(presetNameEdit_, EM_SETSEL, 0, -1);
    statusText_ = L"Name the preset and press Enter (Esc cancels)";
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void MainWindow::CommitSavePreset() {
    if (!presetNameEdit_) return;
    const int length = GetWindowTextLengthW(presetNameEdit_);
    std::wstring name(static_cast<size_t>(std::max(0, length)) + 1, L'\0');
    if (length > 0) GetWindowTextW(presetNameEdit_, name.data(), length + 1);
    name.resize(static_cast<size_t>(std::max(0, length)));
    name = TrimPresetName(std::move(name));
    if (name.empty()) {
        statusText_ = L"Preset name cannot be empty";
        SetFocus(presetNameEdit_);
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }

    const std::wstring baseName = name;
    auto nameTaken = [&](const std::wstring& candidate) {
        for (const auto& preset : BuiltinPresets())
            if (_wcsicmp(candidate.c_str(), preset.name) == 0) return true;
        for (const auto& preset : profiles_.All())
            if (_wcsicmp(candidate.c_str(), preset.name.c_str()) == 0) return true;
        return false;
    };
    for (unsigned suffix = 2; nameTaken(name); ++suffix)
        name = baseName + L" (" + std::to_wstring(suffix) + L")";

    if (!SaveCurrentPreset()) return;
    Profile p;
    p.name = name;
    CollectSettings(p.settings);
    p.settings.targetHwnd = nullptr;
    p.settings.targetTitle.clear();
    p.settings.targetExe.clear();
    profiles_.Upsert(p);
    if (!profiles_.Save()) {
        profiles_.Erase(p.name);
        statusText_ = L"Could not save preset. See flowscale.log.";
        SetFocus(presetNameEdit_);
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    DestroyWindow(presetNameEdit_);
    presetNameEdit_ = nullptr;
    RefreshProfileRows();
    selProfile_ = int(profileNames_.size()) - 1;
    const int visible = std::max(1, int(geo_.profileRows.size()));
    if (selProfile_ >= profileScrollOffset_ + visible)
        profileScrollOffset_ = selProfile_ - visible + 1;
    Layout();
    statusText_ = L"Preset saved: " + p.name;
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void MainWindow::CancelSavePreset() {
    if (presetNameEdit_) {
        DestroyWindow(presetNameEdit_);
        presetNameEdit_ = nullptr;
    }
    statusText_ = L"Preset save cancelled";
    InvalidateRect(hwnd_, nullptr, FALSE);
}

void MainWindow::DeleteSelectedProfile() {
    if (selProfile_ < int(kBuiltinPresetCount)) {
        statusText_ = L"Built-in presets cannot be deleted";
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    if (selProfile_ >= int(profileNames_.size())) return;
    if (!SaveCurrentPreset()) return;
    const std::wstring deletedName = profileNames_[static_cast<size_t>(selProfile_)];
    auto updated = profiles_;
    if (!updated.Erase(deletedName) || !updated.Save()) {
        statusText_ = L"Could not delete preset";
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    profiles_ = std::move(updated);
    profileScrollOffset_ = 0;
    RefreshProfileRows();
    SelectProfile(0);
    statusText_ = L"Preset deleted: " + deletedName;
    InvalidateRect(hwnd_, nullptr, FALSE);
}

// ------------------------------------------------------- start/stop + status --
void MainWindow::BeginCountdown() {
    TrackActiveWindow();
    if (!activeTarget_ || !IsWindow(activeTarget_->hwnd)) {
        statusText_ = L"Activate the app you want to capture first";
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    startFailed_ = false;
    countdown_ = 2;                                      // 2 s to switch to the tracked app if needed
    SetTimer(hwnd_, kTimerCount, 1000, nullptr);
    UpdateStatus();
}

void MainWindow::CancelCountdown(const wchar_t* why) {
    KillTimer(hwnd_, kTimerCount);
    countdown_ = 0;
    if (why) statusText_ = why;
    UpdateStatus();
}

void MainWindow::CountTick() {
    TrackActiveWindow();
    --countdown_;
    if (countdown_ <= 0) {
        KillTimer(hwnd_, kTimerCount);
        countdown_ = 0;
        StartEngine();
    }
    InvalidateRect(hwnd_, nullptr, FALSE);
    UpdateStatus();
}

void MainWindow::StartEngine() {
    TrackActiveWindow();
    if (!activeTarget_ || !IsWindow(activeTarget_->hwnd)) {
        statusText_ = L"No active app to capture — activate one and retry";
        InvalidateRect(hwnd_, nullptr, FALSE);
        return;
    }
    Settings s;
    CollectSettings(s);
    if (!Engine::I().Start(activeTarget_->hwnd, s)) {
        startFailed_ = true;
        statusText_ = L"Start failed \x2014 open %LOCALAPPDATA%\\FlowScale\\flowscale.log";
        UpdateStatus();
        return;
    }
    startFailed_ = false;
    UpdateStatus();
}

void MainWindow::StopEngine() {
    Engine::I().Stop();
    startFailed_ = false;
    UpdateStatus();
}

void MainWindow::UpdateStatus() {
    running_ = Engine::I().Running();
    if (HWND gpu = GetDlgItem(hwnd_, IDC_GPU)) EnableWindow(gpu, running_ ? FALSE : TRUE);
    if (HWND gs = GetDlgItem(hwnd_, IDC_GPU_SCHED)) EnableWindow(gs, running_ ? FALSE : TRUE);
    if (countdown_ > 0) {
        statusText_ = L"Starting in " + std::to_wstring(countdown_)
                    + L" \x2014 switch to the app to capture (click SCALE to cancel)";
    } else if (running_) {
        startFailed_ = false;
        const HudState h = Engine::I().stats.Snapshot();
        wchar_t buf[160];
        swprintf_s(buf, L"Running \x00B7 in %.0f fps \x00B7 generated %.0f fps \x00B7 p50 %.1f ms",
                   double(h.srcFps), double(h.genFps), double(h.latencyP50));
        statusText_ = buf;
    } else if (!startFailed_) {
        statusText_ = L"Stopped \x00B7 activate an app, adjust, then SCALE (2 s head-start)";
    }
    InvalidateRect(hwnd_, nullptr, FALSE);
}


} // namespace fs
