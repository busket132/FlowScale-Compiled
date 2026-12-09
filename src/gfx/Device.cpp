#include "gfx/Device.h"
#include "util/Log.h"
#include <dxgi1_2.h>
#include <algorithm>
#include <vector>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

namespace fs {

bool Device::Init(bool debugLayer) {
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    if (debugLayer) flags |= D3D11_CREATE_DEVICE_DEBUG;

    D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0
    };

    // Enumerate adapters and prefer a discrete GPU. D3D11CreateDevice(nullptr,
    // HARDWARE, ...) chooses the Windows default adapter, which is commonly the
    // Intel iGPU on Optimus laptops even when an NVIDIA dGPU is available.
    struct Candidate {
        CPtr<IDXGIAdapter1> adapter;
        DXGI_ADAPTER_DESC1 desc{};
    };
    std::vector<Candidate> candidates;
    CPtr<IDXGIFactory1> enumFactory;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(enumFactory.GetAddressOf())))) {
        for (UINT i = 0;; ++i) {
            CPtr<IDXGIAdapter1> adapter;
            const HRESULT enumHr = enumFactory->EnumAdapters1(i, adapter.GetAddressOf());
            if (enumHr == DXGI_ERROR_NOT_FOUND) break;
            if (FAILED(enumHr) || !adapter) continue;

            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adapter->GetDesc1(&desc))) continue;
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            candidates.push_back({ std::move(adapter), desc });
        }
    }

    // NVIDIA first (the primary target hardware for FlowScale), then other
    // discrete adapters by dedicated VRAM, then integrated adapters.
    auto rank = [](const DXGI_ADAPTER_DESC1& d) {
        if (d.VendorId == 0x10DE) return 0; // NVIDIA
        if (d.VendorId == 0x1002 && d.DedicatedVideoMemory >= (512ull << 20)) return 1; // AMD dGPU
        if (d.DedicatedVideoMemory >= (512ull << 20)) return 2; // other dGPU
        return 3; // integrated / low-memory adapter
    };
    std::stable_sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
        const int ra = rank(a.desc), rb = rank(b.desc);
        if (ra != rb) return ra < rb;
        return a.desc.DedicatedVideoMemory > b.desc.DedicatedVideoMemory;
    });

    CPtr<ID3D11Device> dev;
    CPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL got{};
    HRESULT hr = E_FAIL;
    bool created = false;

    auto tryCreate = [&](IDXGIAdapter* adapter, D3D_DRIVER_TYPE driverType, const wchar_t* label) {
        UINT attemptFlags = flags;
        for (int attempt = 0; attempt < (debugLayer ? 2 : 1); ++attempt) {
            dev.Reset();
            ctx.Reset();
            got = {};
            hr = D3D11CreateDevice(adapter, driverType, nullptr, attemptFlags,
                                   levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
                                   dev.GetAddressOf(), &got, ctx.GetAddressOf());
            if (SUCCEEDED(hr)) {
                LOGI("D3D11 selected adapter candidate %ls (FL 0x%04X)", label, got);
                return true;
            }
            if (attempt == 0 && debugLayer) {
                attemptFlags &= ~D3D11_CREATE_DEVICE_DEBUG;
                LOGW("D3D debug layer unavailable for %ls; retrying without it", label);
            }
        }
        LOGW("D3D11CreateDevice failed for %ls: 0x%08lX", label, (unsigned long)hr);
        return false;
    };

    for (const auto& candidate : candidates) {
        if (tryCreate(candidate.adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN,
                      candidate.desc.Description)) {
            created = true;
            break;
        }
    }

    // If explicit adapter creation failed (or enumeration was unavailable),
    // retain a safe fallback to the system-selected hardware adapter.
    if (!created) {
        if (!tryCreate(nullptr, D3D_DRIVER_TYPE_HARDWARE, L"system default hardware adapter")) {
            LOGE("D3D11CreateDevice failed 0x%08lX", (unsigned long)hr);
            return false;
        }
    }

    dev_ = std::move(dev);
    ctx_ = std::move(ctx);

    CPtr<IDXGIDevice> dxgiDev;
    if (SUCCEEDED(dev_.As(&dxgiDev))) {
        CPtr<IDXGIAdapter> baseAdapter;
        if (SUCCEEDED(dxgiDev->GetAdapter(baseAdapter.GetAddressOf())) && baseAdapter)
            baseAdapter.As(&adapter_);
        if (adapter_) {
            CPtr<IDXGIFactory2> f;
            adapter_->GetParent(IID_PPV_ARGS(f.GetAddressOf()));
            factory_ = std::move(f);
        }
    }

    LOGI("D3D11 device ready (FL 0x%04X, adapter %ls)", got, AdapterName().c_str());
    return true;
}

CPtr<ID3D11Texture2D> Device::CreateTexture(uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                                            UINT bind, D3D11_USAGE usage) {
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w; d.Height = h; d.MipLevels = 1; d.ArraySize = 1;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Usage = usage;
    d.BindFlags = bind;
    if (usage == D3D11_USAGE_STAGING) { d.CPUAccessFlags = D3D11_CPU_ACCESS_READ; d.BindFlags = 0; }

    CPtr<ID3D11Texture2D> tex;
    ThrowIfFailed(dev_->CreateTexture2D(&d, nullptr, tex.GetAddressOf()), "CreateTexture2D");
    return tex;
}

CPtr<ID3D11Buffer> Device::CreateConstantBuffer(size_t bytes) {
    bytes = (bytes + 15) & ~size_t(15);       // 16-byte alignment
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = static_cast<UINT>(bytes);
    d.Usage = D3D11_USAGE_DYNAMIC;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    CPtr<ID3D11Buffer> buf;
    ThrowIfFailed(dev_->CreateBuffer(&d, nullptr, buf.GetAddressOf()), "CreateBuffer(cbuf)");
    return buf;
}

CPtr<ID3D11SamplerState> Device::CreateSampler(bool linear, bool clamp) {
    D3D11_SAMPLER_DESC s{};
    s.Filter = linear ? D3D11_FILTER_MIN_MAG_MIP_LINEAR : D3D11_FILTER_MIN_MAG_MIP_POINT;
    s.AddressU = s.AddressV = s.AddressW = clamp ? D3D11_TEXTURE_ADDRESS_CLAMP : D3D11_TEXTURE_ADDRESS_WRAP;
    s.ComparisonFunc = D3D11_COMPARISON_NEVER;
    s.MaxLOD = D3D11_FLOAT32_MAX;
    CPtr<ID3D11SamplerState> st;
    ThrowIfFailed(dev_->CreateSamplerState(&s, st.GetAddressOf()), "CreateSamplerState");
    return st;
}

std::wstring Device::AdapterName() const {
    if (!adapter_) return L"<unknown>";
    DXGI_ADAPTER_DESC1 d{};
    if (FAILED(adapter_->GetDesc1(&d))) return L"<unknown>";
    return d.Description;
}

} // namespace fs
