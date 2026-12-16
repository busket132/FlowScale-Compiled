#include "gfx/Device.h"
#include "util/Log.h"
#include <dxgi1_2.h>
#include <algorithm>
#include <vector>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

namespace fs {
namespace {

uint64_t PackLuid(const LUID& luid) {
    return (uint64_t(static_cast<uint32_t>(luid.HighPart)) << 32) | uint64_t(luid.LowPart);
}

int AdapterRank(const DXGI_ADAPTER_DESC1& d) {
    if (d.VendorId == 0x10DE) return 0; // NVIDIA
    if (d.VendorId == 0x1002 && d.DedicatedVideoMemory >= (512ull << 20)) return 1;
    if (d.DedicatedVideoMemory >= (512ull << 20)) return 2;
    return 3;
}

struct Candidate {
    CPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
};

std::vector<Candidate> EnumerateCandidates() {
    std::vector<Candidate> candidates;
    CPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())))) return candidates;
    for (UINT i = 0;; ++i) {
        CPtr<IDXGIAdapter1> adapter;
        const HRESULT hr = factory->EnumAdapters1(i, adapter.GetAddressOf());
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr) || !adapter) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        candidates.push_back({ std::move(adapter), desc });
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        const int ra = AdapterRank(a.desc), rb = AdapterRank(b.desc);
        if (ra != rb) return ra < rb;
        return a.desc.DedicatedVideoMemory > b.desc.DedicatedVideoMemory;
    });
    return candidates;
}

} // namespace

std::vector<GpuAdapterInfo> Device::EnumerateAdapters() {
    std::vector<GpuAdapterInfo> result;
    for (const auto& c : EnumerateCandidates()) {
        GpuAdapterInfo info;
        info.luid = PackLuid(c.desc.AdapterLuid);
        info.name = c.desc.Description;
        info.vendorId = c.desc.VendorId;
        info.deviceId = c.desc.DeviceId;
        info.dedicatedVideoMemory = static_cast<uint64_t>(c.desc.DedicatedVideoMemory);
        result.push_back(std::move(info));
    }
    return result;
}

bool Device::Init(bool debugLayer, uint64_t preferredLuid) {
    Shutdown();
    UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    if (debugLayer) flags |= D3D11_CREATE_DEVICE_DEBUG;

    D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0
    };

    auto candidates = EnumerateCandidates();
    if (preferredLuid != 0) {
        const auto it = std::find_if(candidates.begin(), candidates.end(), [&](const Candidate& c) {
            return PackLuid(c.desc.AdapterLuid) == preferredLuid;
        });
        if (it == candidates.end()) {
            LOGE("Requested GPU LUID 0x%016llX is no longer available",
                 static_cast<unsigned long long>(preferredLuid));
            return false;
        }
        Candidate selected = std::move(*it);
        candidates.clear();
        candidates.push_back(std::move(selected));
    }

    CPtr<ID3D11Device> dev;
    CPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL got{};
    HRESULT lastHr = E_FAIL;
    bool created = false;

    auto tryCreate = [&](IDXGIAdapter* adapter, const wchar_t* label) {
        UINT attemptFlags = flags;
        for (int attempt = 0; attempt < (debugLayer ? 2 : 1); ++attempt) {
            dev.Reset();
            ctx.Reset();
            got = {};
            lastHr = D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, nullptr, attemptFlags,
                                       levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
                                       dev.GetAddressOf(), &got, ctx.GetAddressOf());
            if (SUCCEEDED(lastHr)) {
                LOGI("D3D11 selected adapter %ls (FL 0x%04X)", label, got);
                return true;
            }
            if (attempt == 0 && debugLayer) {
                attemptFlags &= ~D3D11_CREATE_DEVICE_DEBUG;
                LOGW("D3D debug layer unavailable for %ls; retrying without it", label);
            }
        }
        LOGW("D3D11CreateDevice failed for %ls: 0x%08lX", label, (unsigned long)lastHr);
        return false;
    };

    for (const auto& candidate : candidates) {
        if (tryCreate(candidate.adapter.Get(), candidate.desc.Description)) {
            created = true;
            break;
        }
        if (preferredLuid != 0) break; // an explicit choice must not silently change GPUs
    }

    if (!created && preferredLuid == 0) {
        // Last-resort system default if DXGI enumeration was unavailable.
        UINT attemptFlags = flags;
        for (int attempt = 0; attempt < (debugLayer ? 2 : 1); ++attempt) {
            dev.Reset(); ctx.Reset(); got = {};
            lastHr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, attemptFlags,
                                       levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
                                       dev.GetAddressOf(), &got, ctx.GetAddressOf());
            if (SUCCEEDED(lastHr)) { created = true; break; }
            if (attempt == 0 && debugLayer) attemptFlags &= ~D3D11_CREATE_DEVICE_DEBUG;
        }
    }
    if (!created) {
        LOGE("D3D11CreateDevice failed: 0x%08lX", (unsigned long)lastHr);
        return false;
    }

    dev_ = std::move(dev);
    ctx_ = std::move(ctx);

    CPtr<IDXGIDevice> dxgiDev;
    if (SUCCEEDED(dev_.As(&dxgiDev))) {
        int grantedPrio = 0;
        for (int p : {7, 5, 3}) {
            if (SUCCEEDED(dxgiDev->SetGPUThreadPriority(p))) {
                grantedPrio = p;
                break;
            }
        }
        if (grantedPrio > 0) {
            LOGI("D3D11 GPU thread priority set to +%d (preempts 3D game queue)", grantedPrio);
        } else {
            LOGW("D3D11 SetGPUThreadPriority failed (running at default priority 0)");
        }
        CPtr<IDXGIAdapter> baseAdapter;
        if (SUCCEEDED(dxgiDev->GetAdapter(baseAdapter.GetAddressOf())) && baseAdapter)
            baseAdapter.As(&adapter_);
        if (adapter_) {
            CPtr<IDXGIFactory2> f;
            if (SUCCEEDED(adapter_->GetParent(IID_PPV_ARGS(f.GetAddressOf()))))
                factory_ = std::move(f);
        }
    }

    LOGI("D3D11 device ready (FL 0x%04X, adapter %ls, LUID 0x%016llX)",
         got, AdapterName().c_str(), static_cast<unsigned long long>(AdapterLuid()));
    return true;
}

void Device::Shutdown() {
    if (ctx_) ctx_->ClearState();
    ctx_.Reset();
    dev_.Reset();
    adapter_.Reset();
    factory_.Reset();
}

CPtr<ID3D11Texture2D> Device::CreateTexture(uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                                            UINT bind, D3D11_USAGE usage) {
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w; d.Height = h; d.MipLevels = 1; d.ArraySize = 1;
    d.Format = fmt; d.SampleDesc.Count = 1; d.Usage = usage; d.BindFlags = bind;
    if (usage == D3D11_USAGE_STAGING) { d.CPUAccessFlags = D3D11_CPU_ACCESS_READ; d.BindFlags = 0; }
    CPtr<ID3D11Texture2D> tex;
    ThrowIfFailed(dev_->CreateTexture2D(&d, nullptr, tex.GetAddressOf()), "CreateTexture2D");
    return tex;
}

CPtr<ID3D11Buffer> Device::CreateConstantBuffer(size_t bytes) {
    bytes = (bytes + 15) & ~size_t(15);
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = static_cast<UINT>(bytes); d.Usage = D3D11_USAGE_DYNAMIC;
    d.BindFlags = D3D11_BIND_CONSTANT_BUFFER; d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    CPtr<ID3D11Buffer> buf;
    ThrowIfFailed(dev_->CreateBuffer(&d, nullptr, buf.GetAddressOf()), "CreateBuffer(cbuf)");
    return buf;
}

CPtr<ID3D11SamplerState> Device::CreateSampler(bool linear, bool clamp) {
    D3D11_SAMPLER_DESC s{};
    s.Filter = linear ? D3D11_FILTER_MIN_MAG_MIP_LINEAR : D3D11_FILTER_MIN_MAG_MIP_POINT;
    s.AddressU = s.AddressV = s.AddressW = clamp ? D3D11_TEXTURE_ADDRESS_CLAMP : D3D11_TEXTURE_ADDRESS_WRAP;
    s.ComparisonFunc = D3D11_COMPARISON_NEVER; s.MaxLOD = D3D11_FLOAT32_MAX;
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

uint64_t Device::AdapterLuid() const {
    if (!adapter_) return 0;
    DXGI_ADAPTER_DESC1 d{};
    if (FAILED(adapter_->GetDesc1(&d))) return 0;
    return PackLuid(d.AdapterLuid);
}

bool Device::IsIntegratedGpu() const {
    if (!adapter_) return false;
    DXGI_ADAPTER_DESC1 d{};
    if (FAILED(adapter_->GetDesc1(&d))) return false;
    return d.VendorId == 0x8086 || d.DedicatedVideoMemory < (512ull << 20);
}

} // namespace fs
