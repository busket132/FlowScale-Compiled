// FlowScale — D3D11 device wrapper (single device shared by capture/present/passes).
#pragma once
#include "util/Common.h"
#include <vector>

namespace fs {

struct GpuAdapterInfo {
    uint64_t luid = 0;
    std::wstring name;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint64_t dedicatedVideoMemory = 0;
};

class Device {
public:
    // preferredLuid=0 selects automatically (NVIDIA dGPU first, then other dGPUs).
    bool Init(bool debugLayer, uint64_t preferredLuid = 0);
    void Shutdown();
    bool IsValid() const { return dev_ != nullptr; }

    ID3D11Device*        Dev()  const { return dev_.Get(); }
    ID3D11DeviceContext* Ctx()  const { return ctx_.Get(); }
    IDXGIFactory2*       Factory() const { return factory_.Get(); }
    IDXGIAdapter1*       Adapter() const { return adapter_.Get(); }

    CPtr<ID3D11Texture2D> CreateTexture(uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                                        UINT bind, D3D11_USAGE usage = D3D11_USAGE_DEFAULT);
    CPtr<ID3D11Buffer>    CreateConstantBuffer(size_t bytes);
    CPtr<ID3D11SamplerState> CreateSampler(bool linear, bool clamp = true);

    std::wstring AdapterName() const;
    uint64_t AdapterLuid() const;
    bool IsIntegratedGpu() const;
    static std::vector<GpuAdapterInfo> EnumerateAdapters();

private:
    CPtr<ID3D11Device>        dev_;
    CPtr<ID3D11DeviceContext> ctx_;
    CPtr<IDXGIAdapter1>       adapter_;
    CPtr<IDXGIFactory2>       factory_;
};

} // namespace fs
