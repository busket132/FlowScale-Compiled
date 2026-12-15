// Compare the two runtime SM5 shaders on WARP. No game, capture, or GPU required.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

using Microsoft::WRL::ComPtr;

static bool Check(HRESULT hr, const char* stage) {
    if (SUCCEEDED(hr)) return true;
    std::cerr << stage << ": HRESULT 0x" << std::hex
              << static_cast<unsigned long>(hr) << '\n';
    return false;
}

static bool Load(ID3D11Device* dev, const std::filesystem::path& shader,
                 ComPtr<ID3D11ComputeShader>& result) {
    ComPtr<ID3DBlob> code, errors;
    const auto hr = D3DCompileFromFile(shader.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
        "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
        code.GetAddressOf(), errors.GetAddressOf());
    if (!Check(hr, "D3DCompileFromFile")) {
        if (errors) std::cerr << static_cast<const char*>(errors->GetBufferPointer()) << '\n';
        return false;
    }
    return Check(dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr,
                 result.GetAddressOf()), "CreateComputeShader");
}

static bool Run(ID3D11Device* dev, ID3D11DeviceContext* ctx,
                const std::array<ComPtr<ID3D11ComputeShader>,2>& shaders,
                UINT w, UINT h, UINT gridStep, unsigned pattern) {
    std::array<ComPtr<ID3D11ShaderResourceView>,8> inputs;
    std::array<ID3D11ShaderResourceView*,8> srvs{};
    std::mt19937 rng(47404u+pattern);
    for (UINT level=0;level<4;++level) {
        const UINT lw=std::max(1u,w>>(4-level)), lh=std::max(1u,h>>(4-level));
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width=lw; desc.Height=lh; desc.MipLevels=desc.ArraySize=1;
        desc.Format=DXGI_FORMAT_R8_UNORM; desc.SampleDesc.Count=1;
        desc.Usage=D3D11_USAGE_IMMUTABLE; desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        const auto size=static_cast<size_t>(lw)*lh;
        std::vector<std::uint8_t> a(size), b(size);
        for (auto& pixel:a) pixel=pattern==0 ? 109u : static_cast<std::uint8_t>(rng());
        for (UINT y=0;y<lh;++y) for (UINT x=0;x<lw;++x)
            b[static_cast<size_t>(y)*lw+x]=pattern==2 ? static_cast<std::uint8_t>(rng())
                : a[static_cast<size_t>(y ? y-1 : 0)*lw+(x>=3 ? x-3 : 0)];
        for (UINT side=0;side<2;++side) {
            const D3D11_SUBRESOURCE_DATA data{side==0 ? a.data() : b.data(),lw,0};
            ComPtr<ID3D11Texture2D> tex;
            const auto idx=2*level+side;
            if (!Check(dev->CreateTexture2D(&desc,&data,tex.GetAddressOf()),"luma texture") ||
                !Check(dev->CreateShaderResourceView(tex.Get(),nullptr,inputs[idx].GetAddressOf()),"luma SRV"))
                return false;
            srvs[idx]=inputs[idx].Get();
        }
    }

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width=((w+gridStep-1)/gridStep+3)/4;
    desc.Height=((h+gridStep-1)/gridStep+3)/4;
    desc.MipLevels=desc.ArraySize=1; desc.SampleDesc.Count=1;
    desc.Format=DXGI_FORMAT_R16G16B16A16_FLOAT;
    desc.Usage=D3D11_USAGE_DEFAULT; desc.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
    ComPtr<ID3D11Texture2D> result, staged;
    ComPtr<ID3D11UnorderedAccessView> uav;
    if (!Check(dev->CreateTexture2D(&desc,nullptr,result.GetAddressOf()),"result texture") ||
        !Check(dev->CreateUnorderedAccessView(result.Get(),nullptr,uav.GetAddressOf()),"result UAV"))
        return false;
    desc.Usage=D3D11_USAGE_STAGING; desc.BindFlags=0; desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    if (!Check(dev->CreateTexture2D(&desc,nullptr,staged.GetAddressOf()),"readback texture")) return false;
    const size_t rowBytes=static_cast<size_t>(desc.Width)*8u;
    std::vector<std::uint8_t> baseline(rowBytes*desc.Height);
    for (size_t i=0;i<shaders.size();++i) {
        ID3D11UnorderedAccessView* clear=nullptr;
        ctx->CSSetShaderResources(0,static_cast<UINT>(srvs.size()),srvs.data());
        ctx->CSSetShader(shaders[i].Get(),nullptr,0);
        ctx->CSSetUnorderedAccessViews(0,1,uav.GetAddressOf(),nullptr);
        ctx->Dispatch(desc.Width,desc.Height,1);
        ctx->CSSetUnorderedAccessViews(0,1,&clear,nullptr);
        ctx->CopyResource(staged.Get(),result.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        if (!Check(ctx->Map(staged.Get(),0,D3D11_MAP_READ,0,&map),"readback map")) return false;
        bool equal=true;
        for (UINT row=0;row<desc.Height;++row) {
            auto* previous=baseline.data()+rowBytes*row;
            const auto* current=static_cast<const std::uint8_t*>(map.pData)
                +static_cast<size_t>(map.RowPitch)*row;
            if (i==0) std::memcpy(previous,current,rowBytes);
            else if (std::memcmp(previous,current,rowBytes)!=0) equal=false;
        }
        ctx->Unmap(staged.Get(),0);
        if (!equal) {
            std::cerr << "Wide-motion mismatch at " << w << 'x' << h
                      << ", step " << gridStep << ", pattern " << pattern << '\n';
            return false;
        }
    }
    ctx->ClearState();
    return true;
}

int main(int argc, char** argv) {
    if (argc!=2) return 2;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const D3D_FEATURE_LEVEL feature=D3D_FEATURE_LEVEL_11_0;
    if (!Check(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_WARP,nullptr,0,&feature,1,
                D3D11_SDK_VERSION,dev.GetAddressOf(),nullptr,ctx.GetAddressOf()),"WARP device")) return 1;
    const std::filesystem::path dir(argv[1]);
    std::array<ComPtr<ID3D11ComputeShader>,2> shaders;
    if (!Load(dev.Get(),dir/L"wide_motion.hlsl",shaders[0]) ||
        !Load(dev.Get(),dir/L"wide_motion_tiled.hlsl",shaders[1])) return 1;
    for (const auto& wh : {std::array<UINT,2>{37,19}, {561,411}, {2560,1440}}) {
        for (const UINT step : {16u,24u}) for (unsigned pattern=0;pattern<3;++pattern)
            if (!Run(dev.Get(),ctx.Get(),shaders,wh[0],wh[1],step,pattern)) return 1;
    }
    std::cout << "WARP wide-motion parity: 18 cases bit-identical\n";
    return 0;
}
