#include "framegen/FrameGen.h"
#include "util/Common.h"
#include "util/Log.h"
#include "util/Timer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

namespace fs {

static std::wstring FgShaderDir() { return ShaderDir() + L"\\framegen"; }

static void RequireTypedUavFormat(ID3D11Device* device, DXGI_FORMAT format, const char* name) {
    UINT support = 0;
    ThrowIfFailed(device->CheckFormatSupport(format, &support), "CheckFormatSupport(FG UAV)");
    if ((support & D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW) == 0) {
        LOGE("FrameGen requires typed UAV format %s; the selected adapter does not support it", name);
        throw std::runtime_error(std::string("FrameGen unsupported UAV format: ") + name);
    }
}

struct FlowPyramidCb {
    uint32_t lumaSize[2];
    uint32_t flowSize[2];
    int32_t gridStep;
    int32_t levelScale;
    int32_t searchRadius;
    int32_t usePrior;
};
static_assert(sizeof(FlowPyramidCb) == 32, "flow pyramid cbuffer layout drift");

static void UploadFlowPyramidCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb,
                                const FlowPyramidCb& v) {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        memcpy(m.pData, &v, sizeof(v));
        ctx->Unmap(cb, 0);
    }
}



bool FrameGen::CreateGpuTimerRing(GpuTimerRing& ring) {
    D3D11_QUERY_DESC desc{};
    desc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    for (auto& slot : ring) {
        HRESULT hr = dev_->Dev()->CreateQuery(&desc, slot.disjoint.GetAddressOf());
        if (FAILED(hr)) {
            LOGW("D3D11 timestamp queries unavailable (disjoint query 0x%08lX)",
                 static_cast<unsigned long>(hr));
            ring = {};
            return false;
        }
        desc.Query = D3D11_QUERY_TIMESTAMP;
        hr = dev_->Dev()->CreateQuery(&desc, slot.begin.GetAddressOf());
        if (SUCCEEDED(hr))
            hr = dev_->Dev()->CreateQuery(&desc, slot.end.GetAddressOf());
        if (FAILED(hr)) {
            LOGW("D3D11 timestamp queries unavailable (timestamp query 0x%08lX)",
                 static_cast<unsigned long>(hr));
            ring = {};
            return false;
        }
        desc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    }
    return true;
}

void FrameGen::PollGpuTimerRing(GpuTimerRing& ring, float& emaMs) {
    if (!dev_ || !dev_->Ctx()) return;
    auto* ctx = dev_->Ctx();
    for (auto& slot : ring) {
        if (!slot.pending) continue;

        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint{};
        HRESULT hr = ctx->GetData(slot.disjoint.Get(), &disjoint, sizeof(disjoint),
                                  D3D11_ASYNC_GETDATA_DONOTFLUSH);
        if (hr == S_FALSE) continue;
        if (FAILED(hr)) { slot.pending = false; continue; }

        UINT64 begin = 0, end = 0;
        hr = ctx->GetData(slot.begin.Get(), &begin, sizeof(begin), D3D11_ASYNC_GETDATA_DONOTFLUSH);
        if (hr == S_FALSE) continue;
        if (FAILED(hr)) { slot.pending = false; continue; }

        hr = ctx->GetData(slot.end.Get(), &end, sizeof(end), D3D11_ASYNC_GETDATA_DONOTFLUSH);
        if (hr == S_FALSE) continue;
        if (FAILED(hr)) { slot.pending = false; continue; }

        if (!disjoint.Disjoint && disjoint.Frequency != 0 && end >= begin) {
            const double ms = (double(end - begin) * 1000.0) / double(disjoint.Frequency);
            if (std::isfinite(ms) && ms >= 0.0 && ms < 1000.0) {
                emaMs = emaMs <= 0.0f ? static_cast<float>(ms)
                                     : emaMs * 0.80f + static_cast<float>(ms) * 0.20f;
            }
        }
        slot.pending = false;
    }
}

int FrameGen::BeginGpuTimer(GpuTimerRing& ring, float& emaMs) {
    if (!dev_ || !dev_->Ctx()) return -1;
    PollGpuTimerRing(ring, emaMs);
    for (size_t i = 0; i < ring.size(); ++i) {
        auto& slot = ring[i];
        if (slot.pending || !slot.disjoint || !slot.begin || !slot.end) continue;
        dev_->Ctx()->Begin(slot.disjoint.Get());
        dev_->Ctx()->End(slot.begin.Get());
        return static_cast<int>(i);
    }
    return -1; // GPU is more than four samples behind; skip profiling, not rendering.
}

void FrameGen::EndGpuTimer(GpuTimerRing& ring, int slotIndex) {
    if (!dev_ || !dev_->Ctx() || slotIndex < 0 ||
        static_cast<size_t>(slotIndex) >= ring.size()) return;
    auto& slot = ring[static_cast<size_t>(slotIndex)];
    dev_->Ctx()->End(slot.end.Get());
    dev_->Ctx()->End(slot.disjoint.Get());
    slot.pending = true;
}

void FrameGen::BuildYChain(YChain& y) {
    auto makeTex = [&](uint32_t w, uint32_t h, DXGI_FORMAT fmt, UINT bind, CPtr<ID3D11Texture2D>& tex) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = std::max(1u, w); td.Height = std::max(1u, h);
        td.MipLevels = 1; td.ArraySize = 1;
        td.Format = fmt; td.SampleDesc.Count = 1;
        td.BindFlags = bind;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, tex.GetAddressOf()), "fg tex");
    };
    auto makeSrv = [&](ID3D11Texture2D* tex, DXGI_FORMAT fmt, CPtr<ID3D11ShaderResourceView>& srv) {
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = fmt; sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 1;
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(tex, &sd, srv.GetAddressOf()), "fg srv");
    };
    auto makeUav = [&](ID3D11Texture2D* tex, DXGI_FORMAT fmt, CPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = fmt; ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(tex, &ud, uav.GetAddressOf()), "fg uav");
    };

    makeTex(w_, h_, DXGI_FORMAT_B8G8R8A8_UNORM, D3D11_BIND_SHADER_RESOURCE, y.rgba);
    makeSrv(y.rgba.Get(), DXGI_FORMAT_B8G8R8A8_UNORM, y.rgbaSrv);

    const UINT lumaBind = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    const uint32_t halfW = std::max(1u, w_ / 2);
    const uint32_t halfH = std::max(1u, h_ / 2);
    const uint32_t quartW = std::max(1u, halfW / 2);
    const uint32_t quartH = std::max(1u, halfH / 2);
    makeTex(halfW, halfH, DXGI_FORMAT_R8_UNORM, lumaBind, y.half);
    makeTex(quartW, quartH, DXGI_FORMAT_R8_UNORM, lumaBind, y.quart);
    makeSrv(y.half.Get(), DXGI_FORMAT_R8_UNORM, y.halfSrv);
    makeSrv(y.quart.Get(), DXGI_FORMAT_R8_UNORM, y.quartSrv);
    makeUav(y.half.Get(), DXGI_FORMAT_R8_UNORM, y.halfUav);
    makeUav(y.quart.Get(), DXGI_FORMAT_R8_UNORM, y.quartUav);

    uint32_t levelW = quartW;
    uint32_t levelH = quartH;
    for (size_t i = 0; i < y.lower.size(); ++i) {
        levelW = std::max(1u, levelW / 2);
        levelH = std::max(1u, levelH / 2);
        makeTex(levelW, levelH, DXGI_FORMAT_R8_UNORM, lumaBind, y.lower[i]);
        makeSrv(y.lower[i].Get(), DXGI_FORMAT_R8_UNORM, y.lowerSrv[i]);
        makeUav(y.lower[i].Get(), DXGI_FORMAT_R8_UNORM, y.lowerUav[i]);
    }
}

ID3D11ShaderResourceView* FrameGen::LumaSrv(const YChain& y, int level) const {
    if (level <= 0) return y.halfSrv.Get();
    if (level == 1) return y.quartSrv.Get();
    return y.lowerSrv[static_cast<size_t>(std::min(level - 2, kPyramidLevels - 3))].Get();
}

ID3D11UnorderedAccessView* FrameGen::LumaUav(YChain& y, int level) const {
    if (level <= 0) return y.halfUav.Get();
    if (level == 1) return y.quartUav.Get();
    return y.lowerUav[static_cast<size_t>(std::min(level - 2, kPyramidLevels - 3))].Get();
}

uint32_t FrameGen::LumaWidth(int level) const {
    uint32_t value = std::max(1u, w_ / 2);
    for (int i = 0; i < level; ++i) value = std::max(1u, value / 2);
    return value;
}

uint32_t FrameGen::LumaHeight(int level) const {
    uint32_t value = std::max(1u, h_ / 2);
    for (int i = 0; i < level; ++i) value = std::max(1u, value / 2);
    return value;
}

void FrameGen::ComputeYChain(YChain& y) {
    ID3D11DeviceContext* ctx = dev_->Ctx();
    ID3D11UnorderedAccessView* nullUav = nullptr;
    ID3D11ShaderResourceView* nullSrv[1] = { nullptr };

    auto dispatchLuma = [&](CShader& cs, ID3D11ShaderResourceView* srv,
                            CPtr<ID3D11UnorderedAccessView>& uav,
                            uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH) {
        FgCb p{};
        p.srcSize[0] = srcW; p.srcSize[1] = srcH;
        p.dstSize[0] = dstW; p.dstSize[1] = dstH;
        UploadCb(ctx, cb_.Get(), p);
        ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
        ctx->CSSetShaderResources(0, 1, &srv);
        ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
        ctx->CSSetShader(cs.Get(), nullptr, 0);
        ctx->Dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);
        ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
        ctx->CSSetShaderResources(0, 1, nullSrv);
        ctx->CSSetShader(nullptr, nullptr, 0);
    };

    // Generate half-resolution luma directly from the captured RGBA image.
    // This removes the full-resolution luma surface and one full-screen pass.
    const uint32_t halfW = std::max(1u, w_ / 2);
    const uint32_t halfH = std::max(1u, h_ / 2);
    const uint32_t quartW = std::max(1u, halfW / 2);
    const uint32_t quartH = std::max(1u, halfH / 2);
    dispatchLuma(toY_, y.rgbaSrv.Get(), y.halfUav, w_, h_, halfW, halfH);
    dispatchLuma(down2x_, y.halfSrv.Get(), y.quartUav, halfW, halfH, quartW, quartH);
    if (!usePyramidFlow_) return;
    uint32_t srcW = quartW;
    uint32_t srcH = quartH;
    ID3D11ShaderResourceView* srcSrv = y.quartSrv.Get();
    for (int level = 2; level < kPyramidLevels; ++level) {
        const uint32_t dstW = LumaWidth(level);
        const uint32_t dstH = LumaHeight(level);
        ID3D11UnorderedAccessView* dstUav = LumaUav(y, level);
        FgCb p{};
        p.srcSize[0] = srcW; p.srcSize[1] = srcH;
        p.dstSize[0] = dstW; p.dstSize[1] = dstH;
        UploadCb(ctx, cb_.Get(), p);
        ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
        ctx->CSSetShaderResources(0, 1, &srcSrv);
        ctx->CSSetUnorderedAccessViews(0, 1, &dstUav, nullptr);
        ctx->CSSetShader(down2x_.Get(), nullptr, 0);
        ctx->Dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);
        ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
        ctx->CSSetShaderResources(0, 1, nullSrv);
        ctx->CSSetShader(nullptr, nullptr, 0);
        srcW = dstW; srcH = dstH;
        srcSrv = LumaSrv(y, level);
    }
}

void FrameGen::BuildFlowResources() {
    gw_ = std::max(1u, (w_ + gridStep_ - 1) / gridStep_);
    gh_ = std::max(1u, (h_ + gridStep_ - 1) / gridStep_);
    flowA_.Reset(); flowB_.Reset(); flowForward_.Reset();
    flowASrv_.Reset(); flowBSrv_.Reset(); flowForwardSrv_.Reset();
    flowAUav_.Reset(); flowBUav_.Reset(); flowForwardUav_.Reset();
    for (auto& tex : flowPyramid_) tex.Reset();
    for (auto& srv : flowPyramidSrv_) srv.Reset();
    for (auto& uav : flowPyramidUav_) uav.Reset();
    for (auto& tex : flowPyramidConfidence_) tex.Reset();
    for (auto& uav : flowPyramidConfidenceUav_) uav.Reset();
    flowConfidenceDetails_.Reset();
    flowForwardConfidenceDetails_.Reset();
    flowConfidenceDetailsUav_.Reset();

    auto mkFlow = [&](uint32_t width, uint32_t height,
                      CPtr<ID3D11Texture2D>& tex, CPtr<ID3D11ShaderResourceView>& srv,
                      CPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = width; td.Height = height; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, tex.GetAddressOf()), "flow tex");
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 1;
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(tex.Get(), &sd, srv.GetAddressOf()),
                      "flow srv");
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(tex.Get(), &ud, uav.GetAddressOf()),
                      "flow uav");
    };
    mkFlow(gw_, gh_, flowA_, flowASrv_, flowAUav_);
    mkFlow(gw_, gh_, flowB_, flowBSrv_, flowBUav_);
    mkFlow(gw_, gh_, flowForward_, flowForwardSrv_, flowForwardUav_);

    auto mkConfidence = [&](uint32_t width, uint32_t height,
                            CPtr<ID3D11Texture2D>& texture,
                            CPtr<ID3D11UnorderedAccessView>* uav) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = width; td.Height = height; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; td.SampleDesc.Count = 1;
        td.BindFlags = uav ? D3D11_BIND_UNORDERED_ACCESS : 0;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, texture.GetAddressOf()),
                      "flow confidence tex");
        if (uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(texture.Get(), &ud,
                                                                  uav->GetAddressOf()),
                          "flow confidence uav");
        }
    };
    mkConfidence(gw_, gh_, flowConfidenceDetails_, &flowConfidenceDetailsUav_);
    mkConfidence(gw_, gh_, flowForwardConfidenceDetails_, nullptr);

    uint32_t levelW = gw_, levelH = gh_;
    for (int level = 0; level < kPyramidLevels; ++level) {
        if (level > 0) {
            levelW = std::max(1u, (levelW + 1) / 2);
            levelH = std::max(1u, (levelH + 1) / 2);
        }
        mkFlow(levelW, levelH, flowPyramid_[level], flowPyramidSrv_[level],
               flowPyramidUav_[level]);
        mkConfidence(levelW, levelH, flowPyramidConfidence_[level],
                     &flowPyramidConfidenceUav_[level]);
    }
    hasReverseFlow_ = false;
}

bool FrameGen::LoadFlowShaders(bool optimized) {
    const std::wstring dir = FgShaderDir();
    CShader coarse;
    CShader refine;
    const std::wstring coarsePath = dir + (optimized
        ? L"\\flow_coarse_optimized.hlsl" : L"\\flow_coarse.hlsl");
    const std::wstring refinePath = dir + (optimized
        ? L"\\flow_refine_optimized.hlsl" : L"\\flow_refine.hlsl");
    if (!coarse.Compile(dev_->Dev(), coarsePath)) {
        LOGE("FrameGen: failed to load coarse flow shader variant: %s",
             coarse.LastError().c_str());
        return false;
    }
    if (!refine.Compile(dev_->Dev(), refinePath)) {
        LOGE("FrameGen: failed to load refine flow shader variant: %s",
             refine.LastError().c_str());
        return false;
    }

    coarse_ = std::move(coarse);
    refine_ = std::move(refine);
    flowShadersOptimized_ = optimized;
    flowShaderVariantSet_ = true;
    LOGI("FrameGen: loaded %s flow shader variant",
         optimized ? "optimized" : "full-search");
    return true;
}

void FrameGen::RecomputeFlow() {
    ID3D11DeviceContext* ctx = dev_->Ctx();
    ID3D11ShaderResourceView* nullSrv[4] = {};

    auto baseParams = [&](int searchR, int refineR) {
        FgCb p{};
        p.srcSize[0] = w_; p.srcSize[1] = h_;
        p.dstSize[0] = gw_; p.dstSize[1] = gh_;
        p.searchR = searchR; p.refineR = refineR; p.gridStep = gridStep_;
        p.flowClamp = FlowClampPx();
        return p;
    };

    auto computeDirection = [&](const YChain& previous, const YChain& current) {
        // Coarse: quarter-resolution luma -> flowA (xy vector, z confidence, w SAD).
        UploadCb(ctx, cb_.Get(), baseParams(coarseR_, refineR_));
        ID3D11ShaderResourceView* srvs[3] = {
            previous.quartSrv.Get(), current.quartSrv.Get(), nullptr
        };
        ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
        ctx->CSSetShaderResources(0, 2, srvs);
        ID3D11UnorderedAccessView* coarseUavs[2] = {
            flowAUav_.Get(), flowConfidenceDetailsUav_.Get()
        };
        ctx->CSSetUnorderedAccessViews(0, 2, coarseUavs, nullptr);
        ctx->CSSetShader(coarse_.Get(), nullptr, 0);
        ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
        ID3D11UnorderedAccessView* nullTwoUavs[2] = {};
        ctx->CSSetUnorderedAccessViews(0, 2, nullTwoUavs, nullptr);
        ctx->CSSetShaderResources(0, 2, nullSrv);

        // Refine: half-resolution luma + coarse flow -> flowB.
        if (useRefine_) {
            UploadCb(ctx, cb_.Get(), baseParams(coarseR_, refineR_));
            ID3D11ShaderResourceView* refineSrvs[3] = {
                previous.halfSrv.Get(), current.halfSrv.Get(), flowASrv_.Get()
            };
            ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
            ctx->CSSetShaderResources(0, 3, refineSrvs);
            ID3D11UnorderedAccessView* refineUavs[2] = {
                flowBUav_.Get(), flowConfidenceDetailsUav_.Get()
            };
            ctx->CSSetUnorderedAccessViews(0, 2, refineUavs, nullptr);
            ctx->CSSetShader(refine_.Get(), nullptr, 0);
            ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
            ID3D11UnorderedAccessView* nullTwoUavs[2] = {};
            ctx->CSSetUnorderedAccessViews(0, 2, nullTwoUavs, nullptr);
            ctx->CSSetShaderResources(0, 3, nullSrv);
        } else {
            ctx->CopyResource(flowB_.Get(), flowA_.Get());
        }
    };

    auto computePyramidDirection = [&](const YChain& previous, const YChain& current) {
        // The flow grid is halved with each luma level. Coarse estimates remain
        // in source-pixel units and seed a small residual search at the next level.
        std::array<uint32_t, kPyramidLevels> flowWidths{};
        std::array<uint32_t, kPyramidLevels> flowHeights{};
        uint32_t flowW = gw_, flowH = gh_;
        for (int level = 0; level < kPyramidLevels; ++level) {
            if (level > 0) {
                flowW = std::max(1u, (flowW + 1) / 2);
                flowH = std::max(1u, (flowH + 1) / 2);
            }
            flowWidths[level] = flowW;
            flowHeights[level] = flowH;
        }
        for (int level = kPyramidLevels - 1; level >= 0; --level) {
            flowW = flowWidths[level];
            flowH = flowHeights[level];
            const bool usePrior = level + 1 < kPyramidLevels;
            FlowPyramidCb p{};
            p.lumaSize[0] = LumaWidth(level);
            p.lumaSize[1] = LumaHeight(level);
            p.flowSize[0] = flowW;
            p.flowSize[1] = flowH;
            p.gridStep = gridStep_;
            p.levelScale = 2 << level;
            p.searchRadius = usePrior ? std::max(1, refineR_) : coarseR_;
            p.usePrior = usePrior ? 1 : 0;
            UploadFlowPyramidCb(ctx, cb_.Get(), p);

            ID3D11ShaderResourceView* srvs[3] = {
                LumaSrv(previous, level), LumaSrv(current, level),
                usePrior ? flowPyramidSrv_[level + 1].Get() : nullptr
            };
            ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
            ctx->CSSetShaderResources(0, 3, srvs);
            ID3D11UnorderedAccessView* pyramidUavs[2] = {
                flowPyramidUav_[level].Get(), flowPyramidConfidenceUav_[level].Get()
            };
            ctx->CSSetUnorderedAccessViews(0, 2, pyramidUavs, nullptr);
            ctx->CSSetSamplers(0, 1, samLinear_.GetAddressOf());
            ctx->CSSetShader(pyramidFlow_.Get(), nullptr, 0);
            ctx->Dispatch((flowW + 7) / 8, (flowH + 7) / 8, 1);
            ID3D11UnorderedAccessView* nullTwoUavs[2] = {};
            ctx->CSSetUnorderedAccessViews(0, 2, nullTwoUavs, nullptr);
            ctx->CSSetShaderResources(0, 3, nullSrv);
        }

        // The half-resolution pass adds subpixel precision to the finest level.
        UploadCb(ctx, cb_.Get(), baseParams(0, refineR_));
        ID3D11ShaderResourceView* refineSrvs[3] = {
            previous.halfSrv.Get(), current.halfSrv.Get(), flowPyramidSrv_[0].Get()
        };
        ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
        ctx->CSSetShaderResources(0, 3, refineSrvs);
        ID3D11UnorderedAccessView* refineUavs[2] = {
            flowBUav_.Get(), flowConfidenceDetailsUav_.Get()
        };
        ctx->CSSetUnorderedAccessViews(0, 2, refineUavs, nullptr);
        ctx->CSSetShader(refine_.Get(), nullptr, 0);
        ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
        ID3D11UnorderedAccessView* nullTwoUavs[2] = {};
        ctx->CSSetUnorderedAccessViews(0, 2, nullTwoUavs, nullptr);
        ctx->CSSetShaderResources(0, 3, nullSrv);
    };

    // Flow is anchored at the current image and points to the previous one.
    hasReverseFlow_ = false;
    if (usePyramidFlow_) {
        computePyramidDirection(a_, b_);
    } else {
        computeDirection(a_, b_);
    }
    ctx->CopyResource(flowForward_.Get(), flowB_.Get());
    ctx->CopyResource(flowForwardConfidenceDetails_.Get(), flowConfidenceDetails_.Get());

    // Balanced/Quality also estimate reverse flow for occlusion rejection.
    if (useBidirectionalFlow_) {
        if (usePyramidFlow_)
            computePyramidDirection(b_, a_);
        else
            computeDirection(b_, a_);
        hasReverseFlow_ = true;
    }

    ctx->CSSetShader(nullptr, nullptr, 0);
}

bool FrameGen::Init(Device& dev, uint32_t srcW, uint32_t srcH, FgQuality q, float artifactSup) {
    Shutdown();
    if (!srcW || !srcH) {
        LOGE("FrameGen: invalid source dimensions %ux%u", srcW, srcH);
        return false;
    }

    dev_ = &dev;
    w_ = srcW;
    h_ = srcH;
    ApplySettings(q, artifactSup);
    flowGpuMs_ = blendGpuMs_ = 0.0f;
    
    // Try to initialize neural engine for optional acceleration.
    if (neural_.Init()) {
        LOGI("NeuralEngine initialized; mode: %ls", neural_.ProviderName().c_str());
    }
    
    const bool flowTiming = CreateGpuTimerRing(flowTimers_);
    const bool blendTiming = CreateGpuTimerRing(blendTimers_);
    if (!flowTiming || !blendTiming)
        LOGW("GPU timing is partially or fully unavailable; frame generation continues");
    // These formats are written by compute shaders. Query the actual adapter
    // before allocating resources so unsupported formats produce a useful log.
    RequireTypedUavFormat(dev.Dev(), DXGI_FORMAT_R8_UNORM, "R8_UNORM");
    RequireTypedUavFormat(dev.Dev(), DXGI_FORMAT_R16G16B16A16_FLOAT, "R16G16B16A16_FLOAT");
    RequireTypedUavFormat(dev.Dev(), DXGI_FORMAT_R8G8B8A8_UNORM, "R8G8B8A8_UNORM");

    const std::wstring dir = FgShaderDir();
    
    // At 1440p, both Performance and Balanced need the cheaper flow shader
    // path to leave GPU headroom for the captured application. Quality keeps
    // the full-search shader for the larger motion range.
    bool useOptimized = (q != FgQuality::Quality && srcH >= 1440);
    
    if (!toY_.Compile(dev.Dev(), dir + L"\\rgba_to_y.hlsl"))       { Shutdown(); return false; }
    if (!down2x_.Compile(dev.Dev(), dir + L"\\downsample2x.hlsl")) { Shutdown(); return false; }
    if (!pyramidFlow_.Compile(dev.Dev(), dir + L"\\flow_pyramid.hlsl")) { Shutdown(); return false; }
    
    if (!LoadFlowShaders(useOptimized)) { Shutdown(); return false; }
    
    if (!blend_.Compile(dev.Dev(), dir + L"\\warp_blend.hlsl"))    { Shutdown(); return false; }

    cb_        = dev.CreateConstantBuffer(sizeof(FgCb));
    samPoint_  = dev.CreateSampler(false);
    samLinear_ = dev.CreateSampler(true);

    BuildYChain(a_);
    BuildYChain(b_);

    BuildFlowResources();

    // Generated output stays at capture resolution. Presenter performs the
    // optional aspect-preserving bilinear fit when the monitor size differs.
    D3D11_TEXTURE2D_DESC od{};
    od.Width = w_; od.Height = h_; od.MipLevels = 1; od.ArraySize = 1;
    // Use RGBA8 for compute output. BGRA8 is useful for capture/presentation,
    // but is not a portable typed-UAV format for shader writes.
    od.Format = DXGI_FORMAT_R8G8B8A8_UNORM; od.SampleDesc.Count = 1;
    od.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    ThrowIfFailed(dev.Dev()->CreateTexture2D(&od, nullptr, out_.GetAddressOf()), "fg out tex");
    {
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = DXGI_FORMAT_R8G8B8A8_UNORM; ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        ThrowIfFailed(dev.Dev()->CreateUnorderedAccessView(out_.Get(), &ud,
                                                          outUav_.GetAddressOf()), "fg out uav");
    }

    hasPrev_ = hasCur_ = hasOutput_ = false;
    LOGI("FrameGen ready (%ux%u, flow grid %ux%u, coarseR=%d refineR=%d gridStep=%d, "
         "estimator=%s, bidirectional=%s, flowClamp=%.1f px)",
         w_, h_, gw_, gh_, coarseR_, refineR_, gridStep_,
         usePyramidFlow_ ? "coarse-to-fine" : "single-scale",
         useBidirectionalFlow_ ? "yes" : "no", FlowClampPx());
    return true;
}

bool FrameGen::EnsureDiagnosticResources() {
    if (diagnosticMask_ && diagnosticMaskUav_ &&
        diagnosticMetrics_ && diagnosticMetricsUav_) return true;
    if (!dev_ || !dev_->Dev() || !w_ || !h_) return false;

    auto createDiagnosticTarget = [&](DXGI_FORMAT format,
                                      CPtr<ID3D11Texture2D>& texture,
                                      CPtr<ID3D11UnorderedAccessView>& uav,
                                      const char* label) {
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = w_; desc.Height = h_; desc.MipLevels = 1; desc.ArraySize = 1;
        desc.Format = format; desc.SampleDesc.Count = 1;
        desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        HRESULT hr = dev_->Dev()->CreateTexture2D(&desc, nullptr, texture.GetAddressOf());
        if (FAILED(hr)) {
            LOGW("Frame diagnostics: cannot allocate %s texture (0x%08lX)",
                 label, static_cast<unsigned long>(hr));
            return false;
        }
        D3D11_UNORDERED_ACCESS_VIEW_DESC viewDesc{};
        viewDesc.Format = format;
        viewDesc.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        hr = dev_->Dev()->CreateUnorderedAccessView(texture.Get(), &viewDesc,
                                                    uav.GetAddressOf());
        if (FAILED(hr)) {
            LOGW("Frame diagnostics: cannot create %s UAV (0x%08lX)",
                 label, static_cast<unsigned long>(hr));
            texture.Reset();
            return false;
        }
        return true;
    };

    if (!createDiagnosticTarget(DXGI_FORMAT_R8G8B8A8_UNORM,
                                diagnosticMask_, diagnosticMaskUav_, "decision mask") ||
        !createDiagnosticTarget(DXGI_FORMAT_R16G16B16A16_FLOAT,
                                diagnosticMetrics_, diagnosticMetricsUav_, "decision metrics")) {
        diagnosticMask_.Reset(); diagnosticMaskUav_.Reset();
        diagnosticMetrics_.Reset(); diagnosticMetricsUav_.Reset();
        return false;
    }
    return true;
}

void FrameGen::ApplySettings(FgQuality q, float artifactSup) {
    const int previousGridStep = gridStep_;
    const bool previouslyUsedPyramidFlow = usePyramidFlow_;
    // High-resolution tuning keeps extra motion range in Balanced while
    // reducing the search cost compared with full-search Quality.
    const bool isHighResolution = (w_ >= 2560 && h_ >= 1440);
    const bool isAggressiveMode = (q == FgQuality::Performance && isHighResolution);
    
    switch (q) {
    case FgQuality::Performance:
        if (isAggressiveMode) {
            // At 1440p, the half-resolution refinement pass was the largest
            // avoidable part of this preset. A 32px flow grid also cuts the
            // number of flow vectors by about 44% versus the 24px grid.
            // Balanced and Quality retain the denser/refined paths.
            coarseR_ = 3; refineR_ = 0; useRefine_ = false; gridStep_ = 32;
        } else {
            // Standard performance: 7x7 coarse search, no refinement
            coarseR_ = 3; refineR_ = 0; useRefine_ = false; gridStep_ = 20;
        }
        break;
    case FgQuality::Balanced:
        // On 1440p, optimized flow searches a 9x9 area (radius 4), between
        // Performance's 7x7 and full-search Balanced's former 11x11.
        coarseR_ = isHighResolution ? 4 : 5;
        refineR_ = 1; useRefine_ = true; gridStep_ = 24;
        break;
    case FgQuality::Quality:
        coarseR_ = 7; refineR_ = 2; useRefine_ = true; gridStep_ = 20;
        break;
    }
    // Balanced and Quality use the existing coarse-to-fine pyramid and a
    // reverse field for forward/backward consistency. Performance stays on
    // the lower-cost single-scale, one-direction path.
    const bool useRobustFlow = q != FgQuality::Performance;
    if (useRobustFlow != useBidirectionalFlow_)
        hasReverseFlow_ = false;
    useBidirectionalFlow_ = useRobustFlow;
    usePyramidFlow_ = useRobustFlow;
    if (flowA_ && previousGridStep != gridStep_) {
        BuildFlowResources();
    }
    if (!previouslyUsedPyramidFlow && usePyramidFlow_ && hasPrev_ && hasCur_) {
        // Performance skips the lower luma levels; populate them when switching
        // to the multi-scale estimator so the first new pair has valid history.
        ComputeYChain(a_);
        ComputeYChain(b_);
    }
    // Settings are applied live on the present thread. Use the optimized
    // shader for both non-Quality presets at 1440p and above.
    const bool optimizedShaders = (q != FgQuality::Quality && h_ >= 1440);
    if (dev_ && flowShaderVariantSet_ && optimizedShaders != flowShadersOptimized_ &&
        !LoadFlowShaders(optimizedShaders)) {
        LOGW("FrameGen: keeping the previous flow shader variant after reload failure");
    }
    // Stronger suppression limits extreme motion and tightens the photometric
    // occlusion check. Uncertain pixels also move from a crossfade toward the
    // nearest source sample in the blend shader, reducing double contours.
    artifactSuppression_ = std::clamp(artifactSup, 0.0f, 1.0f);
    clampFrac_ = 0.020f + 0.060f * (1.0f - artifactSuppression_);
    kOcc_ = 8.0f + 12.0f * artifactSuppression_;
}

void FrameGen::ResetHistory() {
    hasPrev_ = false;
    hasCur_ = false;
    hasOutput_ = false;
}

void FrameGen::OnNewRealFrame(ID3D11Texture2D* rgba) {
    const int timingSlot = BeginGpuTimer(flowTimers_, flowGpuMs_);
    // A previous generated texture belongs to the old interval and must not
    // be held once a new source frame begins the next interval.
    hasOutput_ = false;
    // Rotate: prev <- cur, cur <- new frame; recompute flow for the new segment.
    if (hasCur_) { std::swap(a_, b_); hasPrev_ = true; }
    dev_->Ctx()->CopyResource(b_.rgba.Get(), rgba);
    ComputeYChain(b_);
    hasCur_ = true;
    if (hasPrev_) RecomputeFlow();
    EndGpuTimer(flowTimers_, timingSlot);
}

ID3D11Texture2D* FrameGen::Generate(double t) {
    if (!Ready()) return b_.rgba.Get();
    if (!GenerateInto(t, outUav_.Get())) return nullptr;
    hasOutput_ = true;
    return out_.Get();
}

namespace {

#pragma pack(push, 1)
struct BmpFileHeader {
    uint16_t signature = 0x4D42;
    uint32_t fileSize = 0;
    uint16_t reserved1 = 0;
    uint16_t reserved2 = 0;
    uint32_t pixelOffset = 54;
};
struct BmpInfoHeader {
    uint32_t headerSize = 40;
    int32_t width = 0;
    int32_t height = 0; // negative means top-down rows
    uint16_t planes = 1;
    uint16_t bitsPerPixel = 32;
    uint32_t compression = 0;
    uint32_t imageSize = 0;
    int32_t xPixelsPerMeter = 0;
    int32_t yPixelsPerMeter = 0;
    uint32_t colorsUsed = 0;
    uint32_t importantColors = 0;
};
#pragma pack(pop)
static_assert(sizeof(BmpFileHeader) == 14, "BMP file header layout drift");
static_assert(sizeof(BmpInfoHeader) == 40, "BMP info header layout drift");

bool WriteBmp32(const std::filesystem::path& path, uint32_t width, uint32_t height,
                const std::vector<uint8_t>& bgra) {
    const uint64_t imageBytes = uint64_t(width) * uint64_t(height) * 4ull;
    if (!width || !height || imageBytes != bgra.size() ||
        imageBytes > uint64_t(std::numeric_limits<uint32_t>::max() - 54u) ||
        width > uint32_t(std::numeric_limits<int32_t>::max()) ||
        height > uint32_t(std::numeric_limits<int32_t>::max())) return false;

    BmpFileHeader file{};
    file.fileSize = static_cast<uint32_t>(54ull + imageBytes);
    BmpInfoHeader info{};
    info.width = static_cast<int32_t>(width);
    info.height = -static_cast<int32_t>(height);
    info.imageSize = static_cast<uint32_t>(imageBytes);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(&file), sizeof(file));
    out.write(reinterpret_cast<const char*>(&info), sizeof(info));
    out.write(reinterpret_cast<const char*>(bgra.data()),
              static_cast<std::streamsize>(bgra.size()));
    return out.good();
}

bool SaveTextureBmp(ID3D11Device* device, ID3D11DeviceContext* context,
                    ID3D11Texture2D* source, const std::filesystem::path& path) {
    if (!device || !context || !source) return false;
    D3D11_TEXTURE2D_DESC desc{};
    source->GetDesc(&desc);
    const bool bgraSource = desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM;
    const bool rgbaSource = desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM;
    if (!bgraSource && !rgbaSource) return false;

    D3D11_TEXTURE2D_DESC stagingDesc = desc;
    stagingDesc.Usage = D3D11_USAGE_STAGING;
    stagingDesc.BindFlags = 0;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    stagingDesc.MiscFlags = 0;
    CPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&stagingDesc, nullptr, staging.GetAddressOf())))
        return false;

    context->CopyResource(staging.Get(), source);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
        return false;

    const uint64_t byteCount = uint64_t(desc.Width) * uint64_t(desc.Height) * 4ull;
    if (byteCount > uint64_t(std::numeric_limits<size_t>::max())) {
        context->Unmap(staging.Get(), 0);
        return false;
    }
    std::vector<uint8_t> pixels(static_cast<size_t>(byteCount));
    for (uint32_t y = 0; y < desc.Height; ++y) {
        const auto* srcRow = static_cast<const uint8_t*>(mapped.pData) +
                             size_t(y) * static_cast<size_t>(mapped.RowPitch);
        auto* dstRow = pixels.data() + size_t(y) * size_t(desc.Width) * 4u;
        if (bgraSource) {
            std::memcpy(dstRow, srcRow, size_t(desc.Width) * 4u);
        } else {
            for (uint32_t x = 0; x < desc.Width; ++x) {
                dstRow[size_t(x) * 4u + 0u] = srcRow[size_t(x) * 4u + 2u];
                dstRow[size_t(x) * 4u + 1u] = srcRow[size_t(x) * 4u + 1u];
                dstRow[size_t(x) * 4u + 2u] = srcRow[size_t(x) * 4u + 0u];
                dstRow[size_t(x) * 4u + 3u] = srcRow[size_t(x) * 4u + 3u];
            }
        }
    }
    context->Unmap(staging.Get(), 0);
    return WriteBmp32(path, desc.Width, desc.Height, pixels);
}

float HalfToFloat(uint16_t half) {
    const uint32_t sign = uint32_t(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1Fu;
    uint32_t mantissa = half & 0x03FFu;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400u) == 0) { mantissa <<= 1; ++shift; }
            mantissa &= 0x03FFu;
            const uint32_t adjustedExponent = uint32_t(127 - 15 - shift + 1);
            bits = sign | (adjustedExponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1Fu) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        exponent = exponent + uint32_t(127 - 15);
        bits = sign | (exponent << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void HsvToBgra(float hue, float saturation, float value, uint8_t* pixel) {
    const float h = (hue - std::floor(hue)) * 6.0f;
    const int sector = static_cast<int>(std::floor(h));
    const float f = h - float(sector);
    const float p = value * (1.0f - saturation);
    const float q = value * (1.0f - saturation * f);
    const float t = value * (1.0f - saturation * (1.0f - f));
    float r = value, g = t, b = p;
    switch (sector % 6) {
    case 0: r = value; g = t; b = p; break;
    case 1: r = q; g = value; b = p; break;
    case 2: r = p; g = value; b = t; break;
    case 3: r = p; g = q; b = value; break;
    case 4: r = t; g = p; b = value; break;
    default: r = value; g = p; b = q; break;
    }
    pixel[0] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f + 0.5f);
    pixel[1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f + 0.5f);
    pixel[2] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f + 0.5f);
    pixel[3] = 255;
}

bool SaveFlowVisualizations(ID3D11Device* device, ID3D11DeviceContext* context,
                            ID3D11Texture2D* flowTexture,
                            ID3D11Texture2D* confidenceDetailsTexture,
                            uint32_t sourceWidth,
                            uint32_t sourceHeight, uint32_t gridWidth,
                            uint32_t gridHeight, uint32_t gridStep,
                            const std::filesystem::path& directory,
                            const std::string& filePrefix) {
    if (!device || !context || !flowTexture || !confidenceDetailsTexture ||
        !gridWidth || !gridHeight || !gridStep)
        return false;
    D3D11_TEXTURE2D_DESC desc{};
    flowTexture->GetDesc(&desc);
    if (desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT ||
        desc.Width != gridWidth || desc.Height != gridHeight) return false;

    D3D11_TEXTURE2D_DESC stagingDesc = desc;
    stagingDesc.Usage = D3D11_USAGE_STAGING;
    stagingDesc.BindFlags = 0;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    stagingDesc.MiscFlags = 0;
    CPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&stagingDesc, nullptr, staging.GetAddressOf())))
        return false;
    context->CopyResource(staging.Get(), flowTexture);

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
        return false;

    const size_t count = size_t(gridWidth) * size_t(gridHeight);
    std::vector<float> dx(count), dy(count), confidence(count), sad(count);
    float maxMagnitude = 0.0f;
    for (uint32_t y = 0; y < gridHeight; ++y) {
        const auto* row = static_cast<const uint8_t*>(mapped.pData) +
                          size_t(y) * static_cast<size_t>(mapped.RowPitch);
        for (uint32_t x = 0; x < gridWidth; ++x) {
            const auto* values = reinterpret_cast<const uint16_t*>(row + size_t(x) * 8u);
            const size_t index = size_t(y) * size_t(gridWidth) + size_t(x);
            const float flowX = HalfToFloat(values[0]);
            const float flowY = HalfToFloat(values[1]);
            const float flowConfidence = HalfToFloat(values[2]);
            const float flowSad = HalfToFloat(values[3]);
            dx[index] = std::isfinite(flowX) ? flowX : 0.0f;
            dy[index] = std::isfinite(flowY) ? flowY : 0.0f;
            confidence[index] = std::isfinite(flowConfidence)
                ? std::clamp(flowConfidence, 0.0f, 1.0f) : 0.0f;
            sad[index] = std::isfinite(flowSad) ? flowSad : 0.0f;
            const float magnitude = std::sqrt(dx[index] * dx[index] + dy[index] * dy[index]);
            if (std::isfinite(magnitude)) maxMagnitude = std::max(maxMagnitude, magnitude);
        }
    }
    context->Unmap(staging.Get(), 0);

    D3D11_TEXTURE2D_DESC confidenceDesc{};
    confidenceDetailsTexture->GetDesc(&confidenceDesc);
    if (confidenceDesc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT ||
        confidenceDesc.Width != gridWidth || confidenceDesc.Height != gridHeight)
        return false;
    D3D11_TEXTURE2D_DESC confidenceStagingDesc = confidenceDesc;
    confidenceStagingDesc.Usage = D3D11_USAGE_STAGING;
    confidenceStagingDesc.BindFlags = 0;
    confidenceStagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    confidenceStagingDesc.MiscFlags = 0;
    CPtr<ID3D11Texture2D> confidenceStaging;
    if (FAILED(device->CreateTexture2D(&confidenceStagingDesc, nullptr,
                                       confidenceStaging.GetAddressOf())))
        return false;
    context->CopyResource(confidenceStaging.Get(), confidenceDetailsTexture);
    D3D11_MAPPED_SUBRESOURCE confidenceMapped{};
    if (FAILED(context->Map(confidenceStaging.Get(), 0, D3D11_MAP_READ, 0,
                            &confidenceMapped)))
        return false;
    std::vector<std::array<float, 4>> confidenceParts(count);
    for (uint32_t y = 0; y < gridHeight; ++y) {
        const auto* row = static_cast<const uint8_t*>(confidenceMapped.pData) +
                          size_t(y) * static_cast<size_t>(confidenceMapped.RowPitch);
        for (uint32_t x = 0; x < gridWidth; ++x) {
            const auto* values = reinterpret_cast<const uint16_t*>(row + size_t(x) * 8u);
            auto& part = confidenceParts[size_t(y) * size_t(gridWidth) + size_t(x)];
            for (size_t channel = 0; channel < 4; ++channel) {
                const float value = HalfToFloat(values[channel]);
                part[channel] = std::isfinite(value)
                    ? std::clamp(value, 0.0f, 1.0f) : 0.0f;
            }
        }
    }
    context->Unmap(confidenceStaging.Get(), 0);

    std::ofstream flowCsv(directory / (filePrefix + "flow_vectors.csv"), std::ios::trunc);
    if (!flowCsv) return false;
    flowCsv << "grid_x,grid_y,dx_source_px,dy_source_px,final_confidence,sad,"
               "uniqueness,texture_confidence,match_confidence,prior_confidence\n"
            << std::fixed << std::setprecision(6);
    for (uint32_t y = 0; y < gridHeight; ++y) {
        for (uint32_t x = 0; x < gridWidth; ++x) {
            const size_t index = size_t(y) * size_t(gridWidth) + size_t(x);
            const auto& parts = confidenceParts[index];
            flowCsv << x << ',' << y << ',' << dx[index] << ',' << dy[index] << ','
                    << confidence[index] << ',' << sad[index] << ','
                    << parts[0] << ',' << parts[1] << ',' << parts[2] << ','
                    << parts[3] << '\n';
        }
    }
    if (!flowCsv.good()) return false;

    const uint64_t outputBytes = uint64_t(sourceWidth) * uint64_t(sourceHeight) * 4ull;
    if (!sourceWidth || !sourceHeight || outputBytes > uint64_t(std::numeric_limits<size_t>::max()))
        return false;
    std::vector<uint8_t> vectorPixels(static_cast<size_t>(outputBytes));
    std::vector<uint8_t> confidencePixels(static_cast<size_t>(outputBytes));
    std::array<std::vector<uint8_t>, 4> componentPixels;
    for (auto& pixels : componentPixels) pixels.resize(static_cast<size_t>(outputBytes));
    const float magnitudeScale = std::max(8.0f, maxMagnitude * 0.85f);

    for (uint32_t y = 0; y < sourceHeight; ++y) {
        const uint32_t gy = std::min(y / gridStep, gridHeight - 1u);
        for (uint32_t x = 0; x < sourceWidth; ++x) {
            const uint32_t gx = std::min(x / gridStep, gridWidth - 1u);
            const size_t flowIndex = size_t(gy) * size_t(gridWidth) + size_t(gx);
            const size_t pixelIndex = (size_t(y) * size_t(sourceWidth) + size_t(x)) * 4u;
            const float magnitude = std::sqrt(dx[flowIndex] * dx[flowIndex] +
                                              dy[flowIndex] * dy[flowIndex]);
            const float angle = std::atan2(dy[flowIndex], dx[flowIndex]);
            const float hue = (angle + 3.14159265358979323846f) /
                              6.28318530717958647692f;
            const float value = magnitude < 0.05f ? 0.10f :
                0.18f + 0.82f * std::clamp(magnitude / magnitudeScale, 0.0f, 1.0f);
            HsvToBgra(hue, 0.92f, value, vectorPixels.data() + pixelIndex);

            const float c = confidence[flowIndex];
            const float red = c < 0.5f ? 1.0f : (1.0f - c) * 2.0f;
            const float green = c < 0.5f ? c * 2.0f : 1.0f;
            auto* confidencePixel = confidencePixels.data() + pixelIndex;
            confidencePixel[0] = 20;
            confidencePixel[1] = static_cast<uint8_t>(green * 255.0f + 0.5f);
            confidencePixel[2] = static_cast<uint8_t>(red * 255.0f + 0.5f);
            confidencePixel[3] = 255;
            for (size_t component = 0; component < componentPixels.size(); ++component) {
                const uint8_t level = static_cast<uint8_t>(
                    confidenceParts[flowIndex][component] * 255.0f + 0.5f);
                auto* componentPixel = componentPixels[component].data() + pixelIndex;
                componentPixel[0] = level;
                componentPixel[1] = level;
                componentPixel[2] = level;
                componentPixel[3] = 255;
            }
        }
    }

    bool saved = WriteBmp32(directory / (filePrefix + "flow_vectors.bmp"),
                            sourceWidth, sourceHeight, vectorPixels);
    saved = WriteBmp32(directory / (filePrefix + "flow_confidence.bmp"),
                       sourceWidth, sourceHeight, confidencePixels) && saved;
    static const std::array<const char*, 4> componentNames = {
        "confidence_uniqueness.bmp", "confidence_texture.bmp",
        "confidence_match.bmp", "confidence_prior.bmp"
    };
    for (size_t component = 0; component < componentNames.size(); ++component) {
        saved = WriteBmp32(directory / (filePrefix + componentNames[component]),
                           sourceWidth, sourceHeight, componentPixels[component]) && saved;
    }
    return saved;
}

bool SaveWarpDecisionVisualizations(ID3D11Device* device, ID3D11DeviceContext* context,
                                    ID3D11Texture2D* maskTexture,
                                    ID3D11Texture2D* metricsTexture,
                                    uint32_t width, uint32_t height,
                                    const std::filesystem::path& directory,
                                    const std::string& filePrefix, double sampleT) {
    if (!device || !context || !maskTexture || !metricsTexture || !width || !height)
        return false;

    D3D11_TEXTURE2D_DESC maskDesc{};
    maskTexture->GetDesc(&maskDesc);
    if (maskDesc.Format != DXGI_FORMAT_R8G8B8A8_UNORM ||
        maskDesc.Width != width || maskDesc.Height != height)
        return false;

    D3D11_TEXTURE2D_DESC metricsDesc{};
    metricsTexture->GetDesc(&metricsDesc);
    if (metricsDesc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT ||
        metricsDesc.Width != width || metricsDesc.Height != height)
        return false;

    auto makeStaging = [&](const D3D11_TEXTURE2D_DESC& sourceDesc,
                           CPtr<ID3D11Texture2D>& staging) {
        D3D11_TEXTURE2D_DESC desc = sourceDesc;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        desc.MiscFlags = 0;
        return SUCCEEDED(device->CreateTexture2D(&desc, nullptr, staging.GetAddressOf()));
    };

    CPtr<ID3D11Texture2D> maskStaging;
    CPtr<ID3D11Texture2D> metricsStaging;
    if (!makeStaging(maskDesc, maskStaging) || !makeStaging(metricsDesc, metricsStaging))
        return false;
    context->CopyResource(maskStaging.Get(), maskTexture);
    context->CopyResource(metricsStaging.Get(), metricsTexture);

    D3D11_MAPPED_SUBRESOURCE maskMapped{};
    if (FAILED(context->Map(maskStaging.Get(), 0, D3D11_MAP_READ, 0, &maskMapped)))
        return false;
    D3D11_MAPPED_SUBRESOURCE metricsMapped{};
    if (FAILED(context->Map(metricsStaging.Get(), 0, D3D11_MAP_READ, 0, &metricsMapped))) {
        context->Unmap(maskStaging.Get(), 0);
        return false;
    }

    const uint64_t pixelCount64 = uint64_t(width) * uint64_t(height);
    const uint64_t outputBytes64 = pixelCount64 * 4ull;
    if (pixelCount64 > uint64_t(std::numeric_limits<size_t>::max()) ||
        outputBytes64 > uint64_t(std::numeric_limits<size_t>::max())) {
        context->Unmap(metricsStaging.Get(), 0);
        context->Unmap(maskStaging.Get(), 0);
        return false;
    }
    const size_t pixelCount = static_cast<size_t>(pixelCount64);
    const size_t outputBytes = static_cast<size_t>(outputBytes64);
    std::array<std::vector<uint8_t>, 4> masks;
    for (auto& plane : masks) plane.resize(outputBytes);
    std::vector<uint8_t> reasonPixels(outputBytes);
    std::vector<uint8_t> confidencePixels(outputBytes);
    std::array<uint64_t, 5> reasonCounts{};
    std::array<double, 4> confidenceSums{};

    for (uint32_t y = 0; y < height; ++y) {
        const auto* maskRow = static_cast<const uint8_t*>(maskMapped.pData) +
                              size_t(y) * static_cast<size_t>(maskMapped.RowPitch);
        const auto* metricsRow = static_cast<const uint8_t*>(metricsMapped.pData) +
                                 size_t(y) * static_cast<size_t>(metricsMapped.RowPitch);
        for (uint32_t x = 0; x < width; ++x) {
            const size_t index = size_t(y) * size_t(width) + size_t(x);
            const size_t pixelOffset = index * 4u;
            const auto* mask = maskRow + size_t(x) * 4u; // RGBA8
            const auto* metricHalf = reinterpret_cast<const uint16_t*>(metricsRow +
                                                                       size_t(x) * 8u);
            const uint8_t reason = mask[3];
            const uint8_t flowValid = mask[0] >= 128 ? 255 : 0;
            const uint8_t consistencyValid = mask[1] >= 128 ? 255 : 0;
            const uint8_t photoValid = mask[2] >= 128 ? 255 : 0;
            const uint8_t warpValid = reason == 0 ? 255 : 0;

            for (const auto& pair : std::array<std::pair<size_t, uint8_t>, 4>{
                     std::pair<size_t, uint8_t>{0, flowValid},
                     std::pair<size_t, uint8_t>{1, consistencyValid},
                     std::pair<size_t, uint8_t>{2, photoValid},
                     std::pair<size_t, uint8_t>{3, warpValid}}) {
                auto* pixel = masks[pair.first].data() + pixelOffset;
                pixel[0] = pair.second;
                pixel[1] = pair.second;
                pixel[2] = pair.second;
                pixel[3] = 255;
            }
            // Fallback reason palette, stored as BGRA for the BMP writer.
            // 0 green=warp; 1 red=flow; 2 orange=bidirectional; 3 blue=photo;
            // 4 purple=extrapolation prediction rejected; unknown=black.
            auto* reasonPixel = reasonPixels.data() + pixelOffset;
            switch (reason) {
            case 0: reasonPixel[0] = 40;  reasonPixel[1] = 210; reasonPixel[2] = 40;  break;
            case 1: reasonPixel[0] = 30;  reasonPixel[1] = 30;  reasonPixel[2] = 235; break;
            case 2: reasonPixel[0] = 20;  reasonPixel[1] = 150; reasonPixel[2] = 255; break;
            case 3: reasonPixel[0] = 240; reasonPixel[1] = 80;  reasonPixel[2] = 20;  break;
            case 4: reasonPixel[0] = 210; reasonPixel[1] = 40;  reasonPixel[2] = 190; break;
            default: reasonPixel[0] = reasonPixel[1] = reasonPixel[2] = 0; break;
            }
            reasonPixel[3] = 255;

            std::array<float, 4> values{};
            for (size_t channel = 0; channel < values.size(); ++channel) {
                const float raw = HalfToFloat(metricHalf[channel]);
                values[channel] = std::isfinite(raw)
                    ? std::clamp(raw, 0.0f, 1.0f) : 0.0f;
                confidenceSums[channel] += values[channel];
            }
            auto* confidencePixel = confidencePixels.data() + pixelOffset;
            confidencePixel[0] = static_cast<uint8_t>(values[2] * 255.0f + 0.5f); // B: photo
            confidencePixel[1] = static_cast<uint8_t>(values[1] * 255.0f + 0.5f); // G: FB
            confidencePixel[2] = static_cast<uint8_t>(values[0] * 255.0f + 0.5f); // R: flow
            confidencePixel[3] = static_cast<uint8_t>(values[3] * 255.0f + 0.5f); // A: combined
            const size_t reasonIndex = std::min<size_t>(reason, reasonCounts.size() - 1);
            ++reasonCounts[reasonIndex];
        }
    }
    context->Unmap(metricsStaging.Get(), 0);
    context->Unmap(maskStaging.Get(), 0);

    static const std::array<const char*, 4> maskNames = {
        "flow_valid.bmp", "consistency_valid.bmp",
        "photometric_valid.bmp", "warp_used.bmp"
    };
    bool saved = true;
    for (size_t i = 0; i < maskNames.size(); ++i) {
        saved = WriteBmp32(directory / (filePrefix + maskNames[i]), width, height,
                           masks[i]) && saved;
    }
    saved = WriteBmp32(directory / (filePrefix + "fallback_reason.bmp"),
                       width, height, reasonPixels) && saved;
    saved = WriteBmp32(directory / (filePrefix + "decision_confidence.bmp"),
                       width, height, confidencePixels) && saved;

    std::ofstream summary(directory / (filePrefix + "fallback_summary.csv"),
                          std::ios::trunc);
    if (!summary) return false;
    static const std::array<const char*, 5> reasonNames = {
        "warp_used", "flow_confidence_below_0.12",
        "bidirectional_gate_below_0.12", "combined_prediction_below_0.20",
        "extrapolation_prediction_rejected"
    };
    summary << "sample_t," << std::fixed << std::setprecision(6) << sampleT << "\n"
            << "reason_code,reason,pixel_count,share_percent\n";
    for (size_t reason = 0; reason < reasonCounts.size(); ++reason) {
        const double share = pixelCount ?
            (100.0 * double(reasonCounts[reason]) / double(pixelCount)) : 0.0;
        summary << reason << ',' << reasonNames[reason] << ',' << reasonCounts[reason]
                << ',' << std::setprecision(4) << share << '\n';
    }
    summary << "\nmetric,mean\n"
            << "flow_confidence," << std::setprecision(6)
            << confidenceSums[0] / double(pixelCount) << '\n'
            << "forward_backward_confidence," << confidenceSums[1] / double(pixelCount) << '\n'
            << "photometric_confidence," << confidenceSums[2] / double(pixelCount) << '\n'
            << "combined_prediction_confidence," << confidenceSums[3] / double(pixelCount) << '\n';
    return saved && summary.good();
}


} // namespace

bool FrameGen::DumpDiagnosticSegment(const std::wstring& directory,
                                     double sourceCaptureA, double sourceCaptureB,
                                     double playoutPtsA, double playoutPtsB,
                                     int factor, bool includeGeneratedEndpoint) {
    if (!Ready() || !dev_ || !dev_->Dev() || !dev_->Ctx() || !out_ || !outUav_) {
        LOGW("Frame diagnostics skipped: FrameGen is not ready");
        return false;
    }
    const int safeFactor = std::clamp(factor, 2, 5);
    std::filesystem::path outputDirectory(directory);
    try {
        std::filesystem::create_directories(outputDirectory);
    } catch (const std::exception& e) {
        LOGW("Frame diagnostics: cannot create output directory: %s", e.what());
        return false;
    }
    if (!EnsureDiagnosticResources()) {
        LOGW("Frame diagnostics: failed to allocate decision-map resources");
        return false;
    }

    const std::filesystem::path sourceAPath = outputDirectory / L"source_A.bmp";
    const std::filesystem::path sourceBPath = outputDirectory / L"source_B.bmp";
    bool ok = SaveTextureBmp(dev_->Dev(), dev_->Ctx(), a_.rgba.Get(), sourceAPath);
    ok = SaveTextureBmp(dev_->Dev(), dev_->Ctx(), b_.rgba.Get(), sourceBPath) && ok;
    if (!ok) LOGW("Frame diagnostics: failed to save one or both source textures");

    std::ofstream info(outputDirectory / L"segment_info.txt", std::ios::trunc);
    if (!info) {
        LOGW("Frame diagnostics: cannot create segment_info.txt");
        return false;
    }
    info << "source_resolution=" << w_ << 'x' << h_ << '\n'
         << "flow_grid=" << gw_ << 'x' << gh_ << '\n'
         << "flow_grid_step_source_px=" << gridStep_ << '\n'
         << "flow_search_range_px=" << (usePyramidFlow_
                ? flow::PyramidSearchRangePixels(coarseR_, refineR_, kPyramidLevels)
                : float(coarseR_ * 4 + (useRefine_ ? refineR_ * 2 : 0))) << '\n'
         << "flow_clamp_px=" << FlowClampPx() << '\n'
         << "artifact_suppression=" << artifactSuppression_ << '\n'
         << "flow_confidence_threshold=0.12\n"
         << "bidirectional_confidence_threshold=0.12\n"
         << "combined_prediction_confidence_threshold=0.20\n"
         << "forward_backward_tolerance_px=max(2.5,flow_magnitude_px*0.20)\n"
         << "photometric_scale=max(tau*2.0,0.045)\n"
         << "photometric_tau=" << tau_ << '\n'
         << "occlusion_strength=" << kOcc_ << '\n'
         << "coarse_search_radius=" << coarseR_ << '\n'
         << "refine_search_radius=" << refineR_ << '\n'
         << "refinement_enabled=" << (useRefine_ ? "yes" : "no") << '\n'
         << "factor=" << safeFactor << '\n'
         << "include_generated_endpoint=" << (includeGeneratedEndpoint ? "yes" : "no") << '\n'
         << "estimator=" << (usePyramidFlow_ ? "coarse-to-fine" : "single-scale") << '\n'
         << "bidirectional_flow=" << (useBidirectionalFlow_ ? "yes" : "no") << '\n'
         << "flow_direction=forward_current_B_to_previous_A\n"
         << "reverse_flow_direction=previous_A_to_current_B\n"
         << "flow_channels=R:dx_px,G:dy_px,B:final_confidence,A:SAD (RGBA16_FLOAT)\n"
         << "confidence_components=R:uniqueness,G:texture,B:match,A:prior_confidence (RGBA16_FLOAT)\n"
         << "confidence_policy=global_distinct_peak_uniqueness_plus_local_texture_and_match\n"
         << "confidence_uniqueness=coarsest_distinct_peak_relative_margin_scale_2.5\n"
         << "confidence_peak_suppression_radius=max(1,coarse_search_radius/3)\n"
         << "confidence_pyramid_policy=carry_global_uniqueness; refresh_local_texture_and_match\n"
         << "confidence_texture=structure_tensor_min_eigenvalue_sqrt_scale_0.05\n"
         << "prior_vector_filter=5_sample_cross_vector_medoid\n"
         << "flow_grid_mapping=cell_centers_from_actual_level_dimensions\n"
         << "warp_forward_sampling=one_fixed_point_resample_at_current_source_uv\n"
         << "warp_reverse_sampling=at_previous_source_uv\n"
         << "decision_masks=R:flow_valid,G:bidirectional_gate_valid,B:combined_photometric_gate_valid,A:fallback_reason_code\n"
         << "decision_metrics=R:flow_confidence,G:forward_backward_consistency,B:photometric_confidence,A:combined_prediction_confidence\n"
         << "fallback_reason_codes=0:warp_used,1:flow_confidence,2:bidirectional_gate,3:combined_prediction_confidence,4:extrapolation_prediction_rejected\n"
         << "source_capture_A_qpc_seconds=" << std::setprecision(9) << sourceCaptureA << '\n'
         << "source_capture_B_qpc_seconds=" << sourceCaptureB << '\n'
         << "source_interval_ms=" << (sourceCaptureB - sourceCaptureA) * 1000.0 << '\n'
         << "playout_pts_A_qpc_seconds=" << playoutPtsA << '\n'
         << "playout_pts_B_qpc_seconds=" << playoutPtsB << '\n';
    info.flush();
    if (!info.good()) return false;

    std::ofstream metadata(outputDirectory / L"frames.csv", std::ios::trunc);
    if (!metadata) {
        LOGW("Frame diagnostics: cannot create frames.csv");
        return false;
    }
    metadata << "kind,slot,t,source_capture_qpc_seconds,playout_qpc_seconds,"
                "diagnostic_render_start_qpc_seconds,diagnostic_render_end_qpc_seconds,file,decision_maps\n"
             << std::fixed << std::setprecision(9);
    metadata << "source_A,0,0.000000000," << sourceCaptureA << ',' << playoutPtsA
             << ",,,source_A.bmp,\n";
    metadata << "source_B," << safeFactor << ",1.000000000," << sourceCaptureB << ','
             << playoutPtsB << ",,,source_B.bmp,\n";

    const int lastSlot = includeGeneratedEndpoint ? safeFactor : safeFactor - 1;
    const int diagnosticSlot = std::clamp(
        static_cast<int>(std::floor(double(safeFactor) * 0.5 + 0.5)), 1, lastSlot);
    const double decisionSampleT = double(diagnosticSlot) / double(safeFactor);
    info << "decision_map_sample_t=" << decisionSampleT << '\n';
    for (int slot = 1; slot <= lastSlot; ++slot) {
        const double t = double(slot) / double(safeFactor);
        const double diagnosticRenderStart = Timer::Now();
        const bool captureDecisionMaps = (slot == diagnosticSlot);
        if (!GenerateInto(t, outUav_.Get(), captureDecisionMaps)) {
            LOGW("Frame diagnostics: GenerateInto failed at slot %d/%d", slot, safeFactor);
            ok = false;
            continue;
        }
        const double diagnosticRenderEnd = Timer::Now();
        std::ostringstream fileName;
        fileName << "generated_" << std::setfill('0') << std::setw(2) << slot
                 << "_t_" << std::fixed << std::setprecision(3) << t << ".bmp";
        const std::string file = fileName.str();
        const std::filesystem::path imagePath = outputDirectory / file;
        if (!SaveTextureBmp(dev_->Dev(), dev_->Ctx(), out_.Get(), imagePath)) {
            LOGW("Frame diagnostics: failed to save generated slot %d", slot);
            ok = false;
            continue;
        }
        const double sourceQpc = sourceCaptureA +
            (sourceCaptureB - sourceCaptureA) * t;
        const double playoutQpc = playoutPtsA + (playoutPtsB - playoutPtsA) * t;
        const char* kind = slot == safeFactor ? "generated_endpoint" : "generated_intermediate";
        const std::string decisionPrefix = captureDecisionMaps
            ? ([&]() {
                std::ostringstream prefix;
                prefix << "t_" << std::fixed << std::setprecision(3) << t << '_';
                return prefix.str();
              })()
            : std::string{};
        if (captureDecisionMaps && !SaveWarpDecisionVisualizations(
                dev_->Dev(), dev_->Ctx(), diagnosticMask_.Get(), diagnosticMetrics_.Get(),
                w_, h_, outputDirectory, decisionPrefix, t)) {
            LOGW("Frame diagnostics: failed to export warp decision maps at t=%.3f", t);
            ok = false;
        }
        metadata << kind << ',' << slot << ',' << t << ',' << sourceQpc << ','
                 << playoutQpc << ',' << diagnosticRenderStart << ','
                 << diagnosticRenderEnd << ',' << file << ','
                 << (captureDecisionMaps ? decisionPrefix + "fallback_summary.csv" : "")
                 << '\n';
    }

    bool flowOk = SaveFlowVisualizations(
        dev_->Dev(), dev_->Ctx(), flowForward_.Get(), flowForwardConfidenceDetails_.Get(),
        w_, h_, gw_, gh_, static_cast<uint32_t>(std::max(1, gridStep_)),
        outputDirectory, "");
    if (flowOk && hasReverseFlow_) {
        flowOk = SaveFlowVisualizations(
            dev_->Dev(), dev_->Ctx(), flowB_.Get(), flowConfidenceDetails_.Get(),
            w_, h_, gw_, gh_, static_cast<uint32_t>(std::max(1, gridStep_)),
            outputDirectory, "reverse_") && flowOk;
    }
    if (!flowOk) LOGW("Frame diagnostics: failed to export optical-flow maps");
    metadata.flush();
    info.flush();
    return ok && flowOk && metadata.good() && info.good();
}

bool FrameGen::GenerateInto(double t, ID3D11UnorderedAccessView* destinationUav,
                            bool captureDecisionDiagnostics) {
    if (!Ready() || !destinationUav) return false;

    const int timingSlot = BeginGpuTimer(blendTimers_, blendGpuMs_);
    ID3D11DeviceContext* ctx = dev_->Ctx();
    FgCb p{};
    p.srcSize[0] = w_; p.srcSize[1] = h_;
    p.dstSize[0] = w_; p.dstSize[1] = h_;
    p.tParam = static_cast<float>(std::clamp(t, 0.0, 1.04));
    p.tau = tau_;
    p.kOcc = kOcc_;
    p.flowClamp = FlowClampPx();
    p.artifactSuppression = artifactSuppression_;
    p.gridStep = gridStep_;
    p.searchR = useBidirectionalFlow_ && hasReverseFlow_ ? 1 : 0;
    p.diagnosticEnabled = captureDecisionDiagnostics ? 1u : 0u;
    UploadCb(ctx, cb_.Get(), p);

    ID3D11ShaderResourceView* srvs[4] = {
        a_.rgbaSrv.Get(), b_.rgbaSrv.Get(), flowForwardSrv_.Get(), flowBSrv_.Get()
    };
    ID3D11UnorderedAccessView* uavs[3] = {
        destinationUav,
        captureDecisionDiagnostics ? diagnosticMaskUav_.Get() : nullptr,
        captureDecisionDiagnostics ? diagnosticMetricsUav_.Get() : nullptr
    };
    ID3D11SamplerState* sams[2] = { samPoint_.Get(), samLinear_.Get() };

    ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
    ctx->CSSetShaderResources(0, 4, srvs);
    ctx->CSSetSamplers(0, 2, sams);
    ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    ctx->CSSetShader(blend_.Get(), nullptr, 0);
    ctx->Dispatch((w_ + 7) / 8, (h_ + 7) / 8, 1);
    ID3D11UnorderedAccessView* nullUavs[3] = {};
    ctx->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
    ID3D11ShaderResourceView* nullSrv[4] = {};
    ctx->CSSetShaderResources(0, 4, nullSrv);
    ctx->CSSetShader(nullptr, nullptr, 0);
    EndGpuTimer(blendTimers_, timingSlot);
    return true;
}


void FrameGen::Shutdown() {
    neural_.Shutdown();
    a_ = {}; b_ = {};
    flowA_.Reset(); flowB_.Reset(); flowForward_.Reset();
    flowASrv_.Reset(); flowBSrv_.Reset(); flowForwardSrv_.Reset();
    flowAUav_.Reset(); flowBUav_.Reset(); flowForwardUav_.Reset();
    for (auto& tex : flowPyramid_) tex.Reset();
    for (auto& srv : flowPyramidSrv_) srv.Reset();
    for (auto& uav : flowPyramidUav_) uav.Reset();
    for (auto& tex : flowPyramidConfidence_) tex.Reset();
    for (auto& uav : flowPyramidConfidenceUav_) uav.Reset();
    flowConfidenceDetails_.Reset();
    flowForwardConfidenceDetails_.Reset();
    flowConfidenceDetailsUav_.Reset();
    out_.Reset(); outUav_.Reset();
    diagnosticMask_.Reset(); diagnosticMetrics_.Reset();
    diagnosticMaskUav_.Reset(); diagnosticMetricsUav_.Reset();
    cb_.Reset(); samPoint_.Reset(); samLinear_.Reset();
    flowTimers_ = {};
    blendTimers_ = {};
    flowShaderVariantSet_ = false;
    flowShadersOptimized_ = false;
    flowGpuMs_ = blendGpuMs_ = 0.0f;
    dev_ = nullptr;
    w_ = h_ = gw_ = gh_ = 0;
    hasPrev_ = hasCur_ = hasOutput_ = false;
    hasReverseFlow_ = false;
}

} // namespace fs
