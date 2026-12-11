#include "framegen/FrameGen.h"
#include "util/Common.h"
#include "util/Log.h"
#include <algorithm>
#include <cmath>
#include <utility>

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
    uint32_t levelW = gw_, levelH = gh_;
    for (int level = 0; level < kPyramidLevels; ++level) {
        if (level > 0) {
            levelW = std::max(1u, (levelW + 1) / 2);
            levelH = std::max(1u, (levelH + 1) / 2);
        }
        mkFlow(levelW, levelH, flowPyramid_[level], flowPyramidSrv_[level],
               flowPyramidUav_[level]);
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
    ID3D11UnorderedAccessView* nullUav = nullptr;
    ID3D11ShaderResourceView* nullSrv[3] = {};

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
        ctx->CSSetUnorderedAccessViews(0, 1, flowAUav_.GetAddressOf(), nullptr);
        ctx->CSSetShader(coarse_.Get(), nullptr, 0);
        ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
        ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
        ctx->CSSetShaderResources(0, 2, nullSrv);

        // Refine: half-resolution luma + coarse flow -> flowB.
        if (useRefine_) {
            UploadCb(ctx, cb_.Get(), baseParams(coarseR_, refineR_));
            ID3D11ShaderResourceView* refineSrvs[3] = {
                previous.halfSrv.Get(), current.halfSrv.Get(), flowASrv_.Get()
            };
            ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
            ctx->CSSetShaderResources(0, 3, refineSrvs);
            ctx->CSSetUnorderedAccessViews(0, 1, flowBUav_.GetAddressOf(), nullptr);
            ctx->CSSetShader(refine_.Get(), nullptr, 0);
            ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
            ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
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
            ctx->CSSetUnorderedAccessViews(0, 1, flowPyramidUav_[level].GetAddressOf(), nullptr);
            ctx->CSSetSamplers(0, 1, samLinear_.GetAddressOf());
            ctx->CSSetShader(pyramidFlow_.Get(), nullptr, 0);
            ctx->Dispatch((flowW + 7) / 8, (flowH + 7) / 8, 1);
            ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
            ctx->CSSetShaderResources(0, 3, nullSrv);
        }

        // The half-resolution pass adds subpixel precision to the finest level.
        UploadCb(ctx, cb_.Get(), baseParams(0, refineR_));
        ID3D11ShaderResourceView* refineSrvs[3] = {
            previous.halfSrv.Get(), current.halfSrv.Get(), flowPyramidSrv_[0].Get()
        };
        ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
        ctx->CSSetShaderResources(0, 3, refineSrvs);
        ctx->CSSetUnorderedAccessViews(0, 1, flowBUav_.GetAddressOf(), nullptr);
        ctx->CSSetShader(refine_.Get(), nullptr, 0);
        ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
        ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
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
         "estimator=%s, bidirectional=%s)",
         w_, h_, gw_, gh_, coarseR_, refineR_, gridStep_,
         usePyramidFlow_ ? "coarse-to-fine" : "single-scale",
         useBidirectionalFlow_ ? "yes" : "no");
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
    // Reserve the reverse field for Quality. It doubles flow estimation work
    // and adds a full-resolution texture sample to every generated pixel;
    // Balanced still gets the multiscale forward search and photometric reject.
    const bool bidirectional = q == FgQuality::Quality;
    if (bidirectional != useBidirectionalFlow_)
        hasReverseFlow_ = false;
    useBidirectionalFlow_ = bidirectional;
    usePyramidFlow_ = bidirectional;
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

bool FrameGen::GenerateInto(double t, ID3D11UnorderedAccessView* destinationUav) {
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
    UploadCb(ctx, cb_.Get(), p);

    ID3D11ShaderResourceView* srvs[4] = {
        a_.rgbaSrv.Get(), b_.rgbaSrv.Get(), flowForwardSrv_.Get(), flowBSrv_.Get()
    };
    ID3D11UnorderedAccessView* nullUav = nullptr;
    ID3D11SamplerState* sams[2] = { samPoint_.Get(), samLinear_.Get() };

    ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
    ctx->CSSetShaderResources(0, 4, srvs);
    ctx->CSSetSamplers(0, 2, sams);
    ctx->CSSetUnorderedAccessViews(0, 1, &destinationUav, nullptr);
    ctx->CSSetShader(blend_.Get(), nullptr, 0);
    ctx->Dispatch((w_ + 7) / 8, (h_ + 7) / 8, 1);
    ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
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
    out_.Reset(); outUav_.Reset(); cb_.Reset(); samPoint_.Reset(); samLinear_.Reset();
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
