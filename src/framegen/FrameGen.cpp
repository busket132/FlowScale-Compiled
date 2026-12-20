#if defined(FS_SURFACE_PROBE)
#include "framegen/SurfaceProbeMask.h"
#endif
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

static bool UploadFlowPyramidCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb,
                                const FlowPyramidCb& v) {
    if (!ctx || !cb) return false;
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    memcpy(m.pData, &v, sizeof(v));
    ctx->Unmap(cb, 0);
    return true;
}

struct NeuralFlowCb {
    uint32_t dstSize[2];
    uint32_t srcSize[2];
    uint32_t fullSize[2];
    uint32_t arrSize[2];
    uint32_t mode;
    uint32_t inCh;
    uint32_t outCh;
    uint32_t act;
    uint32_t wOff;
    uint32_t bOff;
    uint32_t wOff2;
    uint32_t bOff2;
    float    tParam;
    uint32_t dilation;
    uint32_t priorSize[2];
};
static_assert(sizeof(NeuralFlowCb) == 80, "NeuralFlowCb layout drift");

struct NeuralWarpCb {
    uint32_t dstSize[2];
    float    tParam;
    uint32_t pad;
};
static_assert(sizeof(NeuralWarpCb) == 16, "NeuralWarpCb layout drift");

static bool UploadNeuralFlowCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb,
                               const NeuralFlowCb& v) {
    if (!ctx || !cb) return false;
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    memcpy(m.pData, &v, sizeof(v));
    ctx->Unmap(cb, 0);
    return true;
}

static bool UploadNeuralWarpCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb,
                               const NeuralWarpCb& v) {
    if (!ctx || !cb) return false;
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    memcpy(m.pData, &v, sizeof(v));
    ctx->Unmap(cb, 0);
    return true;
}

struct GlobalMotionFitCb {
    uint32_t flowSize[2];
    float minSampleConfidence;
    float robustScalePx;
    uint32_t hypothesisCount;
    float maxModelFlowPx;
    uint32_t sampleStride;
    uint32_t padding;
};
static_assert(sizeof(GlobalMotionFitCb) == 32, "global motion cbuffer layout drift");

static bool UploadGlobalMotionFitCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb,
                                    const GlobalMotionFitCb& v) {
    if (!ctx || !cb) return false;
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    memcpy(m.pData, &v, sizeof(v));
    ctx->Unmap(cb, 0);
    return true;
}

struct FlowPropagateCb {
    uint32_t flowSize[2];
    uint32_t lumaSize[2];
    float minAnchorConfidence;
    float minOutputConfidence;
    int32_t radius;
    float maxFlowPx;
};
static_assert(sizeof(FlowPropagateCb) == 32, "flow propagation cbuffer layout drift");

static bool UploadFlowPropagateCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb,
                                  const FlowPropagateCb& v) {
    if (!ctx || !cb) return false;
    D3D11_MAPPED_SUBRESOURCE m{};
    if (FAILED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
    memcpy(m.pData, &v, sizeof(v));
    ctx->Unmap(cb, 0);
    return true;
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
    for (int level = 2; level < levels_; ++level) {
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
    hudCurrent_ = {};
    hudPrevious_ = {};
    historyGridUav_.Reset();
    historyGridSrv_.Reset();
    historyGrid_.Reset();
    lastGridInterval_ = 0.0;
    flowA_.Reset(); flowB_.Reset(); flowForward_.Reset();
    flowASrv_.Reset(); flowBSrv_.Reset(); flowForwardSrv_.Reset();
    flowAUav_.Reset(); flowBUav_.Reset(); flowForwardUav_.Reset();
    for (auto& tex : flowPyramid_) tex.Reset();
    for (auto& srv : flowPyramidSrv_) srv.Reset();
    for (auto& uav : flowPyramidUav_) uav.Reset();
    flowConfidenceDetails_.Reset();
    flowConfidenceDetailsSrv_.Reset();
    flowForwardConfidenceDetails_.Reset();
    flowForwardConfidenceDetailsSrv_.Reset();
    flowConfidencePropagated_.Reset();
    flowConfidencePropagatedSrv_.Reset();
    flowConfidencePropagatedUav_.Reset();
    flowConfidenceDetailsUav_.Reset();
    flowPropagated_.Reset();
    flowPropagatedSrv_.Reset();
    flowPropagatedUav_.Reset();
    flowForwardProvenance_.Reset();
    flowForwardProvenanceSrv_.Reset();
    flowForwardProvenanceUav_.Reset();
    flowProvenancePropagated_.Reset();
    flowProvenancePropagatedSrv_.Reset();
    flowProvenancePropagatedUav_.Reset();
    globalMotionForward_.Reset(); globalMotionReverse_.Reset();
    globalMotionForwardSrv_.Reset(); globalMotionReverseSrv_.Reset();
    globalMotionForwardUav_.Reset(); globalMotionReverseUav_.Reset();
    hasGlobalMotionModels_ = false;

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
    mkFlow(gw_, gh_, hudCurrent_.texture, hudCurrent_.srv, hudCurrent_.uav);
    mkFlow(gw_, gh_, hudPrevious_.texture, hudPrevious_.srv, hudPrevious_.uav);
    mkFlow(gw_, gh_, historyGrid_, historyGridSrv_, historyGridUav_);
    mkFlow(gw_, gh_, flowA_, flowASrv_, flowAUav_);
    mkFlow(gw_, gh_, flowB_, flowBSrv_, flowBUav_);
    mkFlow(gw_, gh_, flowForward_, flowForwardSrv_, flowForwardUav_);

    auto mkConfidence = [&](uint32_t width, uint32_t height,
                            CPtr<ID3D11Texture2D>& texture,
                            CPtr<ID3D11ShaderResourceView>* srv,
                            CPtr<ID3D11UnorderedAccessView>* uav) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = width; td.Height = height; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; td.SampleDesc.Count = 1;
        td.BindFlags = (srv ? D3D11_BIND_SHADER_RESOURCE : 0) |
                       (uav ? D3D11_BIND_UNORDERED_ACCESS : 0);
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, texture.GetAddressOf()),
                      "flow confidence tex");
        if (srv) {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = td.Format;
            sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MipLevels = 1;
            ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(texture.Get(), &sd,
                                                                 srv->GetAddressOf()),
                          "flow confidence srv");
        }
        if (uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(texture.Get(), &ud,
                                                                  uav->GetAddressOf()),
                          "flow confidence uav");
        }
    };
    mkConfidence(gw_, gh_, flowConfidenceDetails_, &flowConfidenceDetailsSrv_,
                 &flowConfidenceDetailsUav_);
    mkConfidence(gw_, gh_, flowForwardConfidenceDetails_, &flowForwardConfidenceDetailsSrv_, nullptr);
    mkConfidence(gw_, gh_, flowConfidencePropagated_, &flowConfidencePropagatedSrv_,
                 &flowConfidencePropagatedUav_);
    mkFlow(gw_, gh_, flowPropagated_, flowPropagatedSrv_, flowPropagatedUav_);

    auto mkProvenance = [&](CPtr<ID3D11Texture2D>& texture,
                            CPtr<ID3D11ShaderResourceView>& srv,
                            CPtr<ID3D11UnorderedAccessView>* uav) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = gw_; td.Height = gh_; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8_UNORM; td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE |
                       (uav ? D3D11_BIND_UNORDERED_ACCESS : 0);
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, texture.GetAddressOf()),
                      "flow provenance tex");
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = td.Format;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 1;
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(texture.Get(), &sd, srv.GetAddressOf()),
                      "flow provenance srv");
        if (uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = td.Format;
            ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(texture.Get(), &ud,
                                                                  uav->GetAddressOf()),
                          "flow provenance uav");
        }
    };
    mkProvenance(flowForwardProvenance_, flowForwardProvenanceSrv_,
                 &flowForwardProvenanceUav_);
    mkProvenance(flowProvenancePropagated_, flowProvenancePropagatedSrv_,
                 &flowProvenancePropagatedUav_);
    const float clearProvenance[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    dev_->Ctx()->ClearUnorderedAccessViewFloat(flowForwardProvenanceUav_.Get(), clearProvenance);
    dev_->Ctx()->ClearUnorderedAccessViewFloat(flowProvenancePropagatedUav_.Get(), clearProvenance);

    uint32_t levelW = gw_, levelH = gh_;
    for (int level = 0; level < kPyramidLevels; ++level) {
        if (level > 0) {
            levelW = std::max(1u, (levelW + 1) / 2);
            levelH = std::max(1u, (levelH + 1) / 2);
        }
        mkFlow(levelW, levelH, flowPyramid_[level], flowPyramidSrv_[level],
               flowPyramidUav_[level]);
    }

    auto mkGlobalModel = [&](CPtr<ID3D11Texture2D>& texture,
                             CPtr<ID3D11ShaderResourceView>& srv,
                             CPtr<ID3D11UnorderedAccessView>& uav) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = 3; td.Height = 1; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, texture.GetAddressOf()),
                      "global motion model tex");
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = td.Format;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 1;
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(texture.Get(), &sd, srv.GetAddressOf()),
                      "global motion model srv");
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = td.Format;
        ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
        ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(texture.Get(), &ud, uav.GetAddressOf()),
                      "global motion model uav");
    };
    if (globalMotionFitAvailable_) {
        mkGlobalModel(globalMotionForward_, globalMotionForwardSrv_, globalMotionForwardUav_);
        mkGlobalModel(globalMotionReverse_, globalMotionReverseSrv_, globalMotionReverseUav_);
        const float clearModel[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        dev_->Ctx()->ClearUnorderedAccessViewFloat(globalMotionForwardUav_.Get(), clearModel);
        dev_->Ctx()->ClearUnorderedAccessViewFloat(globalMotionReverseUav_.Get(), clearModel);
    }
    hasReverseFlow_ = false;
}

bool FrameGen::FitGlobalMotion(ID3D11ShaderResourceView* flow,
                               ID3D11UnorderedAccessView* destination) {
    if (!dev_ || !flow || !destination || !globalMotionCb_ || !globalMotionFit_.Get())
        return false;
    auto* ctx = dev_->Ctx();
    GlobalMotionFitCb params{};
    params.flowSize[0] = gw_;
    params.flowSize[1] = gh_;
    params.minSampleConfidence = 0.035f;
    params.robustScalePx = 6.0f;
    params.hypothesisCount = 64;
    params.sampleStride = ModelStride();
    params.maxModelFlowPx = FlowClampPx();
    if (!UploadGlobalMotionFitCb(ctx, globalMotionCb_.Get(), params)) return false;

    ID3D11ShaderResourceView* srvs[1] = { flow };
    ID3D11UnorderedAccessView* uavs[1] = { destination };
    ctx->CSSetConstantBuffers(0, 1, globalMotionCb_.GetAddressOf());
    ctx->CSSetShaderResources(0, 1, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx->CSSetShader(globalMotionFit_.Get(), nullptr, 0);
    ctx->Dispatch(1, 1, 1);
    ID3D11UnorderedAccessView* nullUav = nullptr;
    ID3D11ShaderResourceView* nullSrv = nullptr;
    ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
    ctx->CSSetShaderResources(0, 1, &nullSrv);
    ctx->CSSetShader(nullptr, nullptr, 0);
    return true;
}

bool FrameGen::PropagateLowTextureFlow(
    ID3D11ShaderResourceView* rawFlow,
    ID3D11ShaderResourceView* rawConfidence,
    ID3D11ShaderResourceView* currentLuma,
    ID3D11UnorderedAccessView* outputFlow,
    ID3D11UnorderedAccessView* outputConfidence,
    ID3D11UnorderedAccessView* outputProvenance) {
    if (!dev_ || !rawFlow || !rawConfidence || !currentLuma || !outputFlow ||
        !outputConfidence || !outputProvenance || !flowPropagate_.Get() ||
        !flowPropagateCb_) return false;
    FlowPropagateCb params{};
    params.flowSize[0] = gw_; params.flowSize[1] = gh_;
    params.lumaSize[0] = std::max(1u, w_ / 4u);
    params.lumaSize[1] = std::max(1u, h_ / 4u);
    params.minAnchorConfidence = 0.12f;
    params.minOutputConfidence = 0.12f;
    params.radius = 3;
    params.maxFlowPx = FlowClampPx();
    if (!UploadFlowPropagateCb(dev_->Ctx(), flowPropagateCb_.Get(), params)) return false;

    auto* ctx = dev_->Ctx();
    ID3D11ShaderResourceView* srvs[3] = { rawFlow, rawConfidence, currentLuma };
    ID3D11UnorderedAccessView* uavs[3] = {
        outputFlow, outputConfidence, outputProvenance
    };
    ctx->CSSetConstantBuffers(0, 1, flowPropagateCb_.GetAddressOf());
    ctx->CSSetShaderResources(0, 3, srvs);
    ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    ctx->CSSetShader(flowPropagate_.Get(), nullptr, 0);
    ctx->Dispatch((gw_ + 7) / 8, (gh_ + 7) / 8, 1);
    ID3D11UnorderedAccessView* nullUavs[3] = {};
    ID3D11ShaderResourceView* nullSrvs[3] = {};
    ctx->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
    ctx->CSSetShaderResources(0, 3, nullSrvs);
    ctx->CSSetShader(nullptr, nullptr, 0);
    return true;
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

void FrameGen::RecomputeFlow(float historyScale) {
    ID3D11DeviceContext* ctx = dev_->Ctx();
    ID3D11ShaderResourceView* nullSrv[4] = {};
    const float clearProvenance[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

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

    auto computePyramidDirection = [&](const YChain& previous, const YChain& current) -> bool {
        // The flow grid is halved with each luma level. Coarse estimates remain
        // in source-pixel units and seed a small residual search at the next level.
        std::array<uint32_t, kPyramidLevels> flowWidths{};
        std::array<uint32_t, kPyramidLevels> flowHeights{};
        uint32_t flowW = gw_, flowH = gh_;
        for (int level = 0; level < levels_; ++level) {
            if (level > 0) {
                flowW = std::max(1u, (flowW + 1) / 2);
                flowH = std::max(1u, (flowH + 1) / 2);
            }
            flowWidths[level] = flowW;
            flowHeights[level] = flowH;
        }
        for (int level = levels_ - 1; level >= 0; --level) {
            flowW = flowWidths[level];
            flowH = flowHeights[level];
            const bool usePrior = level + 1 < levels_;
            FlowPyramidCb p{};
            p.lumaSize[0] = LumaWidth(level);
            p.lumaSize[1] = LumaHeight(level);
            p.flowSize[0] = flowW;
            p.flowSize[1] = flowH;
            p.gridStep = gridStep_;
            p.levelScale = 2 << level;
            p.searchRadius = usePrior ? std::max(1, refineR_) : coarseR_;
            p.usePrior = usePrior ? 1 : 0;
            if (!UploadFlowPyramidCb(ctx, cb_.Get(), p)) return false;

            ID3D11ShaderResourceView* srvs[3] = {
                LumaSrv(previous, level), LumaSrv(current, level),
                usePrior ? flowPyramidSrv_[level + 1].Get() : nullptr
            };
            ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
            ctx->CSSetShaderResources(0, 3, srvs);
            ctx->CSSetUnorderedAccessViews(0, 1, flowPyramidUav_[level].GetAddressOf(), nullptr);
            ctx->CSSetShader(pyramidFlow_.Get(), nullptr, 0);
            ctx->Dispatch((flowW + 7) / 8, (flowH + 7) / 8, 1);
            ID3D11UnorderedAccessView* clear = nullptr;
            ctx->CSSetUnorderedAccessViews(0, 1, &clear, nullptr);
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
        return true;
    };

    // Flow is anchored at the current image and points to the previous one.
    // Fit global priors from raw local vectors before neighbour propagation so
    // propagated samples can never reinforce their own scene-motion model.
    hasReverseFlow_ = false;
    hasGlobalMotionModels_ = false;
    const bool forwardPyramidReady = usePyramidFlow_ && computePyramidDirection(a_, b_);
    if (usePyramidFlow_ && !forwardPyramidReady)
        LOGW("FrameGen: forward pyramid setup failed; falling back to single-scale flow for this pair");

    if (forwardPyramidReady) {
        const bool forwardModelReady = !fast_ && globalMotionFitAvailable_ && useBidirectionalFlow_ &&
            FitGlobalMotion(flowBSrv_.Get(), globalMotionForwardUav_.Get());
        const bool forwardPropagationReady = !fast_ && flowPropagationAvailable_ && PropagateLowTextureFlow(
            flowBSrv_.Get(), flowConfidenceDetailsSrv_.Get(), b_.quartSrv.Get(),
            flowPropagatedUav_.Get(), flowConfidencePropagatedUav_.Get(),
            flowProvenancePropagatedUav_.Get());
        if (forwardPropagationReady) {
            ctx->CopyResource(flowForward_.Get(), flowPropagated_.Get());
            ctx->CopyResource(flowForwardConfidenceDetails_.Get(), flowConfidencePropagated_.Get());
            ctx->CopyResource(flowForwardProvenance_.Get(), flowProvenancePropagated_.Get());
        } else {
            ctx->CopyResource(flowForward_.Get(), flowB_.Get());
            ctx->CopyResource(flowForwardConfidenceDetails_.Get(), flowConfidenceDetails_.Get());
            ctx->ClearUnorderedAccessViewFloat(flowForwardProvenanceUav_.Get(), clearProvenance);
        }
        hasGlobalMotionModels_ = forwardModelReady;
    } else {
        computeDirection(a_, b_);
        ctx->CopyResource(flowForward_.Get(), flowB_.Get());
        ctx->CopyResource(flowForwardConfidenceDetails_.Get(), flowConfidenceDetails_.Get());
        ctx->ClearUnorderedAccessViewFloat(flowForwardProvenanceUav_.Get(), clearProvenance);
    }

    // Balanced/Quality also estimate reverse flow for forward/backward checks.
    // The reverse direction gets its own independent propagation pass.
    if (useBidirectionalFlow_) {
        bool reversePyramidReady = false;
        if (forwardPyramidReady) {
            reversePyramidReady = computePyramidDirection(b_, a_);
            if (!reversePyramidReady) {
                LOGW("FrameGen: reverse pyramid setup failed; using single-scale reverse flow for this pair");
                computeDirection(b_, a_);
            }
        } else {
            computeDirection(b_, a_);
        }

        const bool reverseModelReady = !fast_ && reversePyramidReady && globalMotionFitAvailable_ &&
            FitGlobalMotion(flowBSrv_.Get(), globalMotionReverseUav_.Get());
        const bool reversePropagationReady = !fast_ && reversePyramidReady && flowPropagationAvailable_ &&
            PropagateLowTextureFlow(flowBSrv_.Get(), flowConfidenceDetailsSrv_.Get(), a_.quartSrv.Get(),
                flowPropagatedUav_.Get(), flowConfidencePropagatedUav_.Get(),
                flowProvenancePropagatedUav_.Get());
        if (!reversePropagationReady) {
            ctx->CopyResource(flowPropagated_.Get(), flowB_.Get());
            ctx->CopyResource(flowConfidencePropagated_.Get(), flowConfidenceDetails_.Get());
            ctx->ClearUnorderedAccessViewFloat(flowProvenancePropagatedUav_.Get(), clearProvenance);
        }
        hasGlobalMotionModels_ = hasGlobalMotionModels_ && reverseModelReady;
        hasReverseFlow_ = true;
    }

    if (fast_) {
        // Both directions have finished. Pyramid level 2 can be reused
        // until the next pair. Its dimensions are ceil(gridSize / 4).
        ID3D11ShaderResourceView* luma[8] = {};
        for (int i=0; i<4; ++i) {
            luma[2*i] = LumaSrv(a_,3-i);
            luma[2*i+1] = LumaSrv(b_,3-i);
        }
        ID3D11ShaderResourceView* empty[8] = {};
        ID3D11UnorderedAccessView* clear = nullptr;
        ctx->CSSetShaderResources(0,8,luma);
        ctx->CSSetUnorderedAccessViews(0,1,flowPyramidUav_[2].GetAddressOf(),nullptr);
        ctx->CSSetShader(wideMotion_.Get(),nullptr,0);
        ctx->Dispatch((gw_+3)/4,(gh_+3)/4,1);
        ctx->CSSetUnorderedAccessViews(0,1,&clear,nullptr);
        ctx->CSSetShaderResources(0,8,empty);

        FgCb prepare = baseParams(hasReverseFlow_ ? 1 : 0, 0);
        prepare.flowClamp = 160.0f;
        prepare.tParam = historyScale;
        UploadCb(ctx, cb_.Get(), prepare);
        ID3D11ShaderResourceView* inputs[] = {flowForwardSrv_.Get(),
            hasReverseFlow_ ? flowPropagatedSrv_.Get() : nullptr,
            a_.quartSrv.Get(), b_.quartSrv.Get(),flowPyramidSrv_[2].Get(),
            historyScale > 0 ? historyGridSrv_.Get() : nullptr,
            historyScale > 0 && hasReverseFlow_ ? hudPrevious_.srv.Get() : nullptr};
        ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
        ctx->CSSetShaderResources(0, 7, inputs);
        ctx->CSSetSamplers(1, 1, samLinear_.GetAddressOf());
        ID3D11UnorderedAccessView* outputs[] = {flowAUav_.Get(), hudCurrent_.uav.Get()};
        ctx->CSSetUnorderedAccessViews(0, 2, outputs, nullptr);
        ctx->CSSetShader(prepareMotion_.Get(), nullptr, 0);
        ctx->Dispatch((gw_+7)/8, (gh_+7)/8, 1);
        ctx->CSSetUnorderedAccessViews(0, 1, &clear, nullptr);
        ID3D11UnorderedAccessView* clearOutputs[2] = {};
        ctx->CSSetUnorderedAccessViews(0, 2, clearOutputs, nullptr);
        ctx->CSSetShaderResources(0, 7, empty);

    }
    ctx->CSSetShader(nullptr, nullptr, 0);
}

bool FrameGen::Init(Device& dev, uint32_t srcW, uint32_t srcH, FgQuality q, float artifactSup, int density) {
    Shutdown();
    if (!srcW || !srcH) {
        LOGE("FrameGen: invalid source dimensions %ux%u", srcW, srcH);
        return false;
    }

    dev_ = &dev;
    w_ = srcW;
    h_ = srcH;
    ApplySettings(q, artifactSup, density);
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
    UINT globalModelFormatSupport = 0;
    const HRESULT globalModelFormatHr = dev.Dev()->CheckFormatSupport(
        DXGI_FORMAT_R32G32B32A32_FLOAT, &globalModelFormatSupport);
    globalMotionFitAvailable_ = SUCCEEDED(globalModelFormatHr) &&
        (globalModelFormatSupport & D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW) != 0;
    if (!globalMotionFitAvailable_)
        LOGW("FrameGen: global-motion prior disabled (RGBA32F typed UAV unsupported)");

    const std::wstring dir = FgShaderDir();
    
    // At 1440p, both Performance and Balanced need the cheaper flow shader
    // path to leave GPU headroom for the captured application. Quality keeps
    // the full-search shader for the larger motion range.
    bool useOptimized = (q != FgQuality::Quality && srcH >= 1440);
    
    if (!toY_.Compile(dev.Dev(), dir + L"\\rgba_to_y.hlsl"))       { Shutdown(); return false; }
    if (!down2x_.Compile(dev.Dev(), dir + L"\\downsample2x.hlsl")) { Shutdown(); return false; }
    if (!pyramidFlow_.Compile(dev.Dev(), dir + L"\\flow_pyramid.hlsl")) { Shutdown(); return false; }
    globalMotionFitAvailable_ = globalMotionFitAvailable_ && globalMotionFit_.Compile(
        dev.Dev(), dir + L"\\global_motion_fit.hlsl");
    if (!globalMotionFitAvailable_)
        LOGW("FrameGen: global-motion prior disabled (shader compile failed): %s",
             globalMotionFit_.LastError().c_str());

    flowPropagationAvailable_ = flowPropagate_.Compile(
        dev.Dev(), dir + L"\\flow_propagate.hlsl");
    if (!flowPropagationAvailable_)
        LOGW("FrameGen: low-texture flow propagation disabled (shader compile failed): %s",
             flowPropagate_.LastError().c_str());
    
    if (!LoadFlowShaders(useOptimized)) { Shutdown(); return false; }
    
    if (!wideMotion_.Compile(dev.Dev(), dir + L"\\wide_motion.hlsl")) {
        LOGE("Wide motion shader: %s",wideMotion_.LastError().c_str());
        Shutdown(); return false;
    }
    if (!prepareMotion_.Compile(dev.Dev(), dir + L"\\prepare_motion.hlsl") ||
        !fastBlend_.Compile(dev.Dev(), dir + L"\\warp_fast.hlsl")) {
        LOGE("Fast shaders: %s %s", prepareMotion_.LastError().c_str(), fastBlend_.LastError().c_str());
        Shutdown(); return false;
    }
#if defined(FS_SURFACE_LIVE_AB)
    if (!surfaceLiveBlend_.Compile(dev.Dev(), dir + L"\\warp_fast.hlsl", "mainLocalSurfaceShared"))
        LOGW("Surface Live A/B unavailable; normal Balanced remains active: %s",
             surfaceLiveBlend_.LastError().c_str());
#endif
#if defined(FS_CONTOUR_AB)
    contourAbAvailable_ = contourBlend_.Compile(dev.Dev(), dir + L"\\warp_fast.hlsl", "mainContourAB");
    if (contourAbAvailable_)
        LOGI("Contour A/B available (Balanced Low latency fixed x2, without VSync)");
    else
        LOGW("Contour A/B INVALID: baseline warp selected: %s", contourBlend_.LastError().c_str());
#endif
    if (!blend_.Compile(dev.Dev(), dir + L"\\warp_blend.hlsl"))    { Shutdown(); return false; }

    cb_        = dev.CreateConstantBuffer(sizeof(FgCb));
    if (globalMotionFitAvailable_)
        globalMotionCb_ = dev.CreateConstantBuffer(sizeof(GlobalMotionFitCb));
    if (flowPropagationAvailable_)
        flowPropagateCb_ = dev.CreateConstantBuffer(sizeof(FlowPropagateCb));
    samPoint_  = dev.CreateSampler(false);
    samLinear_ = dev.CreateSampler(true);

    BuildYChain(a_);
    BuildYChain(b_);

    BuildFlowResources();
    {
        char envBuf[16]{};
        if (GetEnvironmentVariableA("FS_NEURAL_HLSL", envBuf, sizeof(envBuf)) > 0 && std::strcmp(envBuf, "1") == 0)
            SetNeuralHlsl(true);
    }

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
         "estimator=%s, bidirectional=%s, globalMotionPrior=%s, neighbourPropagation=%s, flowClamp=%.1f px)",
         w_, h_, gw_, gh_, coarseR_, refineR_, gridStep_,
         usePyramidFlow_ ? "coarse-to-fine" : "single-scale",
         useBidirectionalFlow_ ? "yes" : "no",
         (!fast_ && usePyramidFlow_ && useBidirectionalFlow_ && globalMotionFitAvailable_) ? "enabled" : "disabled",
         (!fast_ && usePyramidFlow_ && flowPropagationAvailable_) ? "enabled" : "disabled",
         FlowClampPx());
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

void FrameGen::ApplySettings(FgQuality q, float artifactSup, int density) {
    hasGlobalMotionModels_ = false;
    const int previousGridStep = gridStep_;
    const int oldLevels = levels_;
    fast_ = q != FgQuality::Quality;
    levels_ = fast_ ? 4 : kPyramidLevels;
    const bool high = w_ >= 2560 || h_ >= 1440;
    const bool perf = q == FgQuality::Performance;
    coarseR_ = fast_ ? (perf ? 3 : 4) : 7;
    refineR_ = fast_ ? 1 : 2;
    gridStep_ = perf ? (high ? 32 : 24) : (fast_ ? (high ? 24 : 16) : 20);
    if (density > 0) gridStep_ = density == 1 ? 32 : (density == 2 ? 21 : 16);
    useRefine_ = true;
    usePyramidFlow_ = true;
    const bool bidirectional = !perf;
    if (oldLevels != levels_ || useBidirectionalFlow_ != bidirectional)
        lastGridInterval_ = 0.0;
    useBidirectionalFlow_ = bidirectional;
    if (flowA_ && previousGridStep != gridStep_) {
        BuildFlowResources();
    }
    if (levels_ > oldLevels && hasCur_) {
        // Populate extra levels on a live switch to Quality.
        if (hasPrev_) ComputeYChain(a_);
        ComputeYChain(b_);
    }
    // Settings are applied live on the present thread. Use the optimized
    // shader for both non-Quality presets at 1440p and above.
    const bool optimizedShaders = (q != FgQuality::Quality && h_ >= 1440);
    if (dev_ && flowShaderVariantSet_ && optimizedShaders != flowShadersOptimized_ &&
        !LoadFlowShaders(optimizedShaders)) {
        LOGW("FrameGen: keeping the previous flow shader variant after reload failure");
    }
    // Stronger suppression tightens photometric rejection.
    artifactSuppression_ = std::clamp(artifactSup, 0.0f, 1.0f);
    clampFrac_ = 0.020f + 0.060f * (1.0f - artifactSuppression_);
    kOcc_ = 8.0f + 12.0f * artifactSuppression_;
}

void FrameGen::ResetHistory() {
    lastGridInterval_ = 0.0;
    hasPrev_ = false;
    hasCur_ = false;
    hasOutput_ = false;
    hasGlobalMotionModels_ = false;
    neuralPyramidValid_ = false;
    for (int i = 0; i < 5; ++i) {
        neuralEncAValid_[i] = neuralEncBValid_[i] = false;
        neuralRgbAValid_[i] = neuralRgbBValid_[i] = false;
    }
    const float zero[4] = {};
    for (auto& uav : neuralReticleUav_) {
        if (dev_ && uav) dev_->Ctx()->ClearUnorderedAccessViewFloat(uav.Get(), zero);
    }
    neuralReticleIdx_ = 0;
    if (ifrNet_.IsReady()) ifrNet_.ResetHistory();
}

void FrameGen::OnNewRealFrame(CPtr<ID3D11Texture2D>& rgba, CPtr<ID3D11ShaderResourceView>& view, double interval,
                             [[maybe_unused]] bool contourAb) {
#if defined(FS_CONTOUR_AB)
    contourAbActive_ = false;
#endif
    const int timingSlot = neuralHlslEnabled_ ? -1 : BeginGpuTimer(flowTimers_, flowGpuMs_);
    // A previous generated texture belongs to the old interval and must not
    // be held once a new source frame begins the next interval.
    hasOutput_ = false;
    // Rotate: prev <- cur, cur <- new frame; recompute flow for the new segment.
    if (hasCur_) {
        std::swap(a_, b_);
        hasPrev_ = true;
        for (int i = 0; i < 5; ++i) {
            std::swap(neuralEncA_[i], neuralEncB_[i]);
            std::swap(neuralEncASrv_[i], neuralEncBSrv_[i]);
            std::swap(neuralEncAUav_[i], neuralEncBUav_[i]);
            neuralEncAValid_[i] = neuralEncBValid_[i];
            neuralEncBValid_[i] = false;
            std::swap(neuralRgbA_[i], neuralRgbB_[i]);
            std::swap(neuralRgbASrv_[i], neuralRgbBSrv_[i]);
            std::swap(neuralRgbAUav_[i], neuralRgbBUav_[i]);
            neuralRgbAValid_[i] = neuralRgbBValid_[i];
            neuralRgbBValid_[i] = false;
        }
    } else {
        for (int i = 0; i < 5; ++i) {
            neuralEncAValid_[i] = false; neuralEncBValid_[i] = false;
            neuralRgbAValid_[i] = false; neuralRgbBValid_[i] = false;
        }
    }
    // Engine captures into the recycled history texture on its next poll.
    // The pair is always rotated together, including after a history reset.
    std::swap(b_.rgba, rgba);
    std::swap(b_.rgbaSrv, view);
    hasCur_ = true;
    neuralPyramidValid_ = false;
    if (neuralHlslEnabled_) {
        if (ifrNet_.IsReady()) {
            if (!ifrNet_.OnNewRealFrame(b_.rgba.Get())) {
                LOGW("FrameGen: IfrNetD3D12::OnNewRealFrame failed; resetting pair history");
                hasPrev_ = false;
                hasCur_ = false;
                ifrNet_.ResetHistory();
            } else {
                const auto tm = ifrNet_.Timings();
                flowGpuMs_  = tm.encMs + tm.decMs;
                blendGpuMs_ = tm.warpMs;
            }
        }
        EndGpuTimer(flowTimers_, timingSlot);
        return;
    }
    ComputeYChain(b_);
    if (hasPrev_) {
        // Keep the prepared grid until the next pair has been evaluated.
        if (fast_ && lastGridInterval_ > 0.0) {
            std::swap(hudCurrent_, hudPrevious_);
            std::swap(historyGrid_, flowA_);
            std::swap(historyGridSrv_, flowASrv_);
            std::swap(historyGridUav_, flowAUav_);
        }
        const bool validInterval = fast_ && interval > 0.001 && interval < 0.100;
        const double ratio = validInterval && lastGridInterval_ > 0.0
            ? interval / lastGridInterval_ : 0.0;
        RecomputeFlow(ratio >= 0.67 && ratio <= 1.5 ? float(ratio) : 0.0f);
#if defined(FS_CONTOUR_AB)
        contourAbActive_ = contourAb && contourAbAvailable_ && fast_ && hasReverseFlow_;
#endif
        lastGridInterval_ = validInterval ? interval : 0.0;
    }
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

#if defined(FS_SURFACE_LIVE_AB)
// Stop-only RGB parity: no extra bitmap and no timing queries in playout.
bool StageSurfaceBytes(ID3D11Device* device, ID3D11DeviceContext* context,
                     ID3D11Texture2D* source, CPtr<ID3D11Texture2D>& staging) {
    D3D11_TEXTURE2D_DESC desc{};
    source->GetDesc(&desc);
    if (desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM) return false;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    desc.MiscFlags = 0;
    if (FAILED(device->CreateTexture2D(&desc, nullptr, staging.GetAddressOf()))) return false;
    context->CopyResource(staging.Get(), source);
    return true;
}

struct SurfaceReuseCoverage {
    uint64_t reference=0, kept=0, added=0;
};

bool CompareSurfaceBytes(ID3D11DeviceContext* context, ID3D11Texture2D* reference,
                         ID3D11Texture2D* candidate, uint32_t width, uint32_t height,
                         uint64_t& different, SurfaceReuseCoverage* coverage = nullptr) {
    D3D11_MAPPED_SUBRESOURCE old{}, now{};
    if (FAILED(context->Map(reference, 0, D3D11_MAP_READ, 0, &old))) return false;
    if (FAILED(context->Map(candidate, 0, D3D11_MAP_READ, 0, &now))) {
        context->Unmap(reference, 0);
        return false;
    }
    if (!old.pData || !now.pData || uint64_t(width)*4u > old.RowPitch ||
        uint64_t(width)*4u > now.RowPitch) {
        context->Unmap(candidate,0);
        context->Unmap(reference,0);
        return false;
    }
    different = 0;
    if (coverage) *coverage = {};
    for (uint32_t y = 0; y < height; ++y) {
        const auto* a = static_cast<const uint8_t*>(old.pData) + size_t(y)*old.RowPitch;
        const auto* b = static_cast<const uint8_t*>(now.pData) + size_t(y)*now.RowPitch;
        for (uint32_t x = 0; x < width; ++x, a+=4, b+=4) {
            if (coverage) {
                const bool ref=a[3]==surface_probe::kAccepted, next=b[3]==surface_probe::kAccepted;
                coverage->reference += ref;
                coverage->kept += ref && next;
                coverage->added += !ref && next;
            } else {
                different += a[0]!=b[0] || a[1]!=b[1] || a[2]!=b[2];
            }
        }
    }
    context->Unmap(candidate, 0);
    context->Unmap(reference, 0);
    return true;
}
#endif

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

bool ReadLayerGrid(ID3D11Device* device, ID3D11DeviceContext* context,
                   ID3D11Texture2D* source, uint32_t width, uint32_t height,
                   std::vector<std::array<float, 4>>& cells) {
    D3D11_TEXTURE2D_DESC desc{};
    source->GetDesc(&desc);
    if (desc.Width != width || desc.Height != height || desc.ArraySize != 1 ||
        desc.MipLevels != 1 || desc.SampleDesc.Count != 1 ||
        desc.Format != DXGI_FORMAT_R16G16B16A16_FLOAT) return false;
    cells.resize(size_t(width) * height);
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    desc.MiscFlags = 0;
    CPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&desc, nullptr, staging.GetAddressOf()))) return false;
    context->CopyResource(staging.Get(), source);
    D3D11_MAPPED_SUBRESOURCE map{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &map))) return false;
    for (uint32_t y = 0; y < height; ++y) {
        const auto* row = reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(map.pData) + size_t(y) * map.RowPitch);
        for (uint32_t x = 0; x < width; ++x) {
            auto& cell = cells[size_t(y) * width + x];
            for (size_t c = 0; c < cell.size(); ++c)
                cell[c] = HalfToFloat(row[size_t(x) * 4 + c]);
        }
    }
    context->Unmap(staging.Get(), 0);
    return true;
}

bool SaveBalancedLayerDiagnostic(ID3D11Device* device, ID3D11DeviceContext* context,
                                 ID3D11Buffer* cb, ID3D11SamplerState* sampler,
                                 ID3D11Texture2D* primary,
                                 ID3D11ShaderResourceView* const (&inputs)[6],
                                 const FgCb& p, const std::filesystem::path& csv) {
    if (!cb || !sampler || !primary ||
        std::any_of(std::begin(inputs), std::end(inputs), [](auto* srv) { return !srv; }))
        return false;
    const uint32_t w = p.dstSize[0], h = p.dstSize[1];
    if (!w || !h) return false;

    // Only the stop-time exporter calls this helper. No extra allocation,
    // copy, shader dispatch or readback takes place during capture/playout.
    CShader probe;
    if (!probe.Compile(device, FgShaderDir() + L"\\diagnostic_layers.hlsl")) return false;
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = w; desc.Height = h; desc.MipLevels = 1; desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    CPtr<ID3D11Texture2D> alternate;
    CPtr<ID3D11UnorderedAccessView> uav;
    if (FAILED(device->CreateTexture2D(&desc, nullptr, alternate.GetAddressOf())) ||
        FAILED(device->CreateUnorderedAccessView(alternate.Get(), nullptr, uav.GetAddressOf())))
        return false;
    D3D11_MAPPED_SUBRESOURCE map{};
    if (FAILED(context->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) return false;
    std::memcpy(map.pData, &p, sizeof(p));
    context->Unmap(cb, 0);
    context->CSSetConstantBuffers(0, 1, &cb);
    context->CSSetSamplers(1, 1, &sampler);
    context->CSSetShaderResources(0, 6, inputs);
    context->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
    context->CSSetShader(probe.Get(), nullptr, 0);
    context->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
    ID3D11UnorderedAccessView* clearUav = nullptr;
    context->CSSetUnorderedAccessViews(0, 1, &clearUav, nullptr);
    ID3D11ShaderResourceView* clearSrv[6]{};
    context->CSSetShaderResources(0, 6, clearSrv);
    context->CSSetShader(nullptr, nullptr, 0);

    std::vector<std::array<float, 4>> first, second;
    if (!ReadLayerGrid(device, context, primary, w, h, first) ||
        !ReadLayerGrid(device, context, alternate.Get(), w, h, second)) return false;
    std::ofstream out(csv, std::ios::trunc);
    if (!out) return false;
    out << "grid_x,grid_y,primary_dx_px,primary_dy_px,primary_support,primary_fb,"
           "alternate_valid,alternate_dx_px,alternate_dy_px,alternate_support\n";
    out << std::fixed << std::setprecision(6);
    auto finite = [](const auto& cell) {
        return std::all_of(cell.begin(), cell.end(), [](float v) { return std::isfinite(v); });
    };
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            const auto& a = first[i]; const auto& b = second[i];
            const bool validA = finite(a) && a[2] >= 0.06f;
            const bool validB = validA && finite(b) && b[2] > 0;
            out << x << ',' << y << ','
                << (validA ? a[0] / a[2] : 0.f) << ',' << (validA ? a[1] / a[2] : 0.f) << ','
                << (validA ? a[2] : 0.f) << ',' << (validA ? a[3] / a[2] : 0.f) << ','
                << (validB ? 1 : 0) << ',' << (validB ? b[0] : 0.f) << ','
                << (validB ? b[1] : 0.f) << ',' << (validB ? b[2] : 0.f) << '\n';
        }
    }
    return out.flush().good();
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
                            ID3D11Texture2D* provenanceTexture,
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

    std::vector<uint8_t> provenance(count, 0u);
    if (provenanceTexture) {
        D3D11_TEXTURE2D_DESC provenanceDesc{};
        provenanceTexture->GetDesc(&provenanceDesc);
        if (provenanceDesc.Format != DXGI_FORMAT_R8_UNORM ||
            provenanceDesc.Width != gridWidth || provenanceDesc.Height != gridHeight)
            return false;
        provenanceDesc.Usage = D3D11_USAGE_STAGING;
        provenanceDesc.BindFlags = 0;
        provenanceDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        provenanceDesc.MiscFlags = 0;
        CPtr<ID3D11Texture2D> provenanceStaging;
        if (FAILED(device->CreateTexture2D(&provenanceDesc, nullptr,
                                            provenanceStaging.GetAddressOf())))
            return false;
        context->CopyResource(provenanceStaging.Get(), provenanceTexture);
        D3D11_MAPPED_SUBRESOURCE provenanceMapped{};
        if (FAILED(context->Map(provenanceStaging.Get(), 0, D3D11_MAP_READ, 0,
                                &provenanceMapped)))
            return false;
        for (uint32_t y = 0; y < gridHeight; ++y) {
            const auto* row = static_cast<const uint8_t*>(provenanceMapped.pData) +
                              size_t(y) * static_cast<size_t>(provenanceMapped.RowPitch);
            for (uint32_t x = 0; x < gridWidth; ++x)
                provenance[size_t(y) * size_t(gridWidth) + size_t(x)] = row[x] >= 128u ? 1u : 0u;
        }
        context->Unmap(provenanceStaging.Get(), 0);
    }

    std::ofstream flowCsv(directory / (filePrefix + "flow_vectors.csv"), std::ios::trunc);
    if (!flowCsv) return false;
    flowCsv << "grid_x,grid_y,dx_source_px,dy_source_px,final_confidence,sad,"
               "uniqueness,texture_confidence,match_confidence,edge_confidence,propagated\n"
            << std::fixed << std::setprecision(6);
    for (uint32_t y = 0; y < gridHeight; ++y) {
        for (uint32_t x = 0; x < gridWidth; ++x) {
            const size_t index = size_t(y) * size_t(gridWidth) + size_t(x);
            const auto& parts = confidenceParts[index];
            flowCsv << x << ',' << y << ',' << dx[index] << ',' << dy[index] << ','
                    << confidence[index] << ',' << sad[index] << ','
                    << parts[0] << ',' << parts[1] << ',' << parts[2] << ','
                    << parts[3] << ',' << (provenance[index] ? 1 : 0) << '\n';
        }
    }
    if (!flowCsv.good()) return false;

    const uint64_t outputBytes = uint64_t(sourceWidth) * uint64_t(sourceHeight) * 4ull;
    if (!sourceWidth || !sourceHeight || outputBytes > uint64_t(std::numeric_limits<size_t>::max()))
        return false;
    std::vector<uint8_t> vectorPixels(static_cast<size_t>(outputBytes));
    std::vector<uint8_t> confidencePixels(static_cast<size_t>(outputBytes));
    std::vector<uint8_t> provenancePixels(static_cast<size_t>(outputBytes));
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

            auto* provenancePixel = provenancePixels.data() + pixelIndex;
            if (provenance[flowIndex]) {
                provenancePixel[0] = 235; // B: cyan/blue for propagated flow
                provenancePixel[1] = 210;
                provenancePixel[2] = 24;
            } else {
                provenancePixel[0] = 32;
                provenancePixel[1] = 32;
                provenancePixel[2] = 32;
            }
            provenancePixel[3] = 255;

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
    if (provenanceTexture) {
        saved = WriteBmp32(directory / (filePrefix + "flow_provenance.bmp"),
                           sourceWidth, sourceHeight, provenancePixels) && saved;
    }
    static const std::array<const char*, 4> componentNames = {
        "confidence_uniqueness.bmp", "confidence_texture.bmp",
        "confidence_match.bmp", "confidence_edge.bmp"
    };
    for (size_t component = 0; component < componentNames.size(); ++component) {
        saved = WriteBmp32(directory / (filePrefix + componentNames[component]),
                           sourceWidth, sourceHeight, componentPixels[component]) && saved;
    }
    return saved;
}


#if defined(FS_SURFACE_PROBE)
bool SaveSurfaceProbeSpans(ID3D11Device* device, ID3D11DeviceContext* context,
                           ID3D11Texture2D* mask, uint32_t width, uint32_t height,
                           const std::filesystem::path& file, uint64_t& accepted, bool& truncated) {
    if (!device || !context || !mask || !width || !height) return false;
    D3D11_TEXTURE2D_DESC desc{};
    mask->GetDesc(&desc);
    if (desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM ||
        desc.Width != width || desc.Height != height) return false;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    desc.MiscFlags = 0;
    CPtr<ID3D11Texture2D> staging;
    if (FAILED(device->CreateTexture2D(&desc, nullptr, staging.GetAddressOf()))) return false;
    std::ofstream out(file, std::ios::trunc);
    if (!out) return false;
    out << "y,x_begin,x_end_exclusive,reason\n";
    context->CopyResource(staging.Get(), mask);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) return false;
    accepted = 0;
    if (!mapped.pData || uint64_t(width)*4u > mapped.RowPitch) {
        context->Unmap(staging.Get(), 0);
        return false;
    }
    constexpr uint32_t maxSpans = 32768;
    uint32_t spansWritten = 0;
    for (uint32_t y = 0; y < height; ++y) {
        const auto* row = static_cast<const uint8_t*>(mapped.pData) + size_t(y)*mapped.RowPitch;
        accepted += surface_probe::ForEachSpan(row, width, [&](uint32_t begin, uint32_t end) {
            if (spansWritten < maxSpans) {
                out << y << ',' << begin << ',' << end << ',' << int(surface_probe::kAccepted) << '\n';
                ++spansWritten;
            } else {
                truncated = true;
            }
        });
    }
    context->Unmap(staging.Get(), 0);
    out.flush();
    return out.good();
}
#endif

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
    std::array<uint64_t, 26> reasonCounts{};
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
            const uint8_t warpValid = (reason == 0 || reason == 5 || reason == 7 || reason == 14 || reason == 15 || reason == 19 || reason == 21 || reason == 23 || reason == 24 || reason == 25) ? 255 : 0;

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
            // 0 green=local warp; 1 red=flow; 2 orange=bidirectional; 3 blue=photo;
            // 4 purple=extrapolation rejected; 5 cyan=global prior warp;
            // 6 gray=legacy global rejection; 7 lime=neighbour propagation;
            // 8 purple=model quality; 9 orange=texture/edge; 10 magenta=bounds;
            // 11 red-orange=FB; 12 blue=photo; 13 yellow=combined confidence.
            auto* reasonPixel = reasonPixels.data() + pixelOffset;
            switch (reason) {
            case 0: reasonPixel[0] = 40;  reasonPixel[1] = 210; reasonPixel[2] = 40;  break;
            case 1: reasonPixel[0] = 30;  reasonPixel[1] = 30;  reasonPixel[2] = 235; break;
            case 2: reasonPixel[0] = 20;  reasonPixel[1] = 150; reasonPixel[2] = 255; break;
            case 3: reasonPixel[0] = 240; reasonPixel[1] = 80;  reasonPixel[2] = 20;  break;
            case 4: reasonPixel[0] = 210; reasonPixel[1] = 40;  reasonPixel[2] = 190; break;
            case 5: reasonPixel[0] = 220; reasonPixel[1] = 190; reasonPixel[2] = 20;  break;
            case 6: reasonPixel[0] = 110; reasonPixel[1] = 110; reasonPixel[2] = 110; break;
            case 7: reasonPixel[0] = 40;  reasonPixel[1] = 245; reasonPixel[2] = 160; break;
            case 8: reasonPixel[0] = 150; reasonPixel[1] = 30;  reasonPixel[2] = 170; break;
            case 9: reasonPixel[0] = 0;   reasonPixel[1] = 145; reasonPixel[2] = 255; break;
            case 10: reasonPixel[0] = 190; reasonPixel[1] = 0;  reasonPixel[2] = 190; break;
            case 11: reasonPixel[0] = 0;  reasonPixel[1] = 80;  reasonPixel[2] = 255; break;
            case 12: reasonPixel[0] = 255; reasonPixel[1] = 90; reasonPixel[2] = 0;  break;
            case 13: reasonPixel[0] = 0;  reasonPixel[1] = 235; reasonPixel[2] = 255; break;
            case 14: reasonPixel[0] = 220; reasonPixel[1] = 60; reasonPixel[2] = 140; break;
            case 15: reasonPixel[0] = 160; reasonPixel[1] = 200; reasonPixel[2] = 70; break;
            case 16: reasonPixel[0] = 40; reasonPixel[1] = 40; reasonPixel[2] = 175; break;
            case 17: reasonPixel[0] = 90; reasonPixel[1] = 90; reasonPixel[2] = 90; break;
            case 18: reasonPixel[0] = 255; reasonPixel[1] = 255; reasonPixel[2] = 255; break;
            case 19: reasonPixel[0] = 170; reasonPixel[1] = 255; reasonPixel[2] = 60; break;
            case 20: reasonPixel[0] = 220; reasonPixel[1] = 110; reasonPixel[2] = 35; break;
            case 21: reasonPixel[0] = 255; reasonPixel[1] = 220; reasonPixel[2] = 100; break;
            case 22: reasonPixel[0] = 235; reasonPixel[1] = 235; reasonPixel[2] = 130; break;
            case 23: reasonPixel[0] = 45; reasonPixel[1] = 185; reasonPixel[2] = 110; break;
            case 24: reasonPixel[0] = 60; reasonPixel[1] = 180; reasonPixel[2] = 245; break;
            case 25: reasonPixel[0] = 100; reasonPixel[1] = 220; reasonPixel[2] = 210; break;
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
            if (reason < reasonCounts.size()) ++reasonCounts[reason];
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
    static const std::array<const char*, 26> reasonNames = {
        "local_warp_used", "flow_confidence_below_0.12",
        "bidirectional_gate_below_0.12", "combined_prediction_below_0.20",
        "extrapolation_prediction_rejected", "global_motion_prior_warp_used",
        "global_motion_prior_rejected_legacy", "neighbour_flow_propagated_warp_used",
        "global_prior_model_quality_rejected", "global_prior_texture_or_edge_protected",
        "global_prior_out_of_bounds", "global_prior_forward_backward_rejected",
        "global_prior_photometric_rejected", "global_prior_combined_confidence_rejected",
        "partial_local_warp", "partial_symmetric_prior",
        "grid_unsupported_or_outside", "grid_static", "stable_screen_edge", "edge_recovery",
        "grid_photometric_rejected", "grid_one_sided_border", "temporal_hud_protected",
        "balanced_grid_hole_recovered", "balanced_visibility_reconstructed", "contour_tile_ab"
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
            << "local_flow_or_global_model_confidence," << std::setprecision(6)
            << confidenceSums[0] / double(pixelCount) << '\n'
            << "forward_backward_confidence," << confidenceSums[1] / double(pixelCount) << '\n'
            << "photometric_confidence," << confidenceSums[2] / double(pixelCount) << '\n'
            << "combined_prediction_confidence," << confidenceSums[3] / double(pixelCount) << '\n';
    return saved && summary.good();
}

bool SaveGlobalMotionModelsCsv(ID3D11Device* device, ID3D11DeviceContext* context,
                               ID3D11Texture2D* forwardTexture,
                               ID3D11Texture2D* reverseTexture,
                               bool modelsDispatched,
                               const std::filesystem::path& directory) {
    if (!device || !context) return false;

    auto readModel = [&](ID3D11Texture2D* source, std::array<float, 12>& values) {
        D3D11_TEXTURE2D_DESC desc{};
        source->GetDesc(&desc);
        if (desc.Width != 3 || desc.Height != 1 ||
            desc.Format != DXGI_FORMAT_R32G32B32A32_FLOAT) return false;
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        desc.MiscFlags = 0;
        CPtr<ID3D11Texture2D> staging;
        if (FAILED(device->CreateTexture2D(&desc, nullptr, staging.GetAddressOf()))) return false;
        context->CopyResource(staging.Get(), source);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) return false;
        const auto* row = static_cast<const uint8_t*>(mapped.pData);
        for (size_t i = 0; i < values.size(); ++i) {
            float value = 0.0f;
            std::memcpy(&value, row + i * sizeof(float), sizeof(float));
            values[i] = std::isfinite(value) ? value : 0.0f;
        }
        context->Unmap(staging.Get(), 0);
        return true;
    };

    std::array<float, 12> forward{};
    std::array<float, 12> reverse{};
    if (modelsDispatched) {
        if (!forwardTexture || !reverseTexture ||
            !readModel(forwardTexture, forward) || !readModel(reverseTexture, reverse))
            return false;
    }

    std::ofstream csv(directory / "global_motion_models.csv", std::ios::trunc);
    if (!csv) return false;
    csv << "direction,dx_c0,dx_cx,dx_cy,dy_c0,dy_cx,dy_cy,confidence,support,"
           "base_weight,mean_residual,valid,spatial_coverage\n"
        << std::fixed << std::setprecision(7);
    auto writeRow = [&](const char* direction, const std::array<float, 12>& model) {
        csv << direction << ',' << model[0] << ',' << model[1] << ',' << model[2] << ','
            << model[3] << ',' << model[4] << ',' << model[5] << ','
            << model[6] << ',' << model[7] << ',' << model[8] << ','
            << model[9] << ',' << (model[10] >= 0.5f ? 1 : 0) << ',' << model[11] << '\n';
    };
    writeRow("forward_B_to_A", forward);
    writeRow("reverse_A_to_B", reverse);
    return csv.good();
}


} // namespace

bool FrameGen::DumpDiagnosticSegment(const std::wstring& directory,
                                     double sourceCaptureA, double sourceCaptureB,
                                     double playoutPtsA, double playoutPtsB,
                                     int factor, bool includeGeneratedEndpoint,
                                     const FrameSchedule* adaptive) {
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
    if (neuralHlslEnabled_) {
        // Stop-only midpoint replay. No classical flow or stale decision maps.
        auto save = [&](ID3D11Texture2D* tex, const wchar_t* name) {
            return SaveTextureBmp(dev_->Dev(), dev_->Ctx(), tex, outputDirectory / name);
        };
        bool saved = save(a_.rgba.Get(), L"source_A.bmp");
        saved = save(b_.rgba.Get(), L"source_B.bmp") && saved;
        std::ofstream meta(outputDirectory / "neural_pair.txt");
        if (ifrNet_.IsReady() && ifrNet_.ArchId() == 10) {
            // Reuse the same D3D12 pair and midpoint flow for all comparisons.
            const wchar_t* files[] = {L"generated_01_t_0.500.bmp", L"no_hud.bmp",
                L"no_boundary.bmp", L"both_off.bmp", L"hud_lock.bmp",
                L"boundary_choice.bmp", L"motion_raw.bmp"};
            meta << "FSNW=10 D3D12 midpoint=0.5 flow=" << ifrNet_.FlowWidth() << "x"
                 << ifrNet_.FlowHeight() << " xe=" << ifrNet_.XeMask()
                 << " live_view=" << guardView_ << " interval_ms="
                 << (sourceCaptureB-sourceCaptureA)*1000.0 << "\n"
                 << "0 original, 1 no HUD, 2 no boundary, 3 both off\n"
                 << "4 HUD weight; 5 red/green = candidate A/B, black = unchanged\n"
                 << "6 pre-selection B-A displacement: RG=0.5+xy/64, B=length/32 (clipped)\n";
            for (uint32_t view = 0; view < 7; ++view) {
                if (!ifrNet_.Generate(0.5, out_.Get(), false, view)) {
                    LOGW("Guard replay failed at view %u", view);
                    return false;
                }
                saved = save(out_.Get(), files[view]) && saved;
            }
            meta.flush();
            if (!saved || !meta.good()) return false;
            std::ofstream page(outputDirectory / "compare.html");
            page << R"HTML(<!doctype html><meta charset="utf-8"><title>FlowScale | t=0.5</title>
<style>body{margin:0;background:#14181e;color:white;font:14px system-ui}
nav{position:fixed;inset:0 0 auto;padding:10px;background:#202733}
button{color:white;background:#37455a;border:0;border-radius:4px;padding:7px;margin:2px;cursor:pointer}
.active{background:#086a69}img{display:block;image-rendering:pixelated}</style>
<nav></nav><main></main><script>
const bar=document.querySelector('nav'), box=document.querySelector('main');
const labels=['Original','No HUD','No boundary','Both off','HUD lock','Boundary','Motion','Source A','Source B'];
const names=['generated_01_t_0.500','no_hud','no_boundary','both_off','hud_lock','boundary_choice','motion_raw','source_A','source_B'];
let zoom=1,selected=0;
function button(label,fn){const b=document.createElement('button');b.textContent=label;b.onclick=fn;bar.append(b);return b}
function show(i){selected=i;buttons.forEach((b,j)=>b.classList.toggle('active',i===j));
images.forEach((im,j)=>im.style.display=i===j?'block':'none')}
const images=names.map(n=>{const im=new Image();im.src=n+'.bmp';box.append(im);return im});
const buttons=labels.map((n,i)=>button((i+1)+' '+n,()=>show(i)));
for(const z of [1,2,4])button(z+'x',()=>{const x=scrollX+innerWidth/2,y=scrollY+innerHeight/2-bar.offsetHeight;
images.forEach(im=>im.width=images[0].naturalWidth*z);
scrollTo(x*z/zoom-innerWidth/2,y*z/zoom-innerHeight/2+bar.offsetHeight);zoom=z});
onkeydown=e=>{if(/^[1-9]$/.test(e.key))show(+e.key-1)};
onresize=()=>box.style.paddingTop=bar.offsetHeight+'px';onresize();show(0);
</script>)HTML";
            return page.flush().good();
        }
        meta << "FSNW=" << neuralHlslVersion_ << " grid=" << neuralArrW_ << "x" << neuralArrH_
             << " performance=" << neuralPerformance_ << " midpoint=0.5 interval_ms="
             << (sourceCaptureB-sourceCaptureA)*1000.0 << "\n";
        const wchar_t* files[] = {L"generated_01_t_0.500.bmp",L"warp_A.bmp",L"warp_B.bmp",
                                  L"visibility_A_white.bmp",L"before_HUD.bmp",L"alignment.bmp",L"native.bmp",L"hud_guard.bmp",L"unguarded.bmp"};
        for (uint32_t view=0; view<9; ++view) {
            if (!DispatchNeuralHlsl(0.5, outUav_.Get(), view)) return false;
            saved = save(out_.Get(), files[view]) && saved;
        }
        meta << "lean_local_requested=" << leanLocal_ << "\n";
        meta << "hud_guard=" << guardEnabled_ << " pair_conv=" << pairConvEnabled_ << "\n";
        meta << "alignment_available=" << (align_.args ? 1 : 0) << "\n";
        // Stop-only readback. The live path never maps a GPU result.
        if (align_.decision.tex) {
            D3D11_TEXTURE2D_DESC desc{};
            align_.decision.tex->GetDesc(&desc);
            desc.Usage=D3D11_USAGE_STAGING;
            desc.BindFlags=0;
            desc.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
            CPtr<ID3D11Texture2D> staging;
            if (SUCCEEDED(dev_->Dev()->CreateTexture2D(&desc,nullptr,staging.GetAddressOf()))) {
                auto* ctx=dev_->Ctx();
                ctx->CopyResource(staging.Get(),align_.decision.tex.Get());
                D3D11_MAPPED_SUBRESOURCE mapped{};
                if (SUCCEEDED(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&mapped))) {
                    const auto* v=static_cast<const float*>(mapped.pData);
                    meta << "alignment_active=" << v[2] << " support=" << v[3]
                         << " proposal_x_px=" << 2*v[0]*w_ << " proposal_y_px=" << 2*v[1]*h_ << "\n";
                    ctx->Unmap(staging.Get(),0);
                }
            }
        }
        return saved && meta.good();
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
                ? flow::PyramidSearchRangePixels(coarseR_, refineR_, levels_)
                : float(coarseR_ * 4 + (useRefine_ ? refineR_ * 2 : 0))) << '\n'
         << "flow_clamp_px=" << FlowClampPx() << '\n'
         << "artifact_suppression=" << artifactSuppression_ << '\n'
         << "pipeline=" << (fast_ ? "prepared_grid" : "quality_affine") << '\n'
         << "pyramid_levels=" << levels_ << '\n'
         << "flow_gpu_ema_ms=" << flowGpuMs_ << '\n'
         << "blend_gpu_ema_ms=" << blendGpuMs_ << '\n';
    if (!fast_) info << "flow_confidence_threshold=0.12\n"
         << "bidirectional_confidence_threshold=0.12\n"
         << "combined_prediction_confidence_threshold=0.20\n"
         << "forward_backward_tolerance_px=max(2.5,flow_magnitude_px*0.20)\n"
         << "photometric_scale=max(tau*2.0,0.045)\n";
    info << "photometric_tau=" << tau_ << '\n'
         << "occlusion_strength=" << kOcc_ << '\n'
         << "coarse_search_radius=" << coarseR_ << '\n'
         << "refine_search_radius=" << refineR_ << '\n'
         << "refinement_enabled=" << (useRefine_ ? "yes" : "no") << '\n'
         << "adaptive=" << (adaptive ? "yes" : "no") << '\n'
         << "factor=" << safeFactor << '\n'
         << "include_generated_endpoint=" << (includeGeneratedEndpoint ? "yes" : "no") << '\n'
         << "estimator=" << (usePyramidFlow_ ? "coarse-to-fine" : "single-scale") << '\n'
         << "bidirectional_flow=" << (useBidirectionalFlow_ ? "yes" : "no") << '\n'
         << "flow_direction=forward_current_B_to_previous_A\n"
         << "reverse_flow_direction=previous_A_to_current_B\n"
         << "flow_channels=R:dx_px,G:dy_px,B:final_confidence,A:SAD (RGBA16_FLOAT)\n"
         << "confidence_components=R:uniqueness,G:2d_texture,B:match,A:edge_strength (RGBA16_FLOAT)\n"
         << "confidence_policy=global_distinct_peak_uniqueness_plus_local_texture_and_match\n"
         << "confidence_uniqueness=coarsest_distinct_peak_relative_margin_scale_2.5\n"
         << "confidence_peak_suppression_radius=max(1,coarse_search_radius/3)\n"
         << "confidence_pyramid_policy=carry_global_uniqueness; refresh_local_texture_and_match\n"
         << "confidence_texture=structure_tensor_min_eigenvalue_sqrt_scale_0.05\n"
         << "confidence_edge=structure_tensor_max_eigenvalue_sqrt_scale_0.05\n"
         << "prior_vector_filter=5_sample_cross_vector_medoid\n"
         << "flow_grid_mapping=cell_centers_from_actual_level_dimensions\n";
    if (fast_) {
        info << "wide_search=16x8_then_8_4_2_refinement\nhistory_candidate=validated_grid\nwide_limit_px=160\n"
             << "warp_forward_sampling=resampled_premultiplied_grid\n"
             << "flow_vectors=raw_seeds_before_grid_preparation\n"
             << "global_motion_model_dispatched=no\n"
             << "decision_metrics=support,agreement,photo,warp_weight\n"
             << "fallback_reason_codes=0:full,14:partial,16:unsupported_or_outside,17:static,18:stable_screen_edge,19:edge_recovery,20:photometric_rejected,21:one_sided_border,22:temporal_hud_protected,23:balanced_grid_hole_recovered,24:balanced_visibility_reconstructed,25:contour_tile_ab\n";
    } else info
         << "warp_forward_sampling=confidence_weighted_one_fixed_point_resample_at_current_source_uv\n"
         << "warp_reverse_sampling=confidence_weighted_at_previous_source_uv\n"
         << "decision_masks=R:flow_valid,G:bidirectional_gate_valid,B:combined_photometric_gate_valid,A:fallback_reason_code\n"
         << "decision_metrics=R:flow_confidence,G:forward_backward_consistency,B:photometric_confidence,A:combined_prediction_confidence\n"
         << "fallback_reason_codes=0:local_warp,1:flow_confidence,2:bidirectional_gate,3:combined_prediction_confidence,4:extrapolation_rejected,5:global_prior_warp,6:legacy_global_rejected,7:neighbour_flow_propagated_warp,8:global_model_quality,9:global_texture_or_edge_protected,10:global_out_of_bounds,11:global_forward_backward,12:global_photometric,13:global_combined_prediction,14:partial_local_warp,15:partial_symmetric_prior,18:stable_screen_edge,19:edge_recovery\n"
         << "global_motion_prior=robust_affine_ransac_plus_two_tukey_irls_rounds\n"
         << "low_texture_flow_propagation=edge_aware_confidence_weighted_tukey_neighbourhood\n"
         << "propagation_radius_grid_cells=3\n"
         << "propagation_anchor_confidence=0.12\n"
         << "propagation_min_output_confidence=0.12\n"
         << "propagation_luma_path_barrier=exp(-max_adjacent_grid_luma_jump/0.10)\n"
         << "global_motion_prior_enabled=" << ((!fast_ && usePyramidFlow_ && useBidirectionalFlow_ && globalMotionFitAvailable_) ? "yes" : "no") << '\n'
         << "global_motion_shader_available=" << (globalMotionFitAvailable_ ? "yes" : "no") << '\n'
         << "flow_propagation_shader_available=" << (flowPropagationAvailable_ ? "yes" : "no") << '\n'
         << "global_motion_model_dispatched=" << (hasGlobalMotionModels_ ? "yes" : "no") << '\n'
         << "global_motion_sample_stride=" << ModelStride() << "_flow_grid_cells\n"
         << "global_motion_min_sample_confidence=0.035\n"
         << "global_motion_robust_scale_px=6.0\n"
         << "global_motion_ransac_hypotheses=64\n"
         << "global_motion_min_support=16\n"
         << "global_motion_min_quadrants=3_of_4\n"
         << "global_motion_low_texture_threshold=0.25\n"
         << "global_motion_edge_confidence_max=0.35\n"
         << "global_prior_model_confidence_min=0.10 (model-level gate only; not multiplied per pixel)\n"
         << "global_prior_model_support_min=16\n"
         << "global_prior_model_spatial_coverage_min=0.75\n"
         << "global_prior_pixel_consistency_min=0.25\n"
         << "global_prior_pixel_photometric_min=0.20\n"
         << "global_prior_pixel_prediction_min=0.18\n"
         << "global_prior_pixel_prediction=consistency_confidence*photometric_confidence\n";
    info
         << "source_capture_A_qpc_seconds=" << std::setprecision(9) << sourceCaptureA << '\n'
         << "source_capture_B_qpc_seconds=" << sourceCaptureB << '\n'
         << "source_interval_ms=" << (sourceCaptureB - sourceCaptureA) * 1000.0 << '\n'
         << "playout_pts_A_qpc_seconds=" << playoutPtsA << '\n'
         << "playout_pts_B_qpc_seconds=" << playoutPtsB << '\n';
    info.flush();
    if (!info.good()) return false;
    if (!SaveGlobalMotionModelsCsv(dev_->Dev(), dev_->Ctx(),
                                   globalMotionForward_.Get(), globalMotionReverse_.Get(),
                                   hasGlobalMotionModels_, outputDirectory)) {
        LOGW("Frame diagnostics: failed to export global_motion_models.csv");
        ok = false;
    }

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

    std::array<double,5> phases{};
    int lastSlot = 0;
    if (adaptive) {
        for (size_t i=0; i<adaptive->count; ++i)
            if (adaptive->frames[i].generated) phases[lastSlot++] = adaptive->frames[i].t;
    } else {
        lastSlot = includeGeneratedEndpoint ? safeFactor : safeFactor - 1;
        for (int i=0; i<lastSlot; ++i) phases[i] = double(i+1)/double(safeFactor);
    }
    int diagnosticSlot = 0;
    for (int i=0; i<lastSlot; ++i)
        if (phases[i] < 1.0 && (!diagnosticSlot ||
            std::abs(phases[i]-.5) <= std::abs(phases[diagnosticSlot-1]-.5))) diagnosticSlot = i+1;
    if (diagnosticSlot) info << "decision_map_sample_t=" << phases[diagnosticSlot-1] << '\n';
    for (int slot = 1; slot <= lastSlot; ++slot) {
        const double t = phases[slot-1];
        const double diagnosticRenderStart = Timer::Now();
        bool captureDecisionMaps = (slot == diagnosticSlot);
        if (!GenerateInto(t, outUav_.Get(), captureDecisionMaps)) {
            LOGW("Frame diagnostics: GenerateInto failed at slot %d/%d", slot, safeFactor);
            ok = false;
            continue;
        }
#if defined(FS_RIFE_QUALITY)
        if (rifeRendered_) {
            captureDecisionMaps=false; // Never export stale optical-flow decisions for a neural frame.
            info << "native_rife_generated_slot_" << slot << "=yes\n";
        }
#endif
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
        const char* kind = t == 1.0 ? "generated_endpoint" : "generated_intermediate";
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
#if defined(FS_SURFACE_PROBE)
        // The incumbent image and decision maps have already been saved.
        // This is a separate shader dispatch with the same retained A, B,
        // prepared motion and phase. Never used by the Present loop.
        if (fast_ && hasReverseFlow_ && !adaptive && safeFactor == 2 &&
            !includeGeneratedEndpoint && captureDecisionMaps && t == 0.5) {
            bool savedSurface = false;
            uint64_t accepted = 0;
            bool truncated = false;
#if defined(FS_SURFACE_LIVE_AB)
            bool rgbCompared = false, coverageCompared = false;
            uint64_t different = 0, unused = 0;
            SurfaceReuseCoverage coverage{};
#endif
            try {
                CShader probe;
                const auto probePath = FgShaderDir() + L"\\warp_fast.hlsl";
                auto* sharedProbe =
#if defined(FS_SURFACE_LIVE_AB)
                    surfaceLiveBlend_.Get();
#else
                    static_cast<ID3D11ComputeShader*>(nullptr);
#endif
                bool rendered = probe.Compile(dev_->Dev(), probePath,
                    sharedProbe ? "mainLocalSurfaceFast" : "mainLocalSurfaceAB") &&
                    GenerateOptical(t, outUav_.Get(), true, probe.Get());
#if defined(FS_SURFACE_LIVE_AB)
                if (sharedProbe) {
                    CPtr<ID3D11Texture2D> reference, referenceMask, candidate, candidateMask;
                    const bool stagedRgb = rendered &&
                        StageSurfaceBytes(dev_->Dev(), dev_->Ctx(), out_.Get(), reference);
                    const bool stagedMask = rendered &&
                        StageSurfaceBytes(dev_->Dev(), dev_->Ctx(), diagnosticMask_.Get(), referenceMask);
                    rendered = GenerateOptical(t, outUav_.Get(), true, sharedProbe);
                    if (rendered && stagedRgb &&
                        StageSurfaceBytes(dev_->Dev(), dev_->Ctx(), out_.Get(), candidate))
                        rgbCompared = CompareSurfaceBytes(dev_->Ctx(), reference.Get(),
                            candidate.Get(), w_, h_, different);
                    if (rendered && stagedMask &&
                        StageSurfaceBytes(dev_->Dev(), dev_->Ctx(), diagnosticMask_.Get(), candidateMask))
                        coverageCompared = CompareSurfaceBytes(dev_->Ctx(), referenceMask.Get(),
                            candidateMask.Get(), w_, h_, unused, &coverage);
                }
#endif
                savedSurface = rendered &&
                    SaveTextureBmp(dev_->Dev(), dev_->Ctx(), out_.Get(),
                                   outputDirectory / L"surface_probe_t_0.500.bmp") &&
                    SaveSurfaceProbeSpans(dev_->Dev(), dev_->Ctx(), diagnosticMask_.Get(),
                                          w_, h_, outputDirectory / L"surface_probe_spans.csv",
                                          accepted, truncated);
            } catch (...) {
                LOGW("Surface probe export failed on Stop");
            }
#if defined(FS_SURFACE_LIVE_AB)
            info << "surface_probe_shared_rgb_compare=" << (rgbCompared ? "checked" : "unavailable") << '\n';
            if (rgbCompared)
                info << "surface_probe_shared_rgb_changed_pixels=" << different << '\n';
            info << "surface_probe_shared_coverage_compare=" << (coverageCompared ? "checked" : "unavailable") << '\n';
            if (coverageCompared)
                info << "surface_probe_shared_reference_accepted=" << coverage.reference << '\n'
                     << "surface_probe_shared_retained=" << coverage.kept << '\n'
                     << "surface_probe_shared_added=" << coverage.added << '\n';
            info << "surface_probe_method=" << (surfaceLiveBlend_.Get() ?
                "shared_16x16_v1" : "local_surface_v6_stop_only") << '\n';
#else
            info << "surface_probe_method=local_surface_v6_stop_only\n";
#endif
            info << "surface_probe_export=" << (savedSurface ? "exported" : "failed") << '\n';
            if (savedSurface)
                info << "surface_probe_accepted_pixels=" << accepted << '\n'
                     << "surface_probe_spans_truncated=" << (truncated ? "yes" : "no") << '\n';
        }
#endif
    }

    bool flowOk = SaveFlowVisualizations(
        dev_->Dev(), dev_->Ctx(), flowForward_.Get(), flowForwardConfidenceDetails_.Get(),
        flowForwardProvenance_.Get(), w_, h_, gw_, gh_,
        static_cast<uint32_t>(std::max(1, gridStep_)),
        outputDirectory, "");
    if (flowOk && hasReverseFlow_) {
        flowOk = SaveFlowVisualizations(
            dev_->Dev(), dev_->Ctx(), flowPropagated_.Get(), flowConfidencePropagated_.Get(),
            flowProvenancePropagated_.Get(), w_, h_, gw_, gh_,
            static_cast<uint32_t>(std::max(1, gridStep_)),
            outputDirectory, "reverse_") && flowOk;
    }
    if (!flowOk) LOGW("Frame diagnostics: failed to export optical-flow maps");
    if (fast_ && hasReverseFlow_) {
        bool layerOk = false;
        try {
            FgCb probe{};
            probe.srcSize[0] = w_; probe.srcSize[1] = h_;
            probe.dstSize[0] = gw_; probe.dstSize[1] = gh_;
            probe.gridStep = gridStep_; probe.searchR = 1; probe.flowClamp = 160.0f;
            ID3D11ShaderResourceView* inputs[] = {flowForwardSrv_.Get(), flowPropagatedSrv_.Get(),
                a_.quartSrv.Get(), b_.quartSrv.Get(), flowPyramidSrv_[2].Get(), flowASrv_.Get()};
            layerOk = SaveBalancedLayerDiagnostic(dev_->Dev(), dev_->Ctx(), cb_.Get(),
                samLinear_.Get(), flowA_.Get(), inputs, probe, outputDirectory / L"balanced_layers.csv");
        } catch (...) {
            LOGW("Frame diagnostics: balanced layer probe threw on stop");
        }
        info << "balanced_layer_probe=" << (layerOk ? "exported" : "failed") << '\n';
        if (!layerOk) LOGW("Frame diagnostics: optional balanced layer probe unavailable");
    }
    metadata.flush();
    info.flush();
    return ok && flowOk && metadata.good() && info.good();
}

#if defined(FS_RIFE_QUALITY)
void FrameGen::EnableRifePair(bool enable) {
    rifePair_=enable;
    if (enable && dev_ && !rifeInitAttempted_) {
        rifeInitAttempted_=true;
        rife_.Init(*dev_,w_,h_,FgShaderDir());
    }
}
#endif

bool FrameGen::GenerateInto(double t, ID3D11UnorderedAccessView* destinationUav,
                            bool captureDecisionDiagnostics
#if defined(FS_SURFACE_LIVE_AB)
                            , bool liveSurface
#endif
                            , bool allowDeferred) {
    if (!Ready() || !destinationUav) return false;
    if (neuralHlslEnabled_) {
        if (ifrNet_.IsReady()) {
            CPtr<ID3D11Resource> dstRes;
            destinationUav->GetResource(dstRes.GetAddressOf());
            CPtr<ID3D11Texture2D> dstTex;
            if (dstRes && SUCCEEDED(dstRes->QueryInterface(IID_PPV_ARGS(dstTex.GetAddressOf())))) {
                const bool ok = ifrNet_.Generate(t, dstTex.Get(), allowDeferred, guardView_);
                const auto tm = ifrNet_.Timings();
                flowGpuMs_  = tm.encMs + tm.decMs;
                blendGpuMs_ = tm.warpMs;
                return ok;
            }
            return false;
        }
        return neuralHlslReady_ && DispatchNeuralHlsl(t, destinationUav);
    }
#if defined(FS_SURFACE_LIVE_AB)
    if (liveSurface && CanRenderLiveSurface(t))
        return GenerateOptical(t, destinationUav, false, nullptr, true);
#endif
#if defined(FS_RIFE_QUALITY)
    rifeRendered_=false;
    if (rifePair_ && rife_.Ready() && std::abs(t-0.5)<1.e-6) {
        const double start=Timer::Now();
        const auto result=(rife_.Pure() || GenerateOptical(t,rife_.BackupUav(),false))
            ? rife_.Render(a_.rgba.Get(),b_.rgba.Get(),a_.rgbaSrv.Get(),
                          b_.rgbaSrv.Get(),samLinear_.Get(),destinationUav,static_cast<float>(t))
            : RifeQuality::Result::NotAvailable;
        if (result != RifeQuality::Result::NotAvailable) {
            rifeRendered_=true;
            const double wallMs=(Timer::Now()-start)*1000.;
            ++rifeFrames_;
            if (result==RifeQuality::Result::SceneCut) ++rifeCutFrames_;
            rifeTotalMs_+=wallMs;
            rifeMaxMs_=std::max(rifeMaxMs_,wallMs);
            return true;
        }
    }
#endif
    return GenerateOptical(t,destinationUav,captureDecisionDiagnostics);
}

bool FrameGen::GenerateOptical(double t, ID3D11UnorderedAccessView* destinationUav,
                               bool captureDecisionDiagnostics
#if defined(FS_SURFACE_PROBE)
                               , ID3D11ComputeShader* stopOnlyOverride
#endif
#if defined(FS_SURFACE_LIVE_AB)
                               , bool liveSurface
#endif
                               ) {
    if (!Ready() || !destinationUav) return false;
#if defined(FS_SURFACE_PROBE)
    if (stopOnlyOverride && (!captureDecisionDiagnostics || !fast_ || !hasReverseFlow_ || t != 0.5))
        return false;
    const int timingSlot = stopOnlyOverride ? -1 : BeginGpuTimer(blendTimers_, blendGpuMs_);
#else
    const int timingSlot = BeginGpuTimer(blendTimers_, blendGpuMs_);
#endif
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
    p.padding[0] = hasGlobalMotionModels_ ? 1u : 0u;
    p.padding[1] = usePyramidFlow_ && useBidirectionalFlow_ && flowPropagationAvailable_ ? 1u : 0u;
    UploadCb(ctx, cb_.Get(), p);

    ID3D11ShaderResourceView* srvs[8] = {
        a_.rgbaSrv.Get(), b_.rgbaSrv.Get(), fast_ ? flowASrv_.Get() : flowForwardSrv_.Get(),
        fast_ ? hudCurrent_.srv.Get() : (useBidirectionalFlow_ ? flowPropagatedSrv_.Get() : nullptr),
        fast_ ? flowForwardSrv_.Get() : globalMotionForwardSrv_.Get(),
        fast_ ? (hasReverseFlow_ ? flowPropagatedSrv_.Get() : nullptr) : globalMotionReverseSrv_.Get(),
        flowForwardConfidenceDetailsSrv_.Get(), flowForwardProvenanceSrv_.Get()
    };
    ID3D11UnorderedAccessView* uavs[3] = {
        destinationUav,
        captureDecisionDiagnostics ? diagnosticMaskUav_.Get() : nullptr,
        captureDecisionDiagnostics ? diagnosticMetricsUav_.Get() : nullptr
    };
    ID3D11SamplerState* sams[2] = { samPoint_.Get(), samLinear_.Get() };

    ctx->CSSetConstantBuffers(0, 1, cb_.GetAddressOf());
    ctx->CSSetShaderResources(0, 8, srvs);
    ctx->CSSetSamplers(0, 2, sams);
    ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
    auto* warp = fast_ ? fastBlend_.Get() : blend_.Get();
#if defined(FS_CONTOUR_AB)
    if (fast_ && contourAbActive_) warp = contourBlend_.Get();
#endif
#if defined(FS_SURFACE_LIVE_AB)
    if (liveSurface) warp = surfaceLiveBlend_.Get();
#endif
#if defined(FS_SURFACE_PROBE)
    if (stopOnlyOverride) warp = stopOnlyOverride;
#endif
    ctx->CSSetShader(warp, nullptr, 0);
    UINT tileSize=8;
#if defined(FS_SURFACE_LIVE_AB)
    // Applies both to the live shared entry and its Stop-only re-render.
    if (warp && warp==surfaceLiveBlend_.Get()) tileSize=16;
#endif
    ctx->Dispatch((w_ + tileSize - 1) / tileSize, (h_ + tileSize - 1) / tileSize, 1);
    ID3D11UnorderedAccessView* nullUavs[3] = {};
    ctx->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
    ID3D11ShaderResourceView* nullSrv[8] = {};
    ctx->CSSetShaderResources(0, 8, nullSrv);
    ctx->CSSetShader(nullptr, nullptr, 0);
#if defined(FS_SURFACE_PROBE)
    if (!stopOnlyOverride)
#endif
        EndGpuTimer(blendTimers_, timingSlot);
    return true;
}


void FrameGen::SetGuardView(uint32_t view) {
    if (!neuralHlslEnabled_ || !ifrNet_.HasGuardViews() || view > 3)
        view = 0;
    if (guardView_ != view) LOGI("FlowFastNet v10 guard view=%u", view);
    guardView_ = view;
}

void FrameGen::SetNeuralHlsl(bool enable) {
    neuralHlslEnabled_ = enable;
    if (enable && dev_ && !neuralHlslReady_ && !neuralHlslInitAttempted_) {
        neuralHlslInitAttempted_ = true;
        InitNeuralHlsl();
    }
}

void FrameGen::SetNeuralConfig(float flowScale, bool performanceMode) {
    const float clamped = std::clamp(flowScale, 0.25f, 1.0f);
    const bool scaleChanged = std::fabs(clamped - neuralFlowScale_) > 0.01f;
    const bool perfChanged = (performanceMode != neuralPerformance_);
    neuralFlowScale_ = clamped;
    neuralPerformance_ = performanceMode;
    if (scaleChanged && ifrNet_.IsReady() && dev_) {
        if (!ifrNet_.Resize(w_, h_, neuralFlowScale_)) {
            LOGW("FrameGen: IfrNetD3D12::Resize failed for flowScale=%.2f; resetting history", neuralFlowScale_);
            hasPrev_ = false;
            hasCur_ = false;
            ifrNet_.ResetHistory();
        }
    } else if (scaleChanged && neuralHlslReady_ && dev_) {
        RebuildNeuralGridTextures();
        neuralPyramidValid_ = false;
    } else if (perfChanged) {
        neuralPyramidValid_ = false;
    }
}

void FrameGen::RebuildNeuralGridTextures() {
    if (!dev_ || w_ == 0 || h_ == 0) return;
    neuralFeatA_.Reset(); neuralFeatASrv_.Reset(); neuralFeatAUav_.Reset();
    neuralFeatB_.Reset(); neuralFeatBSrv_.Reset(); neuralFeatBUav_.Reset();
    neuralPriorA_.Reset(); neuralPriorASrv_.Reset(); neuralPriorAUav_.Reset();
    neuralPriorB_.Reset(); neuralPriorBSrv_.Reset(); neuralPriorBUav_.Reset();
    for (int i = 0; i < 5; ++i) {
        neuralEncA_[i].Reset(); neuralEncASrv_[i].Reset(); neuralEncAUav_[i].Reset();
        neuralEncB_[i].Reset(); neuralEncBSrv_[i].Reset(); neuralEncBUav_[i].Reset();
        neuralEncAValid_[i] = false;
        neuralEncBValid_[i] = false;
        neuralRgbA_[i].Reset(); neuralRgbASrv_[i].Reset(); neuralRgbAUav_[i].Reset();
        neuralRgbB_[i].Reset(); neuralRgbBSrv_[i].Reset(); neuralRgbBUav_[i].Reset();
        neuralRgbAValid_[i] = false;
        neuralRgbBValid_[i] = false;
    }
    for (int i = 0; i < 2; ++i) {
        neuralReticle_[i].Reset(); neuralReticleSrv_[i].Reset(); neuralReticleUav_[i].Reset();
    }
    neuralReticleIdx_ = 0;
    neuralFlowOut_.Reset(); neuralFlowOutSrv_.Reset(); neuralFlowOutUav_.Reset();
    neuralMaskOut_.Reset(); neuralMaskOutSrv_.Reset(); neuralMaskOutUav_.Reset();

    // Scale neural pyramid relative to screen resolution (half-res at 100% flow scale,
    // matching b2 = 1/2 input resolution: 960x544 @ 1080p, 1280x720 @ 1440p, 1920x1080 @ 4K).
    const float targetW = std::clamp(float((w_ + 1u) / 2u) * neuralFlowScale_, 64.0f, 2048.0f);
    const float targetH = std::clamp(float((h_ + 1u) / 2u) * neuralFlowScale_, 32.0f, 1152.0f);
    neuralArrW_ = std::max(64u, (static_cast<uint32_t>(std::lround(targetW)) + 7u) & ~7u);
    neuralArrH_ = std::max(32u, (static_cast<uint32_t>(std::lround(targetH)) + 7u) & ~7u);

    auto makeArr = [&](uint32_t arrSlices, CPtr<ID3D11Texture2D>& tex,
                       CPtr<ID3D11ShaderResourceView>& srv,
                       CPtr<ID3D11UnorderedAccessView>* uav, const char* tag) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = neuralArrW_;
        td.Height = neuralArrH_;
        td.MipLevels = 1;
        td.ArraySize = arrSlices;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0u);
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, tex.GetAddressOf()), tag);

        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = td.Format;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        sd.Texture2DArray.MostDetailedMip = 0;
        sd.Texture2DArray.MipLevels = 1;
        sd.Texture2DArray.FirstArraySlice = 0;
        sd.Texture2DArray.ArraySize = arrSlices;
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(tex.Get(), &sd, srv.GetAddressOf()), tag);

        if (uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = td.Format;
            ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY;
            ud.Texture2DArray.MipSlice = 0;
            ud.Texture2DArray.FirstArraySlice = 0;
            ud.Texture2DArray.ArraySize = arrSlices;
            ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(tex.Get(), &ud, uav->GetAddressOf()), tag);
        }
    };

    makeArr(12, neuralFeatA_, neuralFeatASrv_, &neuralFeatAUav_, "neural featA");
    makeArr(8, neuralFeatB_, neuralFeatBSrv_, &neuralFeatBUav_, "neural featB");
    makeArr(2, neuralPriorA_, neuralPriorASrv_, &neuralPriorAUav_, "neural priorA");
    makeArr(2, neuralPriorB_, neuralPriorBSrv_, &neuralPriorBUav_, "neural priorB");

    auto makeArrSized = [&](uint32_t aw, uint32_t ah, uint32_t arrSlices, CPtr<ID3D11Texture2D>& tex,
                            CPtr<ID3D11ShaderResourceView>& srv,
                            CPtr<ID3D11UnorderedAccessView>& uav, const char* tag) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = aw;
        td.Height = ah;
        td.MipLevels = 1;
        td.ArraySize = arrSlices;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, tex.GetAddressOf()), tag);
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = td.Format;
        sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        sd.Texture2DArray.MostDetailedMip = 0;
        sd.Texture2DArray.MipLevels = 1;
        sd.Texture2DArray.FirstArraySlice = 0;
        sd.Texture2DArray.ArraySize = arrSlices;
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(tex.Get(), &sd, srv.GetAddressOf()), tag);
        D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
        ud.Format = td.Format;
        ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY;
        ud.Texture2DArray.MipSlice = 0;
        ud.Texture2DArray.FirstArraySlice = 0;
        ud.Texture2DArray.ArraySize = arrSlices;
        ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(tex.Get(), &ud, uav.GetAddressOf()), tag);
    };
    const uint32_t encW[5] = {
        std::max(1u, neuralArrW_ / 16u), std::max(1u, neuralArrW_ / 8u),
        std::max(1u, neuralArrW_ / 4u),  std::max(1u, neuralArrW_ / 2u), neuralArrW_
    };
    const uint32_t encH[5] = {
        std::max(1u, neuralArrH_ / 16u), std::max(1u, neuralArrH_ / 8u),
        std::max(1u, neuralArrH_ / 4u),  std::max(1u, neuralArrH_ / 2u), neuralArrH_
    };
    auto makeTex2DFmt = [&](uint32_t tw, uint32_t th, DXGI_FORMAT fmt, CPtr<ID3D11Texture2D>& tex,
                            CPtr<ID3D11ShaderResourceView>& srv, CPtr<ID3D11UnorderedAccessView>& uav,
                            const char* tag) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = tw; td.Height = th; td.MipLevels = 1; td.ArraySize = 1;
        td.Format = fmt; td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, tex.GetAddressOf()), tag);
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(tex.Get(), nullptr, srv.GetAddressOf()), tag);
        ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(tex.Get(), nullptr, uav.GetAddressOf()), tag);
    };
    for (int i = 0; i < 5; ++i) {
        if (i < 4) makeArrSized(encW[i], encH[i], 2, neuralEncA_[i], neuralEncASrv_[i], neuralEncAUav_[i], "neural encA");
        if (i < 4) makeArrSized(encW[i], encH[i], 2, neuralEncB_[i], neuralEncBSrv_[i], neuralEncBUav_[i], "neural encB");
        makeTex2DFmt(encW[i], encH[i], DXGI_FORMAT_R8G8B8A8_UNORM, neuralRgbA_[i], neuralRgbASrv_[i], neuralRgbAUav_[i], "neural rgbA");
        makeTex2DFmt(encW[i], encH[i], DXGI_FORMAT_R8G8B8A8_UNORM, neuralRgbB_[i], neuralRgbBSrv_[i], neuralRgbBUav_[i], "neural rgbB");
    }
    const uint32_t retW = std::min(256u, w_);
    const uint32_t retH = std::min(256u, h_);
    for (int i = 0; i < 2; ++i) {
        makeTex2DFmt(retW, retH, DXGI_FORMAT_R8_UNORM, neuralReticle_[i], neuralReticleSrv_[i], neuralReticleUav_[i], "neural reticle");
        const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        dev_->Ctx()->ClearUnorderedAccessViewFloat(neuralReticleUav_[i].Get(), zero);
    }

    auto makeTex2D = [&](CPtr<ID3D11Texture2D>& tex, CPtr<ID3D11ShaderResourceView>& srv,
                         CPtr<ID3D11UnorderedAccessView>& uav, const char* tag) {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = neuralArrW_;
        td.Height = neuralArrH_;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        td.SampleDesc.Count = 1;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        ThrowIfFailed(dev_->Dev()->CreateTexture2D(&td, nullptr, tex.GetAddressOf()), tag);
        ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(tex.Get(), nullptr, srv.GetAddressOf()), tag);
        ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(tex.Get(), nullptr, uav.GetAddressOf()), tag);
    };
    for (auto& a : guardTiles_) {
        a={};
        if (guardEnabled_) makeTex2DFmt((w_+15)/16,(h_+15)/16,DXGI_FORMAT_R16_FLOAT,
            a.tex,a.srv,a.uav,"screen HUD evidence");
    }
    align_ = {};
    if (alignmentEnabled_ && encW[0]>=12 && encH[0]>=8) {
        try {
            auto tex = [&](AlignTexture& a, uint32_t w, uint32_t h, DXGI_FORMAT fmt) {
                makeTex2DFmt(w,h,fmt,a.tex,a.srv,a.uav,"alignment texture");
            };
            for (int i=0;i<2;++i) {
                tex(align_.scores[i],33,33,DXGI_FORMAT_R32G32B32A32_FLOAT);
                tex(align_.layers[i],encW[3],encH[3],DXGI_FORMAT_R16G16B16A16_FLOAT);
                for (int k=0;k<5;++k) {
                    tex(align_.rgb[k][i],encW[k],encH[k],DXGI_FORMAT_R8G8B8A8_UNORM);
                    if (k<4) {
                        auto& a=align_.enc[k][i];
                        makeArrSized(encW[k],encH[k],2,a.tex,a.srv,a.uav,"aligned features");
                    }
                }
            }
            tex(align_.decision,1,1,DXGI_FORMAT_R32G32B32A32_FLOAT);
            tex(align_.flow,neuralArrW_,neuralArrH_,DXGI_FORMAT_R16G16B16A16_FLOAT);
            tex(align_.mask,neuralArrW_,neuralArrH_,DXGI_FORMAT_R16_FLOAT);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth=48*3*sizeof(uint32_t);
            bd.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
            bd.MiscFlags=D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS;
            ThrowIfFailed(dev_->Dev()->CreateBuffer(&bd,nullptr,align_.args.GetAddressOf()),"alignment args");
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format=DXGI_FORMAT_R32_UINT;
            ud.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;
            ud.Buffer.NumElements=48*3;
            ThrowIfFailed(dev_->Dev()->CreateUnorderedAccessView(align_.args.Get(),&ud,align_.argsUav.GetAddressOf()),"alignment args view");
        } catch (const std::exception& e) {
            align_={};
            LOGW("Neural alignment unavailable: %s",e.what());
        }
    }
    LOGI("Neural camera alignment %s",align_.args ? "enabled" : "off");
    makeTex2D(neuralFlowOut_, neuralFlowOutSrv_, neuralFlowOutUav_, "neural flowOut");
    makeTex2DFmt(neuralArrW_, neuralArrH_, DXGI_FORMAT_R16_FLOAT, neuralMaskOut_, neuralMaskOutSrv_, neuralMaskOutUav_, "neural maskOut");
    neuralPyramidValid_ = false;
}

bool FrameGen::InitNeuralHlsl() {
    std::vector<std::filesystem::path> candidates;
    wchar_t exePath[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, exePath, MAX_PATH) > 0) {
        auto exeDir = std::filesystem::path(exePath).parent_path();
        candidates.push_back(exeDir / "neural_hlsl_weights.bin");
        candidates.push_back(exeDir / "models" / "neural_hlsl_weights.bin");
    }
    candidates.push_back(std::filesystem::path("neural_hlsl_weights.bin"));
    candidates.push_back(std::filesystem::path("models") / "neural_hlsl_weights.bin");

    std::filesystem::path foundPath;
    for (const auto& p : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(p, ec)) {
            foundPath = p;
            break;
        }
    }
    if (foundPath.empty()) {
        LOGW("Neural HLSL set, but neural_hlsl_weights.bin was not found");
        return false;
    }

    std::ifstream ifs(foundPath, std::ios::binary);
    if (!ifs) {
        LOGW("Neural HLSL: failed to open %s", WideToUtf8(foundPath.wstring()).c_str());
        return false;
    }
    char magic[4]{};
    uint32_t hdr[5]{};
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || std::memcmp(magic, "FSNW", 4) != 0) {
        LOGW("Neural HLSL: invalid weights header in %s", WideToUtf8(foundPath.wstring()).c_str());
        return false;
    }
    const uint32_t version   = hdr[0];
    if (version == 7 || version == 8 || version == 9 || version == 10 || version == 11) {
        ifs.close();
        std::filesystem::path csoDir = std::filesystem::path("shaders") / "d3d12";
        if (exePath[0] != 0) {
            csoDir = std::filesystem::path(exePath).parent_path() / "shaders" / "d3d12";
        }
        const bool ok = ifrNet_.Init(dev_->Dev(), dev_->Ctx(), dev_->Adapter(),
                                     w_, h_, neuralFlowScale_,
                                     foundPath.wstring(), csoDir.wstring());
        const char* archName = (version == 11) ? "FlowFastNet v4.6 Temporal"
                             : (version == 10) ? "FlowFastNet v4.5"
                             : (version == 9)  ? "FlowFastNet"
                             : (version == 8)  ? "FlowIFRNetLite"
                                               : "FlowIFRNet";
        if (ok) {
            neuralHlslReady_ = true;
            neuralHlslVersion_ = version;
            LOGI("Neural D3D12 %s (FSNW v%u) active from %s",
                 archName, version, WideToUtf8(foundPath.wstring()).c_str());
        } else {
            LOGW("Neural D3D12 %s (FSNW v%u) init failed", archName, version);
        }
        return ok;
    }
    const uint32_t scales    = hdr[1];
    const uint32_t baseCh    = hdr[2];
    const uint32_t b2MidCh   = hdr[3];
    const uint32_t vec4Count = hdr[4];
    if ((version != 3 && version != 4 && version != 5 && version != 6) || (scales < 3 || scales > 6) || baseCh == 0 || baseCh > 32 ||
        b2MidCh == 0 || b2MidCh > 32 || vec4Count == 0) {
        LOGW("Neural HLSL: unsupported FSNW header (v=%u scales=%u base=%u b2=%u vec4=%u). Re-export with latest export_hlsl_weights.py",
             version, scales, baseCh, b2MidCh, vec4Count);
        return false;
    }

    const bool isCorr = (version == 4 || version == 5 || version == 6);
    const bool isSynth = (version == 5 || version == 6);
    const bool isWideB32 = (version == 6 && scales == 6);
    auto slices = [](uint32_t ch) -> uint32_t { return (ch + 3u) / 4u; };
    auto conv3x3Vec4s = [&](uint32_t cin, uint32_t cout) -> uint32_t {
        return slices(cout) + cout * slices(cin) * 9u;
    };
    auto blockVec4s = [&](uint32_t cin, uint32_t cmid, uint32_t cout) -> uint32_t {
        const uint32_t inS = slices(cin), midS = slices(cmid), outS = slices(cout);
        return (midS + cmid * inS * 9u) + (midS + midS * 9u) + (midS + cmid * midS) + (outS + cout * midS * 9u);
    };
    const uint32_t encVec4s = isCorr ? (conv3x3Vec4s(3, 8) + conv3x3Vec4s(8, 8)) : 0u;
    const uint32_t c0In = isWideB32 ? 46u : (isCorr ? 28u : 10u);
    const uint32_t cNIn = isCorr ? 27u : 18u;
    const uint32_t synthVec4s = isSynth ? blockVec4s(24, baseCh, 4) : 0u;
    const uint32_t expectedVec4 = encVec4s + synthVec4s + ((scales == 6)
        ? (blockVec4s(c0In, baseCh, 5) + blockVec4s(cNIn, baseCh, 5) + blockVec4s(cNIn, baseCh, 5) + blockVec4s(cNIn, baseCh, 5) + blockVec4s(18, b2MidCh, 5) + blockVec4s(12, baseCh, 4))
        : (scales == 5)
        ? (blockVec4s(c0In, baseCh, 5) + blockVec4s(cNIn, baseCh, 5) + blockVec4s(cNIn, baseCh, 5) + blockVec4s(18, b2MidCh, 5) + blockVec4s(12, baseCh, 4))
        : (scales == 4)
        ? (blockVec4s(c0In, baseCh, 5) + blockVec4s(cNIn, baseCh, 5) + blockVec4s(18, b2MidCh, 5) + blockVec4s(12, baseCh, 4))
        : (blockVec4s(c0In, baseCh, 5) + blockVec4s(18, b2MidCh, 5) + blockVec4s(12, baseCh, 4)));
    if (vec4Count != expectedVec4) {
        LOGW("Neural HLSL: weight vec4 count mismatch (got %u, expected %u)", vec4Count, expectedVec4);
        return false;
    }

    std::vector<float> weights(static_cast<size_t>(vec4Count) * 4u);
    ifs.read(reinterpret_cast<char*>(weights.data()), static_cast<std::streamsize>(weights.size() * sizeof(float)));
    if (!ifs || ifs.peek() != std::char_traits<char>::eof() ||
        !std::all_of(weights.begin(), weights.end(), [](float v) { return std::isfinite(v); })) {
        LOGW("Neural HLSL: truncated, oversized or non-finite weights file %s", WideToUtf8(foundPath.wstring()).c_str());
        return false;
    }

    const std::wstring dir = FgShaderDir();
    const std::wstring nfPath = dir + L"\\neural_flow.hlsl";
    if (!neuralFlow_.Compile(dev_->Dev(), nfPath, "main") ||
        !neuralConv3x3_.Compile(dev_->Dev(), nfPath, "mainConv3x3") ||
        !neuralDwPw_.Compile(dev_->Dev(), nfPath, "mainDwPw") ||
        !neuralEnc0_.Compile(dev_->Dev(), nfPath, "mainEnc0") ||
        !neuralEnc1Norm_.Compile(dev_->Dev(), nfPath, "mainEnc1Norm") ||
        !neuralCorr_.Compile(dev_->Dev(), nfPath, "mainCorr") ||
        !neuralSynth_.Compile(dev_->Dev(), nfPath, "mainSynth") ||
        !neuralWarp_.Compile(dev_->Dev(), dir + L"\\neural_warp.hlsl")) {
        LOGW("Neural HLSL: shader compile failed (%s | %s)",
             neuralFlow_.LastError().c_str(), neuralWarp_.LastError().c_str());
        return false;
    }

    D3D11_BUFFER_DESC bd{};
    bd.ByteWidth = vec4Count * 16u;
    bd.Usage = D3D11_USAGE_IMMUTABLE;
    bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    bd.StructureByteStride = 16u;
    D3D11_SUBRESOURCE_DATA initData{weights.data(), 0, 0};
    ThrowIfFailed(dev_->Dev()->CreateBuffer(&bd, &initData, neuralWeights_.GetAddressOf()), "neural weights buf");

    D3D11_SHADER_RESOURCE_VIEW_DESC wsrv{};
    wsrv.Format = DXGI_FORMAT_UNKNOWN;
    wsrv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    wsrv.Buffer.FirstElement = 0;
    wsrv.Buffer.NumElements = vec4Count;
    ThrowIfFailed(dev_->Dev()->CreateShaderResourceView(neuralWeights_.Get(), &wsrv, neuralWeightsSrv_.GetAddressOf()), "neural weights srv");

    neuralCb_ = dev_->CreateConstantBuffer(sizeof(NeuralFlowCb));
    neuralWarpCb_ = dev_->CreateConstantBuffer(sizeof(NeuralWarpCb));

    std::error_code guardEc;
    const auto exeDirGuard=std::filesystem::path(exePath).parent_path();
    const auto guardPath=dir+L"\\neural_guard.hlsl";
    leanLocal_=!std::filesystem::exists(exeDirGuard/"full_local.txt",guardEc);
    guardEnabled_=!std::filesystem::exists(exeDirGuard/"disable_guard.txt",guardEc) &&
        guardDetect_.Compile(dev_->Dev(),guardPath) &&
        guardClean_.Compile(dev_->Dev(),guardPath,"clean") &&
        guardResolve_.Compile(dev_->Dev(),guardPath,"resolve");
    pairConvEnabled_=!std::filesystem::exists(exeDirGuard/"disable_pair_conv.txt",guardEc) &&
        convPair_.Compile(dev_->Dev(),nfPath,"mainConvPair");
    LOGI("Screen HUD guard=%d paired convolution=%d",int(guardEnabled_),int(pairConvEnabled_));
    std::error_code alignEc;
    const auto disablePath = std::filesystem::path(exePath).parent_path() / "disable_align.txt";
    alignmentEnabled_ = version >= 5 && scales == 6 && !std::filesystem::exists(disablePath, alignEc);
    if (alignmentEnabled_) {
        const auto path = dir + L"\\neural_align.hlsl";
        alignmentEnabled_ = alignScore_.Compile(dev_->Dev(), path) &&
            alignAccept_.Compile(dev_->Dev(), path, "acceptMotion") &&
            alignShift_.Compile(dev_->Dev(), path, "shiftInputs") &&
            alignLayer_.Compile(dev_->Dev(), path, "layerMask");
        if (!alignmentEnabled_) LOGW("Neural alignment shaders failed; keeping native neural path");
    }
    RebuildNeuralGridTextures();

    neuralHlslVersion_ = version;
    neuralScales_ = scales;
    neuralBaseCh_ = baseCh;
    neuralB2MidCh_ = b2MidCh;
    neuralHlslReady_ = true;
    LOGI("Neural HLSL ready: v%u (%u scales, base_ch=%u, b2_mid=%u, %u vec4s, grid=%ux%u) from %s",
         neuralHlslVersion_, neuralScales_, neuralBaseCh_, neuralB2MidCh_, vec4Count,
         neuralArrW_, neuralArrH_, WideToUtf8(foundPath.wstring()).c_str());
    return true;
}

bool FrameGen::DispatchNeuralHlsl(double t, ID3D11UnorderedAccessView* destinationUav, uint32_t debugView) {
    if (!neuralHlslReady_ || !Ready() || !destinationUav) return false;

    ID3D11DeviceContext* ctx = dev_->Ctx();
    const float tParam = static_cast<float>(std::clamp(t, 0.0, 1.0));

    ID3D11SamplerState* sams[2] = {samPoint_.Get(), samLinear_.Get()};
    ctx->CSSetSamplers(0, 2, sams);

    // v26 iGPU Turbo: run pyramid + SynthesisHead/refine ONCE per source frame pair at t=0.5.
    // Every interpolated output frame (including Adaptive 60->165) runs ONLY 1 neural_warp dispatch!
    if (!neuralPyramidValid_) {
        const int pyramidSlot = BeginGpuTimer(flowTimers_, flowGpuMs_);
        const uint32_t w2 = neuralArrW_, h2 = neuralArrH_;
        const uint32_t w4 = std::max(1u, w2 / 2u), h4 = std::max(1u, h2 / 2u);
        const uint32_t w8 = std::max(1u, w2 / 4u), h8 = std::max(1u, h2 / 4u);
        const uint32_t w16 = std::max(1u, w2 / 8u), h16 = std::max(1u, h2 / 8u);
        const uint32_t w32 = std::max(1u, w2 / 16u), h32 = std::max(1u, h2 / 16u);

        ctx->CSSetConstantBuffers(0, 1, neuralCb_.GetAddressOf());
        ID3D11ComputeShader* boundCs = nullptr;

        auto pickShader = [&](uint32_t m) -> ID3D11ComputeShader* {
            switch (m) {
                case 1:  return neuralConv3x3_.Get();
                case 2:  return neuralDwPw_.Get();
                case 8:  return neuralEnc0_.Get();
                case 14: return neuralEnc1Norm_.Get();
                case 9:
                case 10: return neuralCorr_.Get();
                case 12:
                case 13: return neuralSynth_.Get();
                default: return neuralFlow_.Get();
            }
        };

        const uint32_t encW[5] = { w32, w16, w8, w4, w2 };
        const uint32_t encH[5] = { h32, h16, h8, h4, h2 };

        bool uploadFailed = false;
        bool aligned = false;
        auto indirect = [&](int lvl, uint32_t z) {
            ctx->DispatchIndirect(align_.args.Get(),12u*((4u-lvl)*8u+z-1u));
        };
        auto dispatchFlow = [&](const NeuralFlowCb& cb,
                                uint32_t zSlices,
                                ID3D11ShaderResourceView* prevSrv,
                                ID3D11ShaderResourceView* curSrv,
                                ID3D11ShaderResourceView* srcArrSrv,
                                ID3D11ShaderResourceView* auxArrSrv,
                                ID3D11ShaderResourceView* auxArr2Srv,
                                ID3D11ShaderResourceView* retHistSrv,
                                ID3D11UnorderedAccessView* dstArrUav,
                                ID3D11UnorderedAccessView* customUav1,
                                bool bindOutputs) {
            const bool paired=pairConvEnabled_ && cb.mode==1 && zSlices>=2 && (zSlices%2)==0;
            if(paired) zSlices/=2;
            ID3D11ComputeShader* cs = paired ? convPair_.Get() : pickShader(cb.mode);
            if (cs != boundCs) {
                ctx->CSSetShader(cs, nullptr, 0);
                boundCs = cs;
            }
            if (uploadFailed || !UploadNeuralFlowCb(ctx, neuralCb_.Get(), cb)) {
                uploadFailed = true;
                return;
            }
            ID3D11ShaderResourceView* srvs[7] = {
                prevSrv, curSrv, srcArrSrv, auxArrSrv, neuralWeightsSrv_.Get(), auxArr2Srv, retHistSrv
            };
            ID3D11UnorderedAccessView* uavs[3] = {
                dstArrUav,
                cb.mode == 16 ? nullptr : (bindOutputs ? neuralFlowOutUav_.Get() : customUav1),
                cb.mode == 16 ? customUav1 : (bindOutputs ? neuralMaskOutUav_.Get() : nullptr)
            };
            int lvl=0;
            if (aligned) {
                while (lvl<4 && encW[lvl]!=cb.dstSize[0]) ++lvl;
                if (cb.mode==9 || cb.mode==10 || cb.mode==3 || cb.mode==12) {
                    srvs[0]=align_.rgb[lvl][0].srv.Get();
                    srvs[1]=align_.rgb[lvl][1].srv.Get();
                    if (lvl<4) {
                        srvs[3]=align_.enc[lvl][0].srv.Get();
                        srvs[5]=align_.enc[lvl][1].srv.Get();
                    }
                }
                if (bindOutputs) {
                    uavs[1]=align_.flow.uav.Get();
                    uavs[2]=align_.mask.uav.Get();
                }
            }
            // The final add still expands b4 into the b2 prior on a lean pass.
            const bool localFine=!aligned && leanLocal_ && align_.args &&
                cb.dstSize[0]==w2 && cb.dstSize[1]==h2;
            if(localFine && cb.mode==4) srvs[0]=align_.decision.srv.Get();
            ctx->CSSetShaderResources(0, 7, srvs);
            ctx->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            if (aligned) indirect(lvl,zSlices);
            else if(localFine && (cb.mode==3 || cb.mode==1 || cb.mode==2))
                ctx->DispatchIndirect(align_.args.Get(),12u*(40u+zSlices-1u));
            else ctx->Dispatch((cb.dstSize[0] + 7u) / 8u, (cb.dstSize[1] + 7u) / 8u, zSlices);
            ID3D11UnorderedAccessView* nullUavs[3] = {};
            ctx->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
            // Next dispatch replaces all seven SRVs before binding its UAVs.
        };

        // Update 256x256 temporal center reticle mask once per real frame pair
        if (hasPrev_ && hasCur_ && neuralReticleUav_[neuralReticleIdx_]) {
            const uint32_t retW = std::min(256u, w_);
            const uint32_t retH = std::min(256u, h_);
            NeuralFlowCb rcb{};
            rcb.dstSize[0] = retW; rcb.dstSize[1] = retH;
            rcb.fullSize[0] = w_; rcb.fullSize[1] = h_;
            rcb.arrSize[0] = w2; rcb.arrSize[1] = h2;
            rcb.mode = 16;
            dispatchFlow(rcb, 1, a_.rgbaSrv.Get(), b_.rgbaSrv.Get(),
                         nullptr, nullptr, nullptr, neuralReticleSrv_[1 - neuralReticleIdx_].Get(),
                         nullptr, neuralReticleUav_[neuralReticleIdx_].Get(), false);
            neuralReticleIdx_ = 1 - neuralReticleIdx_;
        }

        auto ensureRgbLevel = [&](int lvl) {
            auto buildSide = [&](bool isCur) {
                ID3D11ShaderResourceView** srvs = isCur ? reinterpret_cast<ID3D11ShaderResourceView**>(neuralRgbBSrv_)
                                                        : reinterpret_cast<ID3D11ShaderResourceView**>(neuralRgbASrv_);
                ID3D11UnorderedAccessView** uavs = isCur ? reinterpret_cast<ID3D11UnorderedAccessView**>(neuralRgbBUav_)
                                                         : reinterpret_cast<ID3D11UnorderedAccessView**>(neuralRgbAUav_);
                bool* valid = isCur ? neuralRgbBValid_ : neuralRgbAValid_;
                if (valid[lvl]) return;
                for (int i = 4; i >= lvl; --i) {
                    if (valid[i]) continue;
                    NeuralFlowCb rcb{};
                    rcb.dstSize[0] = encW[i]; rcb.dstSize[1] = encH[i];
                    rcb.srcSize[0] = (i == 4) ? w_ : encW[i + 1];
                    rcb.srcSize[1] = (i == 4) ? h_ : encH[i + 1];
                    rcb.fullSize[0] = w_; rcb.fullSize[1] = h_;
                    rcb.arrSize[0] = w2; rcb.arrSize[1] = h2;
                    rcb.mode = 15;
                    rcb.tParam = (i == 4) ? 0.0f : 1.0f;
                    ID3D11ShaderResourceView* srcTex = (i == 4) ? (isCur ? b_.rgbaSrv.Get() : a_.rgbaSrv.Get()) : srvs[i + 1];
                    dispatchFlow(rcb, 1, srcTex, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, uavs[i], false);
                    valid[i] = true;
                }
            };
            buildSide(false);
            buildSide(true);
        };

        auto runBlock = [&](uint32_t dw, uint32_t dh, uint32_t cin, uint32_t cmid, uint32_t cout,
                            uint32_t& off, uint32_t dwDil, bool& aIsSrc, bool visibilityOnly = false) {
            auto srv = [&](bool isA) { return isA ? neuralFeatASrv_.Get() : neuralFeatBSrv_.Get(); };
            auto uav = [&](bool isA) { return isA ? neuralFeatAUav_.Get() : neuralFeatBUav_.Get(); };
            const uint32_t inSlices  = (cin + 3u) / 4u;
            const uint32_t midSlices = (cmid + 3u) / 4u;
            const uint32_t outSlices = (cout + 3u) / 4u;

            NeuralFlowCb c0{};
            c0.dstSize[0] = dw; c0.dstSize[1] = dh;
            c0.srcSize[0] = dw; c0.srcSize[1] = dh;
            c0.fullSize[0] = w_; c0.fullSize[1] = h_;
            c0.arrSize[0] = w2; c0.arrSize[1] = h2;
            c0.mode = 1; c0.inCh = cin; c0.outCh = cmid; c0.act = 1u;
            c0.bOff = off; off += midSlices;
            c0.wOff = off; off += cmid * inSlices * 9u;
            dispatchFlow(c0, midSlices, nullptr, nullptr, srv(aIsSrc), nullptr, nullptr, nullptr, uav(!aIsSrc), nullptr, false);
            aIsSrc = !aIsSrc;

            NeuralFlowCb c1{};
            c1.dstSize[0] = dw; c1.dstSize[1] = dh;
            c1.srcSize[0] = dw; c1.srcSize[1] = dh;
            c1.fullSize[0] = w_; c1.fullSize[1] = h_;
            c1.arrSize[0] = w2; c1.arrSize[1] = h2;
            c1.mode = 2; c1.inCh = cmid; c1.outCh = cmid; c1.act = 1u; c1.dilation = dwDil;
            c1.bOff = off; off += midSlices;
            c1.wOff = off; off += midSlices * 9u;
            c1.bOff2 = off; off += midSlices;
            c1.wOff2 = off; off += cmid * midSlices;
            const uint32_t dwZ = (cmid <= 16u) ? 1u : midSlices;
            dispatchFlow(c1, dwZ, nullptr, nullptr, srv(aIsSrc), nullptr, nullptr, nullptr, uav(!aIsSrc), nullptr, false);
            aIsSrc = !aIsSrc;

            NeuralFlowCb c3{};
            c3.dstSize[0] = dw; c3.dstSize[1] = dh;
            c3.srcSize[0] = dw; c3.srcSize[1] = dh;
            c3.fullSize[0] = w_; c3.fullSize[1] = h_;
            c3.arrSize[0] = w2; c3.arrSize[1] = h2;
            c3.mode = 1; c3.inCh = cmid; c3.outCh = visibilityOnly ? 1u : cout; c3.act = 0u;
            c3.bOff = off; off += outSlices;
            c3.wOff = off; off += cout * midSlices * 9u;
            dispatchFlow(c3, outSlices, nullptr, nullptr, srv(aIsSrc), nullptr, nullptr, nullptr, uav(!aIsSrc), nullptr, false);
            aIsSrc = !aIsSrc;
        };

        int priorIdx = 0;
        auto priorSrv = [&]() { return (priorIdx == 0) ? neuralPriorASrv_.Get() : neuralPriorBSrv_.Get(); };
        auto nextPriorUav = [&]() { return (priorIdx == 0) ? neuralPriorBUav_.Get() : neuralPriorAUav_.Get(); };
        auto saveInitPrior = [&](bool fromA, uint32_t pw, uint32_t ph) {
            ID3D11Texture2D* srcTex = fromA ? neuralFeatA_.Get() : neuralFeatB_.Get();
            ID3D11Texture2D* dstTex = (priorIdx == 0) ? neuralPriorA_.Get() : neuralPriorB_.Get();
            D3D11_BOX box{0, 0, 0, pw, ph, 1};
            ctx->CopySubresourceRegion(dstTex, 0, 0, 0, 0, srcTex, 0, &box);
            ctx->CopySubresourceRegion(dstTex, 1, 0, 0, 0, srcTex, 1, &box);
        };

        auto skipBlock = [&](uint32_t cin, uint32_t cmid, uint32_t cout, uint32_t& off) {
            const uint32_t inSlices  = (cin + 3u) / 4u;
            const uint32_t midSlices = (cmid + 3u) / 4u;
            const uint32_t outSlices = (cout + 3u) / 4u;
            off += midSlices + cmid * inSlices * 9u;
            off += midSlices + midSlices * 9u;
            off += midSlices + cmid * midSlices;
            off += outSlices + cout * midSlices * 9u;
        };

        uint32_t off = 0;
        bool aIsSrc = true;
        const float pyrT = 0.5f;
        const bool isCorr = (neuralHlslVersion_ == 4 || neuralHlslVersion_ == 5 || neuralHlslVersion_ == 6);
        const bool isSynth = (neuralHlslVersion_ == 5 || neuralHlslVersion_ == 6);
        const bool isWideB32 = (neuralHlslVersion_ == 6 && neuralScales_ == 6);
        uint32_t enc0BOff = 0, enc0WOff = 0, enc1BOff = 0, enc1WOff = 0;
        if (isCorr) {
            enc0BOff = off; off += 2u;
            enc0WOff = off; off += 8u * 1u * 9u;
            enc1BOff = off; off += 2u;
            enc1WOff = off; off += 8u * 2u * 9u;
        }

        auto runEncLevel = [&](int lvl, uint32_t dw, uint32_t dh) {
            ensureRgbLevel(lvl);
            auto encodeOne = [&](bool isCur, ID3D11UnorderedAccessView* dstEncUav) {
                ID3D11ShaderResourceView* rgbSrv = isCur ? neuralRgbBSrv_[lvl].Get() : neuralRgbASrv_[lvl].Get();
                NeuralFlowCb e0{};
                e0.dstSize[0] = dw; e0.dstSize[1] = dh;
                e0.srcSize[0] = dw; e0.srcSize[1] = dh;
                e0.fullSize[0] = w_; e0.fullSize[1] = h_;
                e0.arrSize[0] = w2; e0.arrSize[1] = h2;
                e0.mode = 8; e0.inCh = 3; e0.outCh = 8; e0.act = 1; e0.tParam = isCur ? 1.0f : 0.0f;
                e0.bOff = enc0BOff; e0.wOff = enc0WOff;
                dispatchFlow(e0, 1, rgbSrv, nullptr, nullptr, nullptr, nullptr, nullptr, neuralFeatAUav_.Get(), nullptr, false);

                NeuralFlowCb e1{};
                e1.dstSize[0] = dw; e1.dstSize[1] = dh;
                e1.srcSize[0] = dw; e1.srcSize[1] = dh;
                e1.fullSize[0] = w_; e1.fullSize[1] = h_;
                e1.arrSize[0] = w2; e1.arrSize[1] = h2;
                e1.mode = 14; e1.inCh = 8; e1.outCh = 8; e1.act = 1;
                e1.bOff = enc1BOff; e1.wOff = enc1WOff;
                dispatchFlow(e1, 1, nullptr, nullptr, neuralFeatASrv_.Get(), nullptr, nullptr, nullptr, dstEncUav, nullptr, false);
            };
            if (!neuralEncAValid_[lvl]) {
                encodeOne(false, neuralEncAUav_[lvl].Get());
                neuralEncAValid_[lvl] = true;
            }
            if (!neuralEncBValid_[lvl]) {
                encodeOne(true, neuralEncBUav_[lvl].Get());
                neuralEncBValid_[lvl] = true;
            }
        };

        auto runAddToPrior = [&](uint32_t dw, uint32_t dh, uint32_t sw, uint32_t sh) {
            NeuralFlowCb add{};
            add.dstSize[0] = dw; add.dstSize[1] = dh;
            add.srcSize[0] = sw; add.srcSize[1] = sh;
            add.fullSize[0] = w_; add.fullSize[1] = h_;
            add.arrSize[0] = w2; add.arrSize[1] = h2;
            add.mode = 4;
            dispatchFlow(add, 1, nullptr, nullptr,
                         aIsSrc ? neuralFeatASrv_.Get() : neuralFeatBSrv_.Get(),
                         priorSrv(), nullptr, nullptr, nextPriorUav(), nullptr, false);
            priorIdx = 1 - priorIdx;
        };

        const uint32_t c0In = isWideB32 ? 46u : (isCorr ? 28u : 10u);
        const uint32_t cNIn = isCorr ? 27u : 18u;

        const uint32_t blockStart=off;
        auto runPyramid = [&]() {
            off=blockStart;
            priorIdx=0;
            aIsSrc=true;
            if (neuralScales_ >= 5) {
                if (neuralScales_ == 6) {
                    ensureRgbLevel(0);
                    if (isCorr) runEncLevel(0, w32, h32);
                    NeuralFlowCb prep32{};
                    prep32.dstSize[0] = w32; prep32.dstSize[1] = h32;
                    prep32.fullSize[0] = w_; prep32.fullSize[1] = h_;
                    prep32.arrSize[0] = w2; prep32.arrSize[1] = h2;
                    prep32.mode = isCorr ? 9 : 0; prep32.tParam = pyrT; prep32.dilation = isWideB32 ? 8u : 2u;
                    dispatchFlow(prep32, 1, neuralRgbASrv_[0].Get(), neuralRgbBSrv_[0].Get(), nullptr,
                                 isCorr ? neuralEncASrv_[0].Get() : nullptr,
                                 isCorr ? neuralEncBSrv_[0].Get() : nullptr,
                                 nullptr, neuralFeatAUav_.Get(), nullptr, false);
                    aIsSrc = true;
                    runBlock(w32, h32, c0In, neuralBaseCh_, 5, off, 2, aIsSrc);
                    saveInitPrior(aIsSrc, w32, h32);

                    ensureRgbLevel(1);
                    if (isCorr) runEncLevel(1, w16, h16);
                    NeuralFlowCb prep16{};
                    prep16.dstSize[0] = w16; prep16.dstSize[1] = h16;
                    prep16.srcSize[0] = w32; prep16.srcSize[1] = h32;
                    prep16.fullSize[0] = w_; prep16.fullSize[1] = h_;
                    prep16.arrSize[0] = w2; prep16.arrSize[1] = h2;
                    prep16.mode = isCorr ? 10 : 3; prep16.tParam = pyrT;
                    dispatchFlow(prep16, 1, neuralRgbASrv_[1].Get(), neuralRgbBSrv_[1].Get(), priorSrv(),
                                 isCorr ? neuralEncASrv_[1].Get() : nullptr,
                                 isCorr ? neuralEncBSrv_[1].Get() : nullptr,
                                 nullptr, neuralFeatAUav_.Get(), nullptr, false);
                    aIsSrc = true;
                    runBlock(w16, h16, cNIn, neuralBaseCh_, 5, off, 2, aIsSrc);
                    runAddToPrior(w16, h16, w32, h32);
                } else {
                    ensureRgbLevel(1);
                    if (isCorr) runEncLevel(1, w16, h16);
                    NeuralFlowCb prep16{};
                    prep16.dstSize[0] = w16; prep16.dstSize[1] = h16;
                    prep16.fullSize[0] = w_; prep16.fullSize[1] = h_;
                    prep16.arrSize[0] = w2; prep16.arrSize[1] = h2;
                    prep16.mode = isCorr ? 9 : 0; prep16.tParam = pyrT;
                    dispatchFlow(prep16, 1, neuralRgbASrv_[1].Get(), neuralRgbBSrv_[1].Get(), nullptr,
                                 isCorr ? neuralEncASrv_[1].Get() : nullptr,
                                 isCorr ? neuralEncBSrv_[1].Get() : nullptr,
                                 nullptr, neuralFeatAUav_.Get(), nullptr, false);
                    aIsSrc = true;
                    runBlock(w16, h16, c0In, neuralBaseCh_, 5, off, 2, aIsSrc);
                    saveInitPrior(aIsSrc, w16, h16);
                }

                ensureRgbLevel(2);
                if (isCorr) runEncLevel(2, w8, h8);
                NeuralFlowCb prep8{};
                prep8.dstSize[0] = w8; prep8.dstSize[1] = h8;
                prep8.srcSize[0] = w16; prep8.srcSize[1] = h16;
                prep8.fullSize[0] = w_; prep8.fullSize[1] = h_;
                prep8.arrSize[0] = w2; prep8.arrSize[1] = h2;
                prep8.mode = isCorr ? 10 : 3; prep8.tParam = pyrT;
                dispatchFlow(prep8, 1, neuralRgbASrv_[2].Get(), neuralRgbBSrv_[2].Get(), priorSrv(),
                             isCorr ? neuralEncASrv_[2].Get() : nullptr,
                             isCorr ? neuralEncBSrv_[2].Get() : nullptr,
                             nullptr, neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w8, h8, cNIn, neuralBaseCh_, 5, off, 2, aIsSrc);
                runAddToPrior(w8, h8, w16, h16);
            }

            if (neuralScales_ == 4) {
                ensureRgbLevel(2);
                if (isCorr) runEncLevel(2, w8, h8);
                NeuralFlowCb prep8{};
                prep8.dstSize[0] = w8; prep8.dstSize[1] = h8;
                prep8.fullSize[0] = w_; prep8.fullSize[1] = h_;
                prep8.arrSize[0] = w2; prep8.arrSize[1] = h2;
                prep8.mode = isCorr ? 9 : 0; prep8.tParam = pyrT;
                dispatchFlow(prep8, 1, neuralRgbASrv_[2].Get(), neuralRgbBSrv_[2].Get(), nullptr,
                             isCorr ? neuralEncASrv_[2].Get() : nullptr,
                             isCorr ? neuralEncBSrv_[2].Get() : nullptr,
                             nullptr, neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w8, h8, c0In, neuralBaseCh_, 5, off, 2, aIsSrc);
                saveInitPrior(aIsSrc, w8, h8);
            }

            if (neuralScales_ >= 4) {
                ensureRgbLevel(3);
                if (isCorr) runEncLevel(3, w4, h4);
                NeuralFlowCb prep4{};
                prep4.dstSize[0] = w4; prep4.dstSize[1] = h4;
                prep4.srcSize[0] = w8; prep4.srcSize[1] = h8;
                prep4.fullSize[0] = w_; prep4.fullSize[1] = h_;
                prep4.arrSize[0] = w2; prep4.arrSize[1] = h2;
                prep4.mode = isCorr ? 10 : 3; prep4.tParam = pyrT;
                dispatchFlow(prep4, 1, neuralRgbASrv_[3].Get(), neuralRgbBSrv_[3].Get(), priorSrv(),
                             isCorr ? neuralEncASrv_[3].Get() : nullptr,
                             isCorr ? neuralEncBSrv_[3].Get() : nullptr,
                             nullptr, neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w4, h4, cNIn, neuralBaseCh_, 5, off, 1, aIsSrc);
                runAddToPrior(w4, h4, w8, h8);
            } else {
                ensureRgbLevel(3);
                if (isCorr) runEncLevel(3, w4, h4);
                NeuralFlowCb prep4{};
                prep4.dstSize[0] = w4; prep4.dstSize[1] = h4;
                prep4.fullSize[0] = w_; prep4.fullSize[1] = h_;
                prep4.arrSize[0] = w2; prep4.arrSize[1] = h2;
                prep4.mode = isCorr ? 9 : 0; prep4.tParam = pyrT;
                dispatchFlow(prep4, 1, neuralRgbASrv_[3].Get(), neuralRgbBSrv_[3].Get(), nullptr,
                             isCorr ? neuralEncASrv_[3].Get() : nullptr,
                             isCorr ? neuralEncBSrv_[3].Get() : nullptr,
                             nullptr, neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w4, h4, c0In, neuralBaseCh_, 5, off, 1, aIsSrc);
                saveInitPrior(aIsSrc, w4, h4);
            }

            if (!neuralPerformance_) {
                ensureRgbLevel(4);
                NeuralFlowCb prep2{};
                prep2.dstSize[0] = w2; prep2.dstSize[1] = h2;
                prep2.srcSize[0] = w4; prep2.srcSize[1] = h4;
                prep2.fullSize[0] = w_; prep2.fullSize[1] = h_;
                prep2.arrSize[0] = w2; prep2.arrSize[1] = h2;
                prep2.mode = 3; prep2.tParam = pyrT;
                dispatchFlow(prep2, 1, neuralRgbASrv_[4].Get(), neuralRgbBSrv_[4].Get(), priorSrv(),
                             nullptr, nullptr, nullptr, neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w2, h2, 18, neuralB2MidCh_, 5, off, 1, aIsSrc);
                runAddToPrior(w2, h2, w4, h4);
                neuralPriorW_ = w2; neuralPriorH_ = h2;
            } else {
                skipBlock(18, neuralB2MidCh_, 5, off);
                neuralPriorW_ = w4; neuralPriorH_ = h4;
            }

            if (isSynth) {
                skipBlock(12, neuralBaseCh_, 4, off);
                ensureRgbLevel(3);
                ensureRgbLevel(4);

                NeuralFlowCb prepSyn{};
                prepSyn.dstSize[0] = w4; prepSyn.dstSize[1] = h4;
                prepSyn.srcSize[0] = neuralPriorW_; prepSyn.srcSize[1] = neuralPriorH_;
                prepSyn.priorSize[0] = neuralPriorW_; prepSyn.priorSize[1] = neuralPriorH_;
                prepSyn.fullSize[0] = w_; prepSyn.fullSize[1] = h_;
                prepSyn.arrSize[0] = w2; prepSyn.arrSize[1] = h2;
                prepSyn.mode = 12; prepSyn.tParam = pyrT;
                dispatchFlow(prepSyn, 1, neuralRgbASrv_[3].Get(), neuralRgbBSrv_[3].Get(), priorSrv(),
                             neuralEncASrv_[3].Get(), neuralEncBSrv_[3].Get(), nullptr,
                             neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w4, h4, 24, neuralBaseCh_, 4, off, 1, aIsSrc, true);

                NeuralFlowCb packSyn{};
                packSyn.dstSize[0] = w2; packSyn.dstSize[1] = h2;
                packSyn.srcSize[0] = w4; packSyn.srcSize[1] = h4;
                packSyn.priorSize[0] = neuralPriorW_; packSyn.priorSize[1] = neuralPriorH_;
                packSyn.fullSize[0] = w_; packSyn.fullSize[1] = h_;
                packSyn.arrSize[0] = w2; packSyn.arrSize[1] = h2;
                packSyn.mode = 13; packSyn.tParam = pyrT;
                dispatchFlow(packSyn, 1, nullptr, nullptr,
                             aIsSrc ? neuralFeatASrv_.Get() : neuralFeatBSrv_.Get(),
                             priorSrv(), nullptr, nullptr, nullptr, nullptr, true);
            } else {
                ensureRgbLevel(3);
                NeuralFlowCb prepRef{};
                prepRef.dstSize[0] = w4; prepRef.dstSize[1] = h4;
                prepRef.srcSize[0] = neuralPriorW_; prepRef.srcSize[1] = neuralPriorH_;
                prepRef.priorSize[0] = neuralPriorW_; prepRef.priorSize[1] = neuralPriorH_;
                prepRef.fullSize[0] = w_; prepRef.fullSize[1] = h_;
                prepRef.arrSize[0] = w2; prepRef.arrSize[1] = h2;
                prepRef.mode = 5; prepRef.tParam = pyrT;
                dispatchFlow(prepRef, 1, neuralRgbASrv_[3].Get(), neuralRgbBSrv_[3].Get(), priorSrv(),
                             nullptr, nullptr, nullptr, neuralFeatAUav_.Get(), nullptr, false);
                aIsSrc = true;
                runBlock(w4, h4, 12, neuralBaseCh_, 4, off, 1, aIsSrc);

                NeuralFlowCb pack{};
                pack.dstSize[0] = w2; pack.dstSize[1] = h2;
                pack.srcSize[0] = w4; pack.srcSize[1] = h4;
                pack.priorSize[0] = neuralPriorW_; pack.priorSize[1] = neuralPriorH_;
                pack.fullSize[0] = w_; pack.fullSize[1] = h_;
                pack.arrSize[0] = w2; pack.arrSize[1] = h2;
                pack.mode = 6; pack.tParam = pyrT;
                dispatchFlow(pack, 1, nullptr, nullptr,
                             aIsSrc ? neuralFeatASrv_.Get() : neuralFeatBSrv_.Get(),
                             priorSrv(), nullptr, nullptr, nullptr, nullptr, true);
            }
        };
        if (align_.args && !uploadFailed) {
            // Decide before either decoder. Encode once, never overwrite the pair cache.
            for(int k=0;k<4;++k) runEncLevel(k,encW[k],encH[k]);
            const uint32_t searchSide=2u*std::clamp((w32+4u)/5u,10u,16u)+1u;
            auto stage = [&](CShader& shader,int k,uint32_t mode,ID3D11ShaderResourceView* state,
                             ID3D11UnorderedAccessView* output) {
                NeuralFlowCb cb{};
                cb.dstSize[0]=encW[k]; cb.dstSize[1]=encH[k];
                cb.arrSize[0]=w2; cb.arrSize[1]=h2;
                cb.fullSize[0]=w_; cb.fullSize[1]=h_;
                cb.mode=mode; cb.inCh=32u>>k; cb.outCh=searchSide;
                if (uploadFailed || !UploadNeuralFlowCb(ctx,neuralCb_.Get(),cb)) {
                    uploadFailed=true;
                    return;
                }
                ID3D11ShaderResourceView* inputs[10]={
                    neuralEncASrv_[k].Get(),neuralEncBSrv_[k].Get(),state,
                    neuralRgbASrv_[k].Get(),neuralRgbBSrv_[k].Get(),
                    neuralEncASrv_[2].Get(),neuralEncBSrv_[2].Get()};
                if (&shader==&alignLayer_ && mode==0) {
                    inputs[7]=neuralFlowOutSrv_.Get();
                    inputs[8]=align_.flow.srv.Get();
                    inputs[9]=align_.decision.srv.Get();
                }
                ID3D11UnorderedAccessView* outputs[5]={output};
                if (&shader==&alignAccept_) outputs[4]=align_.argsUav.Get();
                if (&shader==&alignShift_) {
                    outputs[1]=align_.rgb[k][1].uav.Get();
                    if (k<4) {
                        outputs[2]=align_.enc[k][0].uav.Get();
                        outputs[3]=align_.enc[k][1].uav.Get();
                    }
                }
                boundCs=shader.Get();
                ctx->CSSetShader(boundCs,nullptr,0);
                ctx->CSSetShaderResources(0,10,inputs);
                ctx->CSSetUnorderedAccessViews(0,5,outputs,nullptr);
                if (&shader==&alignScore_) ctx->Dispatch(k?3:searchSide,k?3:searchSide,1);
                else if (&shader==&alignAccept_) ctx->Dispatch(1,1,1);
                else indirect(k,1);
                ID3D11UnorderedAccessView* empty[5]={};
                ctx->CSSetUnorderedAccessViews(0,5,empty,nullptr);
            };
            for(int k=0;k<4;++k) stage(alignScore_,k,0,k?align_.scores[1-k%2].srv.Get():nullptr,align_.scores[k%2].uav.Get());
            stage(alignAccept_,3,0,align_.scores[1].srv.Get(),align_.decision.uav.Get());
            if (!uploadFailed) runPyramid();
            for(int k=0;k<5;++k) stage(alignShift_,k,0,align_.decision.srv.Get(),align_.rgb[k][0].uav.Get());
            aligned=true;
            if (!uploadFailed) runPyramid();
            for(int m=0;m<5;++m) stage(alignLayer_,3,m,m?align_.layers[1-m%2].srv.Get():align_.decision.srv.Get(),align_.layers[m%2].uav.Get());
        } else if (!uploadFailed) {
            runPyramid();
        }
        if (guardEnabled_ && !uploadFailed) {
            NeuralFlowCb g{};
            g.dstSize[0]=w_; g.dstSize[1]=h_;
            const uint32_t tw=(w_+15)/16, th=(h_+15)/16;
            g.srcSize[0]=tw; g.srcSize[1]=th;
            uploadFailed=!UploadNeuralFlowCb(ctx,neuralCb_.Get(),g);
            for (int i=0;i<3 && !uploadFailed;++i) {
                ID3D11ShaderResourceView* in[3]={a_.rgbaSrv.Get(),b_.rgbaSrv.Get(),
                    i?guardTiles_[1-i%2].srv.Get():nullptr};
                auto* out=guardTiles_[i%2].uav.Get();
                ctx->CSSetShader(i==0?guardDetect_.Get():(i==1?guardClean_.Get():guardResolve_.Get()),nullptr,0);
                ctx->CSSetShaderResources(0,3,in);
                ctx->CSSetUnorderedAccessViews(0,1,&out,nullptr);
                ctx->Dispatch(i?(tw+7)/8:tw,i?(th+7)/8:th,1);
                out=nullptr;
                ctx->CSSetUnorderedAccessViews(0,1,&out,nullptr);
            }
        }
        ID3D11ShaderResourceView* clearInputs[10] = {};
        ctx->CSSetShaderResources(0, 10, clearInputs);
        EndGpuTimer(flowTimers_, pyramidSlot);
        if (uploadFailed) {
            ResetHistory();
            return false;
        }
        neuralPyramidValid_ = true;
    }

    const int timingSlot = BeginGpuTimer(blendTimers_, blendGpuMs_);
    // Full-res hardware SampleLevel warp + temporal advection (1 single dispatch per output frame!)
    NeuralWarpCb wcb{};
    wcb.dstSize[0] = w_;
    wcb.dstSize[1] = h_;
    wcb.tParam = tParam;
    wcb.pad = debugView;
    if (!UploadNeuralWarpCb(ctx, neuralWarpCb_.Get(), wcb)) {
        EndGpuTimer(blendTimers_, timingSlot);
        return false;
    }
    ctx->CSSetShader(neuralWarp_.Get(), nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, neuralWarpCb_.GetAddressOf());
    ID3D11ShaderResourceView* wsrvs[10] = {
        a_.rgbaSrv.Get(), b_.rgbaSrv.Get(), neuralFlowOutSrv_.Get(), neuralMaskOutSrv_.Get(),
        neuralReticleSrv_[1 - neuralReticleIdx_].Get(),
        align_.decision.srv.Get(),align_.layers[0].srv.Get(),align_.flow.srv.Get(),align_.mask.srv.Get(), guardTiles_[0].srv.Get()
    };
    ctx->CSSetShaderResources(0, 10, wsrvs);
    ctx->CSSetUnorderedAccessViews(0, 1, &destinationUav, nullptr);
    ctx->Dispatch((w_ + 7u) / 8u, (h_ + 7u) / 8u, 1u);

    ID3D11UnorderedAccessView* nullUav = nullptr;
    ctx->CSSetUnorderedAccessViews(0, 1, &nullUav, nullptr);
    ID3D11ShaderResourceView* nullSrvs[10] = {};
    ctx->CSSetShaderResources(0, 10, nullSrvs);
    ctx->CSSetShader(nullptr, nullptr, 0);
    EndGpuTimer(blendTimers_, timingSlot);
    return true;
}

void FrameGen::Shutdown() {
    ifrNet_.Shutdown();
    neural_.Shutdown();
#if defined(FS_SURFACE_LIVE_AB)
    surfaceLiveBlend_ = {};
#endif
#if defined(FS_RIFE_QUALITY)
    rife_.Shutdown();
    rifePair_=rifeRendered_=rifeInitAttempted_=false;
    rifeFrames_=rifeCutFrames_=0;
    rifeTotalMs_=rifeMaxMs_=0.;
#endif
#if defined(FS_CONTOUR_AB)
    contourBlend_ = {};
    contourAbAvailable_ = contourAbActive_ = false;
#endif
    a_ = {}; b_ = {};
    hudCurrent_ = {};
    hudPrevious_ = {};
    historyGridUav_.Reset();
    historyGridSrv_.Reset();
    historyGrid_.Reset();
    lastGridInterval_ = 0.0;
    flowA_.Reset(); flowB_.Reset(); flowForward_.Reset();
    flowASrv_.Reset(); flowBSrv_.Reset(); flowForwardSrv_.Reset();
    flowAUav_.Reset(); flowBUav_.Reset(); flowForwardUav_.Reset();
    for (auto& tex : flowPyramid_) tex.Reset();
    for (auto& srv : flowPyramidSrv_) srv.Reset();
    for (auto& uav : flowPyramidUav_) uav.Reset();
    flowConfidenceDetails_.Reset();
    flowConfidenceDetailsSrv_.Reset();
    flowForwardConfidenceDetails_.Reset();
    flowForwardConfidenceDetailsSrv_.Reset();
    flowConfidencePropagated_.Reset();
    flowConfidencePropagatedSrv_.Reset();
    flowConfidencePropagatedUav_.Reset();
    flowConfidenceDetailsUav_.Reset();
    flowPropagated_.Reset();
    flowPropagatedSrv_.Reset();
    flowPropagatedUav_.Reset();
    flowForwardProvenance_.Reset();
    flowForwardProvenanceSrv_.Reset();
    flowForwardProvenanceUav_.Reset();
    flowProvenancePropagated_.Reset();
    flowProvenancePropagatedSrv_.Reset();
    flowProvenancePropagatedUav_.Reset();
    globalMotionForward_.Reset(); globalMotionReverse_.Reset();
    globalMotionForwardSrv_.Reset(); globalMotionReverseSrv_.Reset();
    globalMotionForwardUav_.Reset(); globalMotionReverseUav_.Reset();
    out_.Reset(); outUav_.Reset();
    diagnosticMask_.Reset(); diagnosticMetrics_.Reset();
    diagnosticMaskUav_.Reset(); diagnosticMetricsUav_.Reset();
    cb_.Reset(); globalMotionCb_.Reset(); flowPropagateCb_.Reset();
    guardView_ = 0;
    neuralHlslEnabled_ = false;
    neuralHlslReady_ = false;
    neuralHlslInitAttempted_ = false;
    neuralHlslVersion_ = 0;
    guardDetect_={}; guardClean_={}; guardResolve_={}; convPair_={};
    guardEnabled_=pairConvEnabled_=false;
    for(auto& a:guardTiles_) a={};
    align_={}; alignmentEnabled_=false;
    alignScore_={}; alignAccept_={}; alignShift_={}; alignLayer_={};
    neuralFlow_ = {}; neuralWarp_ = {};
    neuralConv3x3_ = {}; neuralDwPw_ = {}; neuralEnc0_ = {};
    neuralEnc1Norm_ = {}; neuralCorr_ = {}; neuralSynth_ = {};
    neuralCb_.Reset(); neuralWarpCb_.Reset(); neuralWeights_.Reset(); neuralWeightsSrv_.Reset();
    neuralFeatAUav_.Reset(); neuralFeatASrv_.Reset(); neuralFeatA_.Reset();
    neuralFeatBUav_.Reset(); neuralFeatBSrv_.Reset(); neuralFeatB_.Reset();
    neuralPriorAUav_.Reset(); neuralPriorASrv_.Reset(); neuralPriorA_.Reset();
    neuralPriorBUav_.Reset(); neuralPriorBSrv_.Reset(); neuralPriorB_.Reset();
    for (int i = 0; i < 5; ++i) {
        neuralEncAUav_[i].Reset(); neuralEncASrv_[i].Reset(); neuralEncA_[i].Reset();
        neuralEncBUav_[i].Reset(); neuralEncBSrv_[i].Reset(); neuralEncB_[i].Reset();
        neuralEncAValid_[i] = false;
        neuralEncBValid_[i] = false;
        neuralRgbAUav_[i].Reset(); neuralRgbASrv_[i].Reset(); neuralRgbA_[i].Reset();
        neuralRgbBUav_[i].Reset(); neuralRgbBSrv_[i].Reset(); neuralRgbB_[i].Reset();
        neuralRgbAValid_[i] = false;
        neuralRgbBValid_[i] = false;
    }
    for (int i = 0; i < 2; ++i) {
        neuralReticleUav_[i].Reset(); neuralReticleSrv_[i].Reset(); neuralReticle_[i].Reset();
    }
    neuralFlowOutUav_.Reset(); neuralFlowOutSrv_.Reset(); neuralFlowOut_.Reset();
    neuralMaskOutUav_.Reset(); neuralMaskOutSrv_.Reset(); neuralMaskOut_.Reset();
    samPoint_.Reset(); samLinear_.Reset();
    flowTimers_ = {};
    blendTimers_ = {};
    flowShaderVariantSet_ = false;
    flowShadersOptimized_ = false;
    hasGlobalMotionModels_ = false;
    globalMotionFitAvailable_ = false;
    flowPropagationAvailable_ = false;
    flowGpuMs_ = blendGpuMs_ = 0.0f;
    dev_ = nullptr;
    w_ = h_ = gw_ = gh_ = 0;
    hasPrev_ = hasCur_ = hasOutput_ = false;
    hasReverseFlow_ = false;
}

} // namespace fs
