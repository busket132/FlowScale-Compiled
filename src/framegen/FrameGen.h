// FlowScale — frame generation: flow-based interpolation engine + optional neural modes.
//
// Pipeline on every new real frame (Flow-based mode):
//   rgba_to_y_half -> six-level luma pyramid -> coarse-to-fine block flow
//   Balanced/Quality also estimate reverse flow for forward-backward checks.
// On generated ticks:
//   warp_blend(prev, cur, forward/reverse flow, t) -> generated RGBA
//
// Neural mode (if NeuralEngine compiled in):
//   Interpolate(prev, cur, t) -> generated RGBA (source resolution)
//
// Presenter performs only a simple bilinear fit when source and monitor sizes differ.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include "gfx/CShader.h"
#include "gfx/Device.h"
#include "neural/NeuralEngine.h"
#include "core/Settings.h"
#include "core/FlowMath.h"

namespace fs {

// Shared HLSL cbuffer layout (src/framegen/shaders/register_map.hlsli).
struct FgCb {
    uint32_t srcSize[2];
    uint32_t dstSize[2];
    float    tParam;
    float    tau;
    float    kOcc;
    float    flowClamp;
    int32_t  searchR;
    int32_t  refineR;
    int32_t  gridStep;
    float    artifactSuppression;
    uint32_t diagnosticEnabled;
    uint32_t padding[3];
};
static_assert(sizeof(FgCb) == 64, "cbuffer layout drift");

inline void UploadCb(ID3D11DeviceContext* ctx, ID3D11Buffer* cb, const FgCb& v) {
    D3D11_MAPPED_SUBRESOURCE m{};
    if (SUCCEEDED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
        memcpy(m.pData, &v, sizeof(v));
        ctx->Unmap(cb, 0);
    }
}

class FrameGen {
public:
    // Compiles shaders and allocates textures for a source size.
    bool Init(Device& dev, uint32_t srcW, uint32_t srcH, FgQuality q, float artifactSup);
    void Shutdown();

    // Feed a new real frame (engine-owned texture); internally rotates prev<-cur.
    // Runs on the present thread with the shared context.
    void OnNewRealFrame(ID3D11Texture2D* rgba);
    // Drop temporal history after a capture pause/large timestamp discontinuity.
    // GPU resources remain allocated; the next two real frames rebuild the pair.
    void ResetHistory();

    // True once two real frames are in history (generation becomes possible).
    bool Ready() const { return hasPrev_ && hasCur_; }

    // Generate the interpolated frame at sub-frame position t; the returned
    // texture stays valid until the next Generate()/OnNewRealFrame() call.
    ID3D11Texture2D* Generate(double t);
    // Generate directly into a caller-owned playout slot. This avoids an
    // additional full-frame CopyResource after every interpolation dispatch.
    // The caller must provide an RGBA8 UAV with the source frame dimensions.
    bool GenerateInto(double t, ID3D11UnorderedAccessView* destinationUav,
                      bool captureDecisionDiagnostics = false);

    // Diagnostic-only GPU readback: writes source A/B, every interpolation
    // sample (plus generated endpoint when requested), flow visualization,
    // confidence heatmap and a CSV containing QPC-relative timestamps.
    // This is intentionally synchronous and should only be enabled for short tests.
    bool DumpDiagnosticSegment(const std::wstring& directory,
                              double sourceCaptureA, double sourceCaptureB,
                              double playoutPtsA, double playoutPtsB,
                              int factor, bool includeGeneratedEndpoint);

    // The left endpoint remains stable until the next real frame arrives.
    ID3D11Texture2D* PreviousFrame() const { return Ready() ? a_.rgba.Get() : nullptr; }
    ID3D11Texture2D* CurrentFrame() const { return hasCur_ ? b_.rgba.Get() : nullptr; }
    // Last generated frame can be held between scheduled display samples.
    ID3D11Texture2D* LastOutput() const { return hasOutput_ ? out_.Get() : nullptr; }

    // Applies quality/artifact-suppression changes live.
    void ApplySettings(FgQuality q, float artifactSup);

    // Frame generation mode selection.
    enum class Mode { Flow, Neural };
    void SetMode(Mode mode) { mode_ = mode; }
    Mode GetMode() const { return mode_; }

    // Non-blocking D3D11 timestamp measurements (EMA, milliseconds).
    float FlowGpuMs() const { return flowGpuMs_; }
    float BlendGpuMs() const { return blendGpuMs_; }
    
    // Detailed profiling metrics (Phase 2 instrumentation)
    // Individual shader stages can be tracked with extended timer ring
    struct DetailedMetrics {
        float toYMs = 0.0f;
        float coarseMs = 0.0f;
        float refineMs = 0.0f;
        float blendMs = 0.0f;
    } metrics_ = {};

    uint32_t Width()  const { return w_; }
    uint32_t Height() const { return h_; }

private:
    static constexpr int kPyramidLevels = 6; // half-resolution through 1/64 input
    struct YChain {  // rgba + half-resolution luma pyramid
        CPtr<ID3D11Texture2D> rgba;
        CPtr<ID3D11Texture2D> half, quart;
        CPtr<ID3D11ShaderResourceView> rgbaSrv, halfSrv, quartSrv;
        CPtr<ID3D11UnorderedAccessView> halfUav, quartUav;
        std::array<CPtr<ID3D11Texture2D>, kPyramidLevels - 2> lower;
        std::array<CPtr<ID3D11ShaderResourceView>, kPyramidLevels - 2> lowerSrv;
        std::array<CPtr<ID3D11UnorderedAccessView>, kPyramidLevels - 2> lowerUav;
    };
    void BuildYChain(YChain& y);
    void ComputeYChain(YChain& y);          // rgba -> full -> half -> quart
    ID3D11ShaderResourceView* LumaSrv(const YChain& y, int level) const;
    ID3D11UnorderedAccessView* LumaUav(YChain& y, int level) const;
    uint32_t LumaWidth(int level) const;
    uint32_t LumaHeight(int level) const;
    void BuildFlowResources();
    bool LoadFlowShaders(bool optimized);
    void RecomputeFlow();                   // coarse (+ refine) after each real frame
    bool EnsureDiagnosticResources();
    struct GpuTimerSlot {
        CPtr<ID3D11Query> disjoint, begin, end;
        bool pending = false;
    };
    using GpuTimerRing = std::array<GpuTimerSlot, 4>;
    bool CreateGpuTimerRing(GpuTimerRing& ring);
    void PollGpuTimerRing(GpuTimerRing& ring, float& emaMs);
    int BeginGpuTimer(GpuTimerRing& ring, float& emaMs);
    void EndGpuTimer(GpuTimerRing& ring, int slot);
    float FlowClampPx() const {
        const float minDim = float(std::min(w_, h_));
        const float configured = clampFrac_ * minDim;
        if (!usePyramidFlow_) return configured;
        // Do not clamp away vectors the configured pyramid search can actually
        // recover. A separate geometric cap prevents extreme warps near borders.
        const float searchableRange = flow::PyramidSearchRangePixels(
            coarseR_, refineR_, kPyramidLevels);
        const float opticalFlowLimit = std::min(searchableRange, minDim * 0.45f);
        return std::max(configured, opticalFlowLimit);
    }

    Device* dev_ = nullptr;
    NeuralEngine neural_;
    Mode mode_ = Mode::Flow;  // Start with flow-based generation (fallback always available)
    uint32_t w_ = 0, h_ = 0, gw_ = 0, gh_ = 0;

    YChain a_, b_;                          // a = previous real frame, b = latest
    bool hasPrev_ = false, hasCur_ = false, hasOutput_ = false;
    bool hasReverseFlow_ = false;

    CPtr<ID3D11Texture2D> flowA_, flowB_, flowForward_;
    CPtr<ID3D11ShaderResourceView> flowASrv_, flowBSrv_, flowForwardSrv_;
    CPtr<ID3D11UnorderedAccessView> flowAUav_, flowBUav_, flowForwardUav_;
    std::array<CPtr<ID3D11Texture2D>, kPyramidLevels> flowPyramid_;
    std::array<CPtr<ID3D11ShaderResourceView>, kPyramidLevels> flowPyramidSrv_;
    std::array<CPtr<ID3D11UnorderedAccessView>, kPyramidLevels> flowPyramidUav_;
    // Per-level confidence components: uniqueness, texture, match, prior confidence.
    std::array<CPtr<ID3D11Texture2D>, kPyramidLevels> flowPyramidConfidence_;
    std::array<CPtr<ID3D11UnorderedAccessView>, kPyramidLevels> flowPyramidConfidenceUav_;
    // Final forward-flow confidence components are retained for one-shot diagnostics.
    CPtr<ID3D11Texture2D> flowConfidenceDetails_, flowForwardConfidenceDetails_;
    CPtr<ID3D11UnorderedAccessView> flowConfidenceDetailsUav_;
    CPtr<ID3D11Texture2D> out_;
    CPtr<ID3D11UnorderedAccessView> outUav_;
    // Allocated once, written only during the one-shot diagnostic export.
    // u1 stores binary decision masks + fallback reason; u2 stores raw confidences.
    CPtr<ID3D11Texture2D> diagnosticMask_, diagnosticMetrics_;
    CPtr<ID3D11UnorderedAccessView> diagnosticMaskUav_, diagnosticMetricsUav_;
    CPtr<ID3D11Buffer> cb_;
    CPtr<ID3D11SamplerState> samPoint_, samLinear_;

    CShader toY_, down2x_, coarse_, refine_, pyramidFlow_, blend_;

    // Timestamp queries never stall the render thread: results are polled
    // several frames later and smoothed into per-stage GPU-time estimates.
    GpuTimerRing flowTimers_{}, blendTimers_{};
    float flowGpuMs_ = 0.0f, blendGpuMs_ = 0.0f;

    // Tunables (quality preset + artifact suppression slider).
    int   coarseR_ = 12, refineR_ = 5;
    int   gridStep_ = 8;
    bool  useRefine_ = true;
    bool  usePyramidFlow_ = false;
    bool  useBidirectionalFlow_ = true;
    bool  flowShaderVariantSet_ = false;
    bool  flowShadersOptimized_ = false;
    float tau_ = 0.10f, kOcc_ = 14.0f, clampFrac_ = 0.12f;
    float artifactSuppression_ = 0.50f;
    
    // Additional optimization flags
    bool  aggressivePerformance_ = false;  // RTX 3070 laptop mode
    int   maxSearchSamples_ = 0;  // 0 = unlimited, >0 = cap for mobile
};

} // namespace fs
