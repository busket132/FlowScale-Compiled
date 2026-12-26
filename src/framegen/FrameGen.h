// FlowScale — frame generation: flow-based interpolation engine + optional neural modes.
//
// Pipeline on every new real frame (Flow-based mode):
//   rgba_to_y_half -> four or six luma levels -> coarse-to-fine block flow
//   Balanced/Quality also estimate reverse flow for forward-backward checks.
// On generated ticks:
//   warp_fast(prepared grid, t) or warp_blend(raw fields, t) -> generated RGBA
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
#include "framegen/IfrNetD3D12.h"
#if defined(FS_RIFE_QUALITY)
#include "neural/RifeQuality.h"
#endif
#include "core/Settings.h"
#include "core/FlowMath.h"
#include "core/PacerMath.h"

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
    bool Init(Device& dev, uint32_t srcW, uint32_t srcH, FgQuality q, float artifactSup, int density);
    void Shutdown();

    // Feed a new real frame (engine-owned texture); internally rotates prev<-cur.
    // Runs on the present thread with the shared context.
    void OnNewRealFrame(CPtr<ID3D11Texture2D>& rgba, CPtr<ID3D11ShaderResourceView>& view, double interval = 0.0, bool contourAb = false);
#if defined(FS_CONTOUR_AB)
    bool ContourAbActive() const { return contourAbActive_; }
#endif
    // Drop temporal history after a capture pause/large timestamp discontinuity.
    // GPU resources remain allocated; the next two real frames rebuild the pair.
    void ResetHistory();

#if defined(FS_RIFE_QUALITY)
    void EnableRifePair(bool enable);
    uint64_t RifeFrames() const { return rifeFrames_; }
    uint64_t RifeCutFrames() const { return rifeCutFrames_; }
    double RifeMeanMs() const {
        return rifeFrames_ ? rifeTotalMs_/static_cast<double>(rifeFrames_) : 0.;
    }
    double RifeMaxMs() const { return rifeMaxMs_; }
#endif

    // True once two real frames are in history (generation becomes possible).
    bool Ready() const { return hasPrev_ && hasCur_; }
    bool CanSubmitPair(unsigned n) const { return ifrNet_.CanSubmitPair(n); }
    bool PollOutput() { return ifrNet_.PollOutput(); }
    ID3D11Texture2D* PendingOutput() const { return ifrNet_.PendingOutput(); }
    void DiscardOutput(ID3D11Texture2D* dst) { ifrNet_.DiscardOutput(dst); }

    // Generate the interpolated frame at sub-frame position t; the returned
    // texture stays valid until the next Generate()/OnNewRealFrame() call.
    ID3D11Texture2D* Generate(double t);
    // Generate directly into a caller-owned playout slot. This avoids an
    // additional full-frame CopyResource after every interpolation dispatch.
    // The caller must provide an RGBA8 UAV with the source frame dimensions.
    bool GenerateInto(double t, ID3D11UnorderedAccessView* destinationUav,
                      bool captureDecisionDiagnostics = false
#if defined(FS_SURFACE_LIVE_AB)
                      , bool liveSurface = false
#endif
                      , bool allowDeferred = false);
#if defined(FS_SURFACE_LIVE_AB)
    bool CanRenderLiveSurface(double t) const {
        return Ready() && t == 0.5 && fast_ && useBidirectionalFlow_ &&
            hasReverseFlow_ && surfaceLiveBlend_.Get() != nullptr;
    }
#endif

    // Diagnostic-only GPU readback: writes source A/B, every interpolation
    // sample (plus generated endpoint when requested), flow visualization,
    // confidence heatmap and a CSV containing QPC-relative timestamps.
    // This is intentionally synchronous and should only be enabled for short tests.
    bool DumpDiagnosticSegment(const std::wstring& directory,
                              double sourceCaptureA, double sourceCaptureB,
                              double playoutPtsA, double playoutPtsB,
                              int factor, bool includeGeneratedEndpoint,
                              const FrameSchedule* adaptive = nullptr);

    // The left endpoint remains stable until the next real frame arrives.
    ID3D11Texture2D* PreviousFrame() const { return Ready() ? a_.rgba.Get() : nullptr; }
    ID3D11Texture2D* CurrentFrame() const { return hasCur_ ? b_.rgba.Get() : nullptr; }
    // Last generated frame can be held between scheduled display samples.
    ID3D11Texture2D* LastOutput() const { return hasOutput_ ? out_.Get() : nullptr; }

    // Applies quality/artifact-suppression changes live.
    void ApplySettings(FgQuality q, float artifactSup, int density);

    // Frame generation mode selection.
    enum class Mode { Flow, Neural };
    void SetMode(Mode mode) { mode_ = mode; }
    void SetNeuralHlsl(bool enable);
    void SetNeuralConfig(float flowScale, bool performanceMode);
    void SetGpuSchedulingMode(unsigned mode) { gpuSchedMode_ = std::clamp(mode, 1u, 4u); }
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
    void RecomputeFlow(float historyScale);                   // coarse (+ refine) after each real frame
    bool EnsureDiagnosticResources();
    bool FitGlobalMotion(ID3D11ShaderResourceView* flow,
                         ID3D11UnorderedAccessView* destination);
    bool PropagateLowTextureFlow(ID3D11ShaderResourceView* rawFlow,
                                 ID3D11ShaderResourceView* rawConfidence,
                                 ID3D11ShaderResourceView* currentLuma,
                                 ID3D11UnorderedAccessView* outputFlow,
                                 ID3D11UnorderedAccessView* outputConfidence,
                                 ID3D11UnorderedAccessView* outputProvenance);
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
            coarseR_, refineR_, levels_);
        const float opticalFlowLimit = std::min(searchableRange, minDim * 0.45f);
        return std::max(configured, opticalFlowLimit);
    }

    Device* dev_ = nullptr;
    bool GenerateOptical(double t, ID3D11UnorderedAccessView* destination,
                         bool captureDecisionDiagnostics
#if defined(FS_SURFACE_PROBE)
                         , ID3D11ComputeShader* stopOnlyOverride = nullptr
#endif
#if defined(FS_SURFACE_LIVE_AB)
                         , bool liveSurface = false
#endif
                         );
    NeuralEngine neural_;
#if defined(FS_RIFE_QUALITY)
    RifeQuality rife_;
    bool rifePair_ = false, rifeRendered_ = false, rifeInitAttempted_ = false;
    uint64_t rifeFrames_ = 0, rifeCutFrames_ = 0;
    double rifeTotalMs_ = 0, rifeMaxMs_ = 0;
#endif
    Mode mode_ = Mode::Flow;  // Start with flow-based generation (fallback always available)
    uint32_t w_ = 0, h_ = 0, gw_ = 0, gh_ = 0;

    YChain a_, b_;                          // a = previous real frame, b = latest
    bool hasPrev_ = false, hasCur_ = false, hasOutput_ = false;
    struct HudGrid {
        CPtr<ID3D11Texture2D> texture;
        CPtr<ID3D11ShaderResourceView> srv;
        CPtr<ID3D11UnorderedAccessView> uav;
    };
    HudGrid hudCurrent_, hudPrevious_;
    CPtr<ID3D11Texture2D> historyGrid_;
    CPtr<ID3D11ShaderResourceView> historyGridSrv_;
    CPtr<ID3D11UnorderedAccessView> historyGridUav_;
    double lastGridInterval_ = 0.0;
    uint32_t ModelStride() const {
        const auto cells = uint64_t(gw_) * gh_;
        return cells >= 12000 ? 4u : cells >= 6000 ? 3u : 2u;
    }
    bool hasReverseFlow_ = false;
    bool hasGlobalMotionModels_ = false;
    bool globalMotionFitAvailable_ = false;
    bool flowPropagationAvailable_ = false;

    CPtr<ID3D11Texture2D> flowA_, flowB_, flowForward_;
    CPtr<ID3D11ShaderResourceView> flowASrv_, flowBSrv_, flowForwardSrv_;
    CPtr<ID3D11UnorderedAccessView> flowAUav_, flowBUav_, flowForwardUav_;
    std::array<CPtr<ID3D11Texture2D>, kPyramidLevels> flowPyramid_;
    std::array<CPtr<ID3D11ShaderResourceView>, kPyramidLevels> flowPyramidSrv_;
    std::array<CPtr<ID3D11UnorderedAccessView>, kPyramidLevels> flowPyramidUav_;
    // Final forward-flow confidence components are retained for one-shot diagnostics.
    CPtr<ID3D11Texture2D> flowConfidenceDetails_, flowForwardConfidenceDetails_;
    CPtr<ID3D11ShaderResourceView> flowConfidenceDetailsSrv_, flowForwardConfidenceDetailsSrv_;
    CPtr<ID3D11UnorderedAccessView> flowConfidenceDetailsUav_;
    // Edge-aware propagation output: reused for the reverse field, while the
    // forward copy is retained in flowForward_ and its companion textures.
    CPtr<ID3D11Texture2D> flowPropagated_, flowConfidencePropagated_;
    CPtr<ID3D11ShaderResourceView> flowPropagatedSrv_, flowConfidencePropagatedSrv_;
    CPtr<ID3D11UnorderedAccessView> flowPropagatedUav_, flowConfidencePropagatedUav_;
    CPtr<ID3D11Texture2D> flowForwardProvenance_, flowProvenancePropagated_;
    CPtr<ID3D11ShaderResourceView> flowForwardProvenanceSrv_, flowProvenancePropagatedSrv_;
    CPtr<ID3D11UnorderedAccessView> flowForwardProvenanceUav_, flowProvenancePropagatedUav_;
    // Per-direction robust affine scene-motion priors (3x1 RGBA32F).
    CPtr<ID3D11Texture2D> globalMotionForward_, globalMotionReverse_;
    CPtr<ID3D11ShaderResourceView> globalMotionForwardSrv_, globalMotionReverseSrv_;
    CPtr<ID3D11UnorderedAccessView> globalMotionForwardUav_, globalMotionReverseUav_;
    CPtr<ID3D11Texture2D> out_;
    CPtr<ID3D11UnorderedAccessView> outUav_;
    // Allocated once, written only during the one-shot diagnostic export.
    // u1 stores binary decision masks + fallback reason; u2 stores raw confidences.
    CPtr<ID3D11Texture2D> diagnosticMask_, diagnosticMetrics_;
    CPtr<ID3D11UnorderedAccessView> diagnosticMaskUav_, diagnosticMetricsUav_;
    CPtr<ID3D11Buffer> cb_;
    CPtr<ID3D11Buffer> globalMotionCb_, flowPropagateCb_;
    CPtr<ID3D11SamplerState> samPoint_, samLinear_;

    CShader toY_, down2x_, coarse_, refine_, pyramidFlow_, globalMotionFit_,
            flowPropagate_, blend_, wideMotion_, prepareMotion_, fastBlend_;

    // Native HLSL neural interpolation (activated when FS_NEURAL_HLSL=1 + neural_hlsl_weights.bin)
    bool InitNeuralHlsl();
    void RebuildNeuralGridTextures();
    bool DispatchNeuralHlsl(double t, ID3D11UnorderedAccessView* destinationUav, uint32_t debugView = 0);
    bool neuralHlslEnabled_ = false;
    float neuralFlowScale_ = 0.75f;
    bool neuralPerformance_ = false;
    bool neuralPyramidValid_ = false;
    uint32_t neuralPriorW_ = 0, neuralPriorH_ = 0;
    bool neuralHlslReady_ = false;
    bool neuralHlslInitAttempted_ = false;
    uint32_t neuralHlslVersion_ = 0;
    uint32_t neuralScales_ = 3;
    uint32_t neuralBaseCh_ = 16;
    uint32_t neuralB2MidCh_ = 16;
    uint32_t neuralArrW_ = 0, neuralArrH_ = 0;
    struct AlignTexture {
        CPtr<ID3D11Texture2D> tex;
        CPtr<ID3D11ShaderResourceView> srv;
        CPtr<ID3D11UnorderedAccessView> uav;
    };
    struct AlignResources {
        AlignTexture scores[2], decision, layers[2], rgb[5][2], enc[4][2], flow, mask;
        CPtr<ID3D11Buffer> args;
        CPtr<ID3D11UnorderedAccessView> argsUav;
    } align_;
    AlignTexture guardTiles_[2];
    CShader guardDetect_, guardClean_, guardResolve_, convPair_;
    bool leanLocal_=false, guardEnabled_=false, pairConvEnabled_=false;
    CShader alignScore_, alignAccept_, alignShift_, alignLayer_;
    bool alignmentEnabled_ = false;
    CShader neuralFlow_, neuralWarp_;
    CShader neuralConv3x3_, neuralDwPw_, neuralEnc0_, neuralEnc1Norm_, neuralCorr_, neuralSynth_;
    CPtr<ID3D11Buffer> neuralCb_, neuralWarpCb_, neuralWeights_;
    CPtr<ID3D11ShaderResourceView> neuralWeightsSrv_;
    CPtr<ID3D11Texture2D> neuralFeatA_, neuralFeatB_, neuralPriorA_, neuralPriorB_, neuralFlowOut_, neuralMaskOut_;
    CPtr<ID3D11ShaderResourceView> neuralFeatASrv_, neuralFeatBSrv_, neuralPriorASrv_, neuralPriorBSrv_, neuralFlowOutSrv_, neuralMaskOutSrv_;
    CPtr<ID3D11UnorderedAccessView> neuralFeatAUav_, neuralFeatBUav_, neuralPriorAUav_, neuralPriorBUav_, neuralFlowOutUav_, neuralMaskOutUav_;
    CPtr<ID3D11Texture2D> neuralEncA_[5], neuralEncB_[5];
    CPtr<ID3D11ShaderResourceView> neuralEncASrv_[5], neuralEncBSrv_[5];
    CPtr<ID3D11UnorderedAccessView> neuralEncAUav_[5], neuralEncBUav_[5];
    bool neuralEncAValid_[5]{};
    bool neuralEncBValid_[5]{};
    CPtr<ID3D11Texture2D> neuralRgbA_[5], neuralRgbB_[5];
    CPtr<ID3D11ShaderResourceView> neuralRgbASrv_[5], neuralRgbBSrv_[5];
    CPtr<ID3D11UnorderedAccessView> neuralRgbAUav_[5], neuralRgbBUav_[5];
    bool neuralRgbAValid_[5]{};
    bool neuralRgbBValid_[5]{};
    CPtr<ID3D11Texture2D> neuralReticle_[2];
    CPtr<ID3D11ShaderResourceView> neuralReticleSrv_[2];
    CPtr<ID3D11UnorderedAccessView> neuralReticleUav_[2];
    int neuralReticleIdx_ = 0;
#if defined(FS_SURFACE_LIVE_AB)
    CShader surfaceLiveBlend_;
#endif
#if defined(FS_CONTOUR_AB)
    CShader contourBlend_;
    bool contourAbAvailable_ = false, contourAbActive_ = false;
#endif
    bool fast_ = false;
    int levels_ = kPyramidLevels;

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
    unsigned gpuSchedMode_ = 4u;
    IfrNetD3D12 ifrNet_;
};

} // namespace fs
