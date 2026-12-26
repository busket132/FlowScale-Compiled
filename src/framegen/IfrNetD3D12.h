// OSFG / FlowIFRNet, FlowIFRNetLite & FlowFastNet — D3D12 Compute (cs_6_2 FP16) backend with zero-copy D3D11 interop.
// Runs on the exact same IDXGIAdapter1 as the host D3D11 device (Intel Iris Xe or dGPU).
// Supports FSNW v7 (FlowIFRNet, 43 layers), FSNW v8 (FlowIFRNetLite, 29 layers), and FSNW v9 (FlowFastNet, 18 layers).
#pragma once

#include "util/Common.h"
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct ID3D11Device;
struct ID3D11DeviceContext;
struct ID3D11Texture2D;
struct ID3D11Fence;
struct IDXGIAdapter1;
struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;
struct ID3D12RootSignature;
struct ID3D12PipelineState;
struct ID3D12DescriptorHeap;
struct ID3D12Resource;
struct ID3D12Fence;
struct ID3D12QueryHeap;

namespace fs {

struct IfrNetTimings {
    float encMs    = 0.0f; // PyramidEncoder (+ Router/CondConv blend for v7/v8, runs 1x per real frame)
    float decMs    = 0.0f; // Multi-scale IFR Decoder (+ PostWarpSynthLite for v8/v9, runs 1x per frame pair)
    float warpMs   = 0.0f; // Fused Upsample + Soft-Occlusion Warp (runs per generated frame t)
    float totalMs  = 0.0f;
    // Per-stage GPU EMA timings (ms) for FastNet v9/v10/v11
    float encS4Ms  = 0.0f;
    float encS8Ms  = 0.0f;
    float encS16Ms = 0.0f;
    float encS32Ms = 0.0f;
    float dec32Ms  = 0.0f;
    float dec16Ms  = 0.0f;
    float dec8Ms   = 0.0f;
    float dec4Ms   = 0.0f;
    float synthMs  = 0.0f;
};

class IfrNetD3D12 {
public:
    IfrNetD3D12();
    ~IfrNetD3D12();

    IfrNetD3D12(const IfrNetD3D12&) = delete;
    IfrNetD3D12& operator=(const IfrNetD3D12&) = delete;

    // Initialize D3D12 device on the same adapter as d3d11Dev, load FSNW v7/v8/v9 weights and cs_6_2 PSOs.
    // Returns false cleanly if adapter lacks D3D12/SM6.2 FP16, weights are not FSNW v7/v8/v9, or .cso shaders are missing.
    bool Init(ID3D11Device* d3d11Dev,
              ID3D11DeviceContext* d3d11Ctx,
              IDXGIAdapter1* adapter,
              uint32_t outW,
              uint32_t outH,
              float flowScale,
              const std::wstring& weightsPath,
              const std::wstring& csoDir);

    void Shutdown();
    bool IsReady() const { return ready_; }

    // Resize output or change flowScale (e.g. 0.40, 0.50, 0.60, 0.75) without reloading weights/PSOs.
    bool Resize(uint32_t outW, uint32_t outH, float flowScale);

    // Clear temporal pyramid cache on scene cut or capture pause.
    void ResetHistory();

    // Feed a new real D3D11 RGBA8 frame.
    // Swaps cached feature pyramid B -> A, copies new frame into sharedB, runs PyramidEncoder ONCE
    // on frame B, and (for v7/v8) runs FrameRouter + CondConv blend once both A and B are valid.
    bool OnNewRealFrame(ID3D11Texture2D* realFrameRgba);

    // Generate interpolated frame at t in (0, 1) and copy result into caller's D3D11 output texture.
    bool Generate(double t, ID3D11Texture2D* dstD3D11Rgba, bool allowDeferred = false);
    bool CanSubmitPair(unsigned submissions) const;
    bool PollOutput();
    ID3D11Texture2D* PendingOutput() const { return pendingDst_.Get(); }
    void DiscardOutput(ID3D11Texture2D* tex) {
        if (pendingDst_.Get() == tex) pendingDst_.Reset();
    }

    IfrNetTimings Timings() const { return timings_; }
    uint32_t ArchId() const { return archId_; }
    uint32_t Experts() const { return experts_; }
    uint32_t FlowWidth() const { return flowW_; }
    uint32_t FlowHeight() const { return flowH_; }
    void     SetMotionVerify(bool enabled);
    bool     IsMotionVerifyEnabled() const { return motionVerifyEnabled_; }
    bool     HasMotionVerify() const { return archId_ == 13; }

private:
    static constexpr uint32_t kNumLayersV7  = 43;
    static constexpr uint32_t kNumLayersV8  = 29;
    static constexpr uint32_t kNumLayersV9  = 18;
    static constexpr uint32_t kNumLayersV10 = 23;
    static constexpr uint32_t kNumLayersV12 = 23;
    static constexpr uint32_t kNumLayersV13 = 29;
    static constexpr uint32_t kMoeVec4V7   = 1658;
    static constexpr uint32_t kMoeVec4V8   = 929;
    static constexpr uint32_t kMaxExperts  = 8;
    static constexpr uint32_t kRingSize    = 4;
    static constexpr uint32_t kTsPerSlot   = 24;

    enum PsoId : uint32_t {
        PSO_ENC_S1_CONV = 0,
        PSO_ENC_S1_DWPW,
        PSO_ENC_CONV3X3,
        PSO_ENC_FAST_CONV4X4S4,
        PSO_ENC_FAST_CONV6X6S4,
        PSO_MV_ENC,
        PSO_MV_DW1,
        PSO_MV_DW2PW,
        PSO_MV_SELECT,
        PSO_MV_WARP,
        PSO_ROUTER,
        PSO_BLEND_MOE,
        PSO_BUILD_D32,
        PSO_BUILD_D32_TEMP,
        PSO_BUILD_LVL,
        PSO_DEC_INPROJ,
        PSO_DEC_DW_MOE,
        PSO_DEC_DW2_PW2_RES,
        PSO_DEC_OUT,
        PSO_FAST_DEC16_IN,
        PSO_FAST_DECLVL_IN,
        PSO_FAST_DEC_DWPWOUT,
        PSO_SYNTH_LITE,
        PSO_CONVEX_WARP,
        PSO_BILATERAL_WARP,
        PSO_XE_D4_IN, PSO_XE_D4_OUT,
        PSO_XE_D8_IN, PSO_XE_D8_OUT,
        PSO_XE_SYNTH, PSO_XE_WARP, PSO_XE_S8,
        PSO_XE_D16BUILD,
        PSO_XE_D16PROJ,
        PSO_XE_D16OUT,
        PSO_XE_D32BUILD,
        PSO_XE_D32PROJ,
        PSO_XE_D32OUT,
        PSO_XE_COARSEDW,
        PSO_XE_S16,
        PSO_XE_S32,
        PSO_XE_PACK16,
        PSO_XE_MIDWARP,
        PSO_XE_MIDEARLY,
        PSO_XE_R16FULLWARP,
        PSO_XE_R16FULLEARLY,
        PSO_XE_R16MIDWARP,
        PSO_XE_R16MIDEARLY,
        PSO_COUNT
    };

    struct LevelRes {
        uint32_t w = 0;
        uint32_t h = 0;
        CPtr<ID3D12Resource> featA;   // Texture2DArray R16G16B16A16_FLOAT
        CPtr<ID3D12Resource> featB;
        CPtr<ID3D12Resource> decIn;   // Assembled decoder input (reused for up_mask in v7 d2, packed_4 in v8/v9 d4)
        CPtr<ID3D12Resource> decH;    // in_proj output h
        CPtr<ID3D12Resource> decR1;   // dw+moe output r1 (v7 only)
        CPtr<ID3D12Resource> decHR;   // h + r (v7/v8 all levels; v9 d16 only)
        CPtr<ID3D12Resource> decOut;  // [p(5), ctx(...)] (or packed_2 for v7 d2)
        CPtr<ID3D12Resource> priorUp; // upsampled prior (2 slices) or up_mask (9 slices for v7 d2)
    };

    bool LoadFsnwWeights(const std::wstring& path);
    bool CreateRootSigAndPsos(const std::wstring& csoDir);
    bool CreateSharedInterop(uint32_t outW, uint32_t outH);
    bool CreatePyramidResources(uint32_t flowW, uint32_t flowH);
    bool WaitD3D12Idle();
    bool CopyOutput(ID3D11Texture2D* dstD3D11Rgba, uint64_t produced);
    bool WaitD3D12Fence(uint64_t target);
    void Transition(ID3D12Resource* res, uint32_t targetState);
    struct FrameCtx {
        CPtr<ID3D12CommandAllocator> alloc;
        CPtr<ID3D12DescriptorHeap>   srvUavHeap;
        CPtr<ID3D12Resource>         cbRingBuf;
        uint8_t*                     cbMapped = nullptr;
        CPtr<ID3D12Resource>         tsReadback;
        uint64_t                     fence = 0;
        uint32_t                     tsKind = 0;  // 0=none, 1=enc, 2=dec+warp, 3=warp-only
        uint32_t                     tsFlags = 0; // bit0=enc.s4..s16, bit1=enc.s32, bit2=dec.d32, bit3=dec.d16..syn
    };
    void PollTimestamps(FrameCtx& slot);
    bool AcquireSlot(FrameCtx** outSlot);
    bool UsesMoe() const { return archId_ == 7 || archId_ == 8; }
    bool IsFastNet() const { return archId_ == 9 || archId_ == 10 || archId_ == 11 || archId_ == 12 || archId_ == 13; }
    bool IsTemporal() const { return archId_ == 11; }

    // Host D3D11 pointers (non-owning)
    ID3D11Device*        d11Dev_ = nullptr;
    ID3D11DeviceContext* d11Ctx_ = nullptr;

    // D3D12 core
    CPtr<ID3D12Device>              d12Dev_;
    CPtr<ID3D12CommandQueue>        queue_;
    std::array<FrameCtx, kRingSize> ring_;
    uint32_t                        ringIdx_ = 0;
    CPtr<ID3D12GraphicsCommandList> cmd_;
    CPtr<ID3D12RootSignature>       rootSig_;
    std::array<CPtr<ID3D12PipelineState>, PSO_COUNT> psos_;
    unsigned schedule_ = 0, ringSize_ = 3;
    CPtr<ID3D11Texture2D> pendingDst_;
    uint64_t pendingFence_ = 0;
    uint64_t lastReadA_ = 0, lastReadB_ = 0;
    uint64_t deferredCount_ = 0, resolvedCount_ = 0;
    uint32_t xeMask_ = 0; // v10 only; see docs/XEOPT_RU.md
    CPtr<ID3D12Resource> xeSpread_;
    double submitInMs_ = 0., submitOutMs_ = 0.;
    uint32_t submitInCount_ = 0, submitOutCount_ = 0;
    double slotSumMs_ = 0., slotMaxMs_ = 0.;
    uint32_t slotCalls_ = 0, slotSlow_ = 0;
    uint32_t                        descSize_ = 0;

    // Zero-copy D3D11 <-> D3D12 shared textures & fence
    CPtr<ID3D11Texture2D> d11SharedA_;
    CPtr<ID3D11Texture2D> d11SharedB_;
    CPtr<ID3D11Texture2D> d11SharedOut_;
    CPtr<ID3D12Resource>  d12SharedA_;
    CPtr<ID3D12Resource>  d12SharedB_;
    CPtr<ID3D12Resource>  d12SharedOut_;
    // D3D11 signals only the upload/release timeline; D3D12 signals only completion.
    CPtr<ID3D11Fence>     upload11_;
    CPtr<ID3D12Fence>     upload12_;
    CPtr<ID3D11Fence>     d11Fence_;
    CPtr<ID3D12Fence>     d12Fence_;
    uint64_t              fenceVal_ = 0;
    uint64_t              lastD12Fence_ = 0;
    uint64_t              d11OutDoneFence_ = 0;
    void*                 fenceEvent_ = nullptr;

    // FSNW v7/v8/v9 GPU weight buffers
    CPtr<ID3D12Resource> weightsBuf_;      // StructuredBuffer<float16_t4>
    CPtr<ID3D12Resource> layerOffsetsBuf_; // StructuredBuffer<uint> (numLayers_ + 1 uints)
    CPtr<ID3D12Resource> alphaBuf_;        // RWStructuredBuffer<float> (8 floats)
    CPtr<ID3D12Resource> activeMoeBuf_;    // RWStructuredBuffer<float16_t4> (up to 1658 vec4h)

    // Pyramid levels: [0]=1/2 (v7 only), [1]=1/4, [2]=1/8, [3]=1/16, [4]=1/32 (v7/v8 only)
    std::array<LevelRes, 5> lvls_;
    std::array<LevelRes, 5> lvlsLow_; // FSNW v13 low-scale (0.5x) pyramid for MotionVerify
    CPtr<ID3D12Resource> mvTmp0_;     // MotionInspector enc.0 out (4 slices FP16, mvW x mvH)
    CPtr<ID3D12Resource> mvTmp1_;     // MotionInspector enc.2 out (4 slices FP16, mvW x mvH)
    CPtr<ID3D12Resource> mvEmbLo_;    // MotionInspector Lo emb (4 slices FP16, mvW x mvH)
    CPtr<ID3D12Resource> mvEmbHi_;    // MotionInspector Hi emb (4 slices FP16, mvW x mvH)
    CPtr<ID3D12Resource> mvSelOut_;   // Selected flow + mask (2 slices FP16, mvW x mvH)
    CPtr<ID3D12Resource> encTmpS1_; // Intermediate at 1/2 res after s1.0 (v7/v8 only)
    std::array<CPtr<ID3D12Resource>, 4> encTmp_; // Intermediates for s2..s5 (v7) or s2..s4 (v8: [1..3])

    // Timestamp query heap (optional non-blocking per-stage GPU profiling)
    CPtr<ID3D12QueryHeap> tsHeap_;
    uint64_t              tsFreq_ = 0;
    uint64_t              lastProfileLogTick_ = 0;

    std::unordered_map<ID3D12Resource*, uint32_t> resStates_;
    uint32_t inFormat_ = 87;   // DXGI_FORMAT_B8G8R8A8_UNORM
    uint32_t outFormat_ = 28;  // DXGI_FORMAT_R8G8B8A8_UNORM (matches FrameGen output)
    uint32_t outW_ = 0, outH_ = 0;
    uint32_t flowW_ = 0, flowH_ = 0;
    uint32_t lowW_ = 0, lowH_ = 0;
    uint32_t mvW_ = 0, mvH_ = 0;
    float    flowScale_ = 0.60f;
    uint32_t archId_ = 7;
    uint32_t numLayers_ = kNumLayersV7;
    uint32_t moeVec4s_ = kMoeVec4V7;
    uint32_t experts_ = 4;
    uint32_t totalVec4s_ = 0;
    bool     ready_ = false;
    bool     hasA_ = false;
    bool     hasB_ = false;
    bool     midFlowValid_ = false;
    bool     motionVerifyEnabled_ = true;
    bool     hasLowA_ = false;
    bool     hasLowB_ = false;
    bool     midFlowUsesMv_ = false;
    CPtr<ID3D12Resource> prevD32Flow_; // FSNW v11 temporal flow prior [f01.xy, f10.xy] at 1/32 (1 slice FP16)
    bool     hasPrevFlow_ = false;
    uint64_t realPairSeq_ = 0;
    uint64_t prevFlowPairSeq_ = 0;
    IfrNetTimings timings_{};
};

} // namespace fs
