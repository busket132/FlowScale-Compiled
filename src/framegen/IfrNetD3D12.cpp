// OSFG / FlowIFRNet & FlowIFRNetLite — D3D12 Compute (cs_6_2 FP16) backend implementation.
// Supports FSNW v7 (FlowIFRNet, 43 layers), v8 (FlowIFRNetLite, 29 layers), v9 (FlowFastNet, 18 layers), and v10 (FlowFastNet v4.5, 23 layers).
#include "framegen/IfrNetD3D12.h"
#include "util/Log.h"
#include "framegen/GpuScheduling.h"

#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <chrono>
#include <cstring>
#include <fstream>

#pragma comment(lib, "d3d12.lib")

namespace fs {

namespace {

constexpr uint32_t kCbAlign = 256;
constexpr uint32_t kMaxCbSlots = 128; // 128 * 256 = 32 KB upload ring per frame (dual-scale MotionVerify)

// Exact shader constant buffers matching ifrnet_*.hlsl
struct alignas(16) EncCb {
    uint32_t srcSize[2];
    uint32_t dstSize[2];
    uint32_t inSlices;
    uint32_t outSlices;
    uint32_t outCh;
    uint32_t layerId;
    uint32_t layerId2;
    uint32_t stride;
    uint32_t pad[2];
};

struct alignas(16) RouterCb {
    uint32_t size32[2];
    uint32_t experts;
    uint32_t archId;
};

struct alignas(16) DecCb {
    uint32_t size[2];
    uint32_t prevSize[2];
    uint32_t inCh;
    uint32_t midCh;
    uint32_t outCh;
    uint32_t featCh;
    uint32_t ctxInCh;
    uint32_t dwDilation;
    uint32_t outKernel;
    uint32_t baseLayer;
    uint32_t moeOffset;
    float    tParam;
    uint32_t levelFlags;
    uint32_t pad;
};

struct alignas(16) SynthCb {
    uint32_t size4[2];
    uint32_t baseLayer;
    uint32_t pad;
};

struct alignas(16) WarpCb {
    uint32_t outSize[2];
    uint32_t halfSize[2];
    float    flowScale[2];
    float    tParam;
    float    pad;
};

struct alignas(16) MotionVerifyCb {
    uint32_t outSize[2];
    uint32_t mvSize[2];
    float    loScale[2];
    float    hiScale[2];
    uint32_t candIdx;
    uint32_t baseLayer;
    float    tParam;
    uint32_t pad;
};

// Simple standard CRC32 (matches Python zlib.crc32)
uint32_t ComputeCrc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

bool ReadWholeFile(const std::wstring& path, std::vector<uint8_t>& out) {
    std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

uint32_t AlignUp32(uint32_t v) {
    return std::max<uint32_t>(32u, ((v + 16u) / 32u) * 32u);
}

uint32_t DivCeil(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

D3D12_RESOURCE_BARRIER TransitionBarrier(ID3D12Resource* res,
                                         D3D12_RESOURCE_STATES before,
                                         D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    return b;
}

D3D12_RESOURCE_BARRIER UavBarrier(ID3D12Resource* res = nullptr) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    return b;
}

CPtr<ID3D12Resource> CreateTex2DArrayFP16(ID3D12Device* dev, uint32_t w, uint32_t h, uint32_t slices,
        DXGI_FORMAT fmt = DXGI_FORMAT_R16G16B16A16_FLOAT) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = static_cast<UINT16>(slices);
    rd.MipLevels = 1;
    rd.Format = fmt;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    CPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                 D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
    return res;
}

CPtr<ID3D12Resource> CreateGpuBuffer(ID3D12Device* dev, uint64_t bytes, D3D12_HEAP_TYPE heapType,
                                     D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heapType;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    CPtr<ID3D12Resource> res;
    dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res));
    return res;
}

// Universal compute root signature shared by all PSOs:
//   Slot 0: Root CBV (b0)
//   Slot 1: Descriptor table of 8 SRVs (t0..t7)
//   Slot 2: Descriptor table of 2 UAVs (u0..u1)
//   Static sampler s0: Linear Clamp
CPtr<ID3D12RootSignature> BuildComputeRootSig(ID3D12Device* dev) {
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 8;
    srvRange.BaseShaderRegister = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 2;
    uavRange.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &srvRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &uavRange;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_STATIC_SAMPLER_DESC samp{};
    samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.ShaderRegister = 0;
    samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = 3;
    desc.pParameters = params;
    desc.NumStaticSamplers = 1;
    desc.pStaticSamplers = &samp;

    CPtr<ID3DBlob> sigBlob, errBlob;
    if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob))) {
        return nullptr;
    }
    CPtr<ID3D12RootSignature> rs;
    if (FAILED(dev->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rs)))) {
        return nullptr;
    }
    return rs;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

IfrNetD3D12::IfrNetD3D12() = default;
IfrNetD3D12::~IfrNetD3D12() { Shutdown(); }

bool IfrNetD3D12::Init(ID3D11Device* d3d11Dev,
                       ID3D11DeviceContext* d3d11Ctx,
                       IDXGIAdapter1* adapter,
                       uint32_t outW,
                       uint32_t outH,
                       float flowScale,
                       const std::wstring& weightsPath,
                       const std::wstring& csoDir) {
    Shutdown();
    if (!d3d11Dev || !d3d11Ctx || !adapter || outW == 0 || outH == 0) return false;
    d11Dev_ = d3d11Dev;
    d11Ctx_ = d3d11Ctx;

    // 1. Create D3D12 device on the exact same adapter as D3D11
    if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d12Dev_)))) {
        LOGW("IfrNetD3D12: D3D12CreateDevice failed");
        return false;
    }

    // Verify native 16-bit shader ops (Intel Iris Xe Gen12+, RTX 20/30/40+, RDNA+)
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts4{};
    if (FAILED(d12Dev_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opts4, sizeof(opts4))) ||
        !opts4.Native16BitShaderOpsSupported) {
        LOGW("IfrNetD3D12: GPU does not support SM 6.2 native 16-bit shader ops");
        Shutdown();
        return false;
    }

    schedule_ = gpu::DefaultMode;
    wchar_t mode[8]{};
    const DWORD len = GetEnvironmentVariableW(L"FLOWSCALE_GPU_SCHED", mode, 8);
    if (len == 1 && mode[0] >= L'0' && mode[0] <= L'4')
        schedule_ = static_cast<unsigned>(mode[0] - L'0');
    else if (len) LOGW("Ignoring invalid FLOWSCALE_GPU_SCHED (expected 0..4)");
    const unsigned requestedSchedule = schedule_;
    // 2. Command queue, allocator, list
    D3D12_COMMAND_QUEUE_DESC qd{};
    auto createQueue = [&](unsigned candidate, bool high) {
        qd.Type = gpu::Compute(candidate) ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
        qd.Priority = high ? D3D12_COMMAND_QUEUE_PRIORITY_HIGH : D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        queue_.Reset();
        const HRESULT hr = d12Dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
        if (FAILED(hr)) {
            LOGW("GPU Scheduling queue creation failed mode=%u priority=%d hr=0x%08X",
                 candidate, static_cast<int>(qd.Priority), static_cast<unsigned>(hr));
            return false;
        }
        return true;
    };
    if (!gpu::CreateQueue(schedule_, createQueue)) {
        Shutdown();
        return false;
    }
    ringSize_ = gpu::RingSize(schedule_);
    LOGI("GPU Scheduling v1 requested=%u active=%u queue=%s priority=%d slots=%u deferredX2=%u",
         requestedSchedule, schedule_, gpu::Compute(schedule_) ? "compute" : "direct",
         static_cast<int>(qd.Priority), ringSize_, unsigned(gpu::Deferred(schedule_)));

    // 3. Bounded command allocators, descriptor heaps, CB rings & timestamp readbacks
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 1024;
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    descSize_ = d12Dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    for (uint32_t i = 0; i < kRingSize; ++i) {
        auto& s = ring_[i];
        if (FAILED(d12Dev_->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&s.alloc))) ||
            FAILED(d12Dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&s.srvUavHeap)))) {
            Shutdown();
            return false;
        }
        s.cbRingBuf = CreateGpuBuffer(d12Dev_.Get(), kCbAlign * kMaxCbSlots, D3D12_HEAP_TYPE_UPLOAD,
                                      D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        if (!s.cbRingBuf || FAILED(s.cbRingBuf->Map(0, nullptr, reinterpret_cast<void**>(&s.cbMapped)))) {
            Shutdown();
            return false;
        }
        s.tsReadback = CreateGpuBuffer(d12Dev_.Get(), kTsPerSlot * sizeof(uint64_t), D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        s.fence = 0;
        s.tsKind = 0;
        s.tsFlags = 0;
    }
    if (FAILED(d12Dev_->CreateCommandList(0, qd.Type, ring_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&cmd_)))) {
        Shutdown();
        return false;
    }
    cmd_->Close();

    // 4. Two single-producer timelines shared between D11 and D12
    CPtr<ID3D11Device5> d11Dev5;
    if (FAILED(d11Dev_->QueryInterface(IID_PPV_ARGS(&d11Dev5)))) {
        LOGW("IfrNetD3D12: ID3D11Device5 unavailable for shared fence");
        Shutdown();
        return false;
    }
    if (FAILED(d11Dev5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&d11Fence_)))) {
        Shutdown();
        return false;
    }
    HANDLE hFence = nullptr;
    if (FAILED(d11Fence_->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &hFence))) {
        Shutdown();
        return false;
    }
    const HRESULT hrOpen = d12Dev_->OpenSharedHandle(hFence, IID_PPV_ARGS(&d12Fence_));
    CloseHandle(hFence);
    if (FAILED(hrOpen)) {
        Shutdown();
        return false;
    }
    if (FAILED(d11Dev5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_PPV_ARGS(&upload11_)))) {
        Shutdown(); return false;
    }
    HANDLE uploadHandle = nullptr;
    if (FAILED(upload11_->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &uploadHandle))) {
        Shutdown(); return false;
    }
    const HRESULT opened = d12Dev_->OpenSharedHandle(uploadHandle, IID_PPV_ARGS(&upload12_));
    CloseHandle(uploadHandle);
    if (FAILED(opened)) { Shutdown(); return false; }
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent_) { Shutdown(); return false; }

    // 5. Runtime MoE buffers (sized for max of v7/v8 = 1658 float16_t4)
    alphaBuf_ = CreateGpuBuffer(d12Dev_.Get(), 8 * sizeof(float), D3D12_HEAP_TYPE_DEFAULT,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    activeMoeBuf_ = CreateGpuBuffer(d12Dev_.Get(), kMoeVec4V7 * 8, D3D12_HEAP_TYPE_DEFAULT,
                                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

    // 6. Timestamp query heap for non-blocking GPU profiling
    queue_->GetTimestampFrequency(&tsFreq_);
    D3D12_QUERY_HEAP_DESC qhd{};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = kRingSize * kTsPerSlot;
    d12Dev_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&tsHeap_));

    // XeOpt: only select the specialized kernels for the exact FSNW v10 layout.
    if (!LoadFsnwWeights(weightsPath)) {
        Shutdown();
        return false;
    }
    xeMask_ = 0;
    if (archId_ == 10) {
        xeMask_ = 1223u; // d4 + d8 + synth + d16 + d32 + R16 spread
        wchar_t value[32]{};
        const DWORD size = GetEnvironmentVariableW(L"FLOWSCALE_XEOPT", value, 32);
        if (size > 0 && size < 32) {
            wchar_t* end = nullptr;
            const auto mask = std::wcstoul(value, &end, 10);
            if (end != value && *end == 0 && mask <= 2047ul)
                xeMask_ = static_cast<uint32_t>(mask);
            else
                LOGW("XeOpt: ignoring invalid FLOWSCALE_XEOPT (expected 0..2047)");
        }
    }
    if (xeMask_ & 1024u) {
        D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
        support.Format = DXGI_FORMAT_R16_FLOAT;
        if (!(xeMask_ & 4u) || FAILED(d12Dev_->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
            !(support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) ||
            !(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)) {
            LOGW("XeOpt R16 disabled: requires synth bit 4 and R16_FLOAT sample/store");
            xeMask_ &= ~1024u;
        }
    }
    if (!CreateRootSigAndPsos(csoDir) || !Resize(outW, outH, flowScale)) {
        Shutdown();
        return false;
    }

    ready_ = true;
    if (archId_ == 10) LOGI("XeOpt v2 final active=%u (32=mid 64=d16 128=d32 256=s16 512=s32 1024=R16)",xeMask_);
    const char* archName = (archId_ == 13) ? "MotionVerify V1.3.2"
                         : (archId_ == 12) ? "FlowFastNet v5"
                         : (archId_ == 11) ? "FlowFastNet v4.6 Temporal"
                         : (archId_ == 10) ? "FlowFastNet v4.5"
                         : (archId_ == 9)  ? "FlowFastNet"
                         : (archId_ == 8)  ? "FlowIFRNetLite"
                                           : "FlowIFRNet";
    LOGI("IfrNetD3D12: Initialized %s (FSNW v%u, experts=%u, flow=%ux%u -> out=%ux%u)",
         archName, archId_, experts_, flowW_, flowH_, outW_, outH_);
    return true;
}

void IfrNetD3D12::Shutdown() {
    if (d12Dev_ && queue_ && d12Fence_) {
        WaitD3D12Idle();
    }
    if (ready_) LOGI("GPU Scheduling v1 deferred=%llu copied=%llu discarded=%llu",
        deferredCount_, resolvedCount_, deferredCount_-resolvedCount_);
    pendingDst_.Reset();
    deferredCount_ = resolvedCount_ = pendingFence_ = 0;
    lastReadA_ = lastReadB_ = d11OutDoneFence_ = fenceVal_ = 0;
    upload11_.Reset();
    upload12_.Reset();
    for (auto& s : ring_) {
        if (s.cbRingBuf && s.cbMapped) s.cbRingBuf->Unmap(0, nullptr);
        s = {};
    }
    ringIdx_ = 0;
    if (fenceEvent_) {
        CloseHandle(fenceEvent_);
        fenceEvent_ = nullptr;
    }
    for (auto& l : lvls_) l = {};
    for (auto& l : lvlsLow_) l = {};
    mvTmp0_.Reset();
    mvTmp1_.Reset();
    mvEmbLo_.Reset();
    mvEmbHi_.Reset();
    mvSelOut_.Reset();
    hasLowA_ = false;
    hasLowB_ = false;
    midFlowUsesMv_ = false;
    prevD32Flow_.Reset();
    hasPrevFlow_ = false;
    encTmpS1_.Reset();
    for (auto& t : encTmp_) t.Reset();
    for (auto& p : psos_) p.Reset();
    xeSpread_.Reset();
    submitInMs_ = submitOutMs_ = 0.;
    submitInCount_ = submitOutCount_ = 0;
    slotSumMs_ = slotMaxMs_ = 0.;
    slotCalls_ = slotSlow_ = 0;
    timings_ = {};
    lastProfileLogTick_ = 0;
    tsHeap_.Reset();
    activeMoeBuf_.Reset();
    alphaBuf_.Reset();
    layerOffsetsBuf_.Reset();
    weightsBuf_.Reset();
    d12SharedOut_.Reset();
    d12SharedB_.Reset();
    d12SharedA_.Reset();
    d11SharedOut_.Reset();
    d11SharedB_.Reset();
    d11SharedA_.Reset();
    d12Fence_.Reset();
    d11Fence_.Reset();
    rootSig_.Reset();
    cmd_.Reset();
    queue_.Reset();
    d12Dev_.Reset();
    d11Dev_ = nullptr;
    d11Ctx_ = nullptr;
    resStates_.clear();
    lastD12Fence_ = 0;
    ready_ = false;
    hasA_ = false;
    hasB_ = false;
    midFlowValid_ = false;
}

void IfrNetD3D12::PollTimestamps(FrameCtx& slot) {
    if (slot.tsKind == 0 || !slot.tsReadback || tsFreq_ == 0) return;
    if (d12Fence_ && d12Fence_->GetCompletedValue() < slot.fence) return;

    void* ptr = nullptr;
    D3D12_RANGE range{ 0, kTsPerSlot * sizeof(uint64_t) };
    if (FAILED(slot.tsReadback->Map(0, &range, &ptr)) || !ptr) {
        slot.tsKind = 0;
        slot.tsFlags = 0;
        return;
    }
    const auto* ts = static_cast<const uint64_t*>(ptr);
    const double scale = 1000.0 / static_cast<double>(tsFreq_);
    auto deltaMs = [&](uint32_t a, uint32_t b) -> float {
        return static_cast<float>((ts[b] >= ts[a] ? ts[b] - ts[a] : 0) * scale);
    };
    auto ema = [](float prev, float sample) -> float {
        if (!(sample >= 0.0f && sample < 500.0f)) return prev;
        return (prev <= 0.001f) ? sample : (prev * 0.85f + sample * 0.15f);
    };

    if (slot.tsKind == 1) {
        timings_.encMs = ema(timings_.encMs, deltaMs(0, 1));
        if (slot.tsFlags & 1u) {
            timings_.encS4Ms  = ema(timings_.encS4Ms,  deltaMs(6, 7));
            timings_.encS8Ms  = ema(timings_.encS8Ms,  deltaMs(8, 9));
            timings_.encS16Ms = ema(timings_.encS16Ms, deltaMs(10, 11));
        }
        if (slot.tsFlags & 2u) {
            timings_.encS32Ms = ema(timings_.encS32Ms, deltaMs(12, 13));
        }
    } else if (slot.tsKind == 2) {
        timings_.decMs  = ema(timings_.decMs,  deltaMs(2, 3));
        timings_.warpMs = ema(timings_.warpMs, deltaMs(4, 5));
        if (slot.tsFlags & 4u) {
            timings_.dec32Ms = ema(timings_.dec32Ms, deltaMs(14, 15));
        }
        if (slot.tsFlags & 8u) {
            timings_.dec16Ms = ema(timings_.dec16Ms, deltaMs(16, 17));
            timings_.dec8Ms  = ema(timings_.dec8Ms,  deltaMs(18, 19));
            timings_.dec4Ms  = ema(timings_.dec4Ms,  deltaMs(20, 21));
            timings_.synthMs = ema(timings_.synthMs, deltaMs(22, 23));
        }
    } else if (slot.tsKind == 3) {
        timings_.warpMs = ema(timings_.warpMs, deltaMs(4, 5));
    }
    timings_.totalMs = timings_.encMs + timings_.decMs + timings_.warpMs;

    const uint64_t nowTick = GetTickCount64();
    if (timings_.totalMs > 0.01f && (lastProfileLogTick_ == 0 || nowTick - lastProfileLogTick_ >= 5000u)) {
        lastProfileLogTick_ = nowTick;
        if (submitInCount_ || submitOutCount_) {
            LOGI("XeOpt interop CPU submit avg ms: in=%.3f n=%u out=%.3f n=%u",
                 submitInCount_ ? submitInMs_/submitInCount_ : 0., submitInCount_,
                 submitOutCount_ ? submitOutMs_/submitOutCount_ : 0., submitOutCount_);
            submitInMs_ = submitOutMs_ = 0.;
            submitInCount_ = submitOutCount_ = 0;
        }
        if (slotCalls_) {
            LOGI("XeOpt CPU allocator fence: calls=%u over0.5ms=%u avg=%.3f max=%.3f ms",
                 slotCalls_, slotSlow_, slotSumMs_/slotCalls_, slotMaxMs_);
            slotSumMs_ = slotMaxMs_ = 0.;
            slotCalls_ = slotSlow_ = 0;
        }
        LOGI("IfrNetD3D12 profile (ms): enc=%.2f[s4=%.2f s8=%.2f s16=%.2f s32=%.2f] dec=%.2f[d32=%.2f d16=%.2f d8=%.2f d4=%.2f syn=%.2f] warp=%.2f total=%.2f",
             timings_.encMs, timings_.encS4Ms, timings_.encS8Ms, timings_.encS16Ms, timings_.encS32Ms,
             timings_.decMs, timings_.dec32Ms, timings_.dec16Ms, timings_.dec8Ms, timings_.dec4Ms, timings_.synthMs,
             timings_.warpMs, timings_.totalMs);
    }

    D3D12_RANGE empty{ 0, 0 };
    slot.tsReadback->Unmap(0, &empty);
    slot.tsKind = 0;
    slot.tsFlags = 0;
}

bool IfrNetD3D12::CanSubmitPair(unsigned submissions) const {
    if (pendingDst_) return false;
    if (!ready_ || !schedule_ || archId_ != 10 || submissions > ringSize_) return true;
    const auto done = d12Fence_->GetCompletedValue();
    if (done == UINT64_MAX) throw std::runtime_error("D3D12 device removed during admission");
    return gpu::Available(ring_, ringSize_, ringIdx_, submissions, done);
}

bool IfrNetD3D12::AcquireSlot(FrameCtx** outSlot) {
    auto& slot = ring_[ringIdx_];
    const auto waitStart = std::chrono::steady_clock::now();
    if (!WaitD3D12Fence(slot.fence)) {
        return false;
    }
    ringIdx_ = (ringIdx_ + 1u) % ringSize_;
    const double waitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-waitStart).count();
    slotSumMs_ += waitMs;
    slotMaxMs_ = std::max(slotMaxMs_, waitMs);
    ++slotCalls_;
    if (waitMs > 0.5) ++slotSlow_;
    PollTimestamps(slot);
    *outSlot = &slot;
    return true;
}

void IfrNetD3D12::Transition(ID3D12Resource* res, uint32_t targetState) {
    if (!res) return;
    auto it = resStates_.find(res);
    const auto cur = (it != resStates_.end())
        ? static_cast<D3D12_RESOURCE_STATES>(it->second)
        : D3D12_RESOURCE_STATE_COMMON;
    const auto dst = static_cast<D3D12_RESOURCE_STATES>(targetState);
    if (cur == dst) {
        if (dst == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
            auto b = UavBarrier(res);
            cmd_->ResourceBarrier(1, &b);
        }
        return;
    }
    auto b = TransitionBarrier(res, cur, dst);
    cmd_->ResourceBarrier(1, &b);
    resStates_[res] = targetState;
}

void IfrNetD3D12::ResetHistory() {
    hasA_ = false;
    hasB_ = false;
    hasLowA_ = false;
    hasLowB_ = false;
    midFlowValid_ = false;
    midFlowUsesMv_ = false;
    hasPrevFlow_ = false;
    prevFlowPairSeq_ = 0;
}

void IfrNetD3D12::SetMotionVerify(bool enabled) {
    if (motionVerifyEnabled_ == enabled) return;
    motionVerifyEnabled_ = enabled;
    midFlowValid_ = false;
    midFlowUsesMv_ = false;
    if (enabled) {
        hasLowA_ = false;
        hasLowB_ = false;
    }
    LOGI("IfrNetD3D12: MotionVerify toggled %s (archId=%u)", enabled ? "ON" : "OFF", archId_);
}

bool IfrNetD3D12::WaitD3D12Fence(uint64_t target) {
    if (!target) return true;
    if (!d12Fence_ || !fenceEvent_) return false;
    const uint64_t start = GetTickCount64();
    for (;;) {
        const auto done = d12Fence_->GetCompletedValue();
        if (done == UINT64_MAX) return false;
        if (done >= target) return true;
        const auto elapsed = GetTickCount64()-start;
        if (elapsed >= 5000 || FAILED(d12Fence_->SetEventOnCompletion(target, fenceEvent_)) ||
            WaitForSingleObject(fenceEvent_, static_cast<DWORD>(5000-elapsed)) != WAIT_OBJECT_0) {
            LOGW("GPU Scheduling fence timeout/error target=%llu completed=%llu", target, done);
            return false;
        }
    }
}

bool IfrNetD3D12::WaitD3D12Idle() {
    if (!queue_ || !d12Fence_ || !fenceEvent_) return false;
    if (d11OutDoneFence_ && FAILED(queue_->Wait(upload12_.Get(), d11OutDoneFence_))) return false;
    ++fenceVal_;
    return SUCCEEDED(queue_->Signal(d12Fence_.Get(), fenceVal_)) && WaitD3D12Fence(fenceVal_);
}

bool IfrNetD3D12::LoadFsnwWeights(const std::wstring& path) {
    std::vector<uint8_t> raw;
    if (!ReadWholeFile(path, raw) || raw.size() < 152) {
        LOGW("IfrNetD3D12: Failed to read weights file");
        return false;
    }
    if (std::memcmp(raw.data(), "FSNW", 4) != 0) return false;

    uint32_t hdr[7]{};
    std::memcpy(hdr, raw.data() + 4, sizeof(hdr));
    const uint32_t version     = hdr[0];
    const uint32_t archId      = hdr[1];
    const uint32_t experts     = hdr[2];
    const uint32_t flags       = hdr[3];
    const uint32_t totalVec4s  = hdr[4];
    const uint32_t crcExpected = hdr[5];
    const uint32_t numLayers   = hdr[6];

    const bool validV7  = (version == 7  && archId == 7  && numLayers == kNumLayersV7);
    const bool validV8  = (version == 8  && archId == 8  && numLayers == kNumLayersV8);
    const bool validV9  = (version == 9  && archId == 9  && numLayers == kNumLayersV9);
    const bool validV10 = (version == 10 && archId == 10 && numLayers == kNumLayersV10);
    const bool validV11 = (version == 11 && archId == 11 && numLayers == kNumLayersV10);
    const bool validV12 = (version == 12 && archId == 12 && numLayers == kNumLayersV12 && experts == 1);
    const bool validV13 = (version == 13 && archId == 13 && numLayers == kNumLayersV13 && experts == 1);
    if ((!validV7 && !validV8 && !validV9 && !validV10 && !validV11 && !validV12 && !validV13) || experts < 1 || experts > kMaxExperts) {
        LOGW("IfrNetD3D12: Not a valid FSNW v7..v13 file (v=%u arch=%u layers=%u experts=%u)",
             version, archId, numLayers, experts);
        return false;
    }
    if ((flags & 1u) == 0u) {
        LOGW("IfrNetD3D12: FSNW v%u payload must be FP16 (flags bit 0 = 1)", version);
        return false;
    }

    const size_t tableOffset  = 32;
    const size_t tableBytes   = static_cast<size_t>(numLayers + 1) * sizeof(uint32_t);
    const size_t payloadOff   = tableOffset + tableBytes;
    const size_t payloadBytes = static_cast<size_t>(totalVec4s) * 8u; // 4 x float16 = 8 bytes
    if (raw.size() != payloadOff + payloadBytes) {
        LOGW("IfrNetD3D12: FSNW v%u size mismatch", version);
        return false;
    }
    const uint32_t crcActual = ComputeCrc32(raw.data() + payloadOff, payloadBytes);
    if (crcActual != crcExpected) {
        LOGW("IfrNetD3D12: FSNW v%u CRC32 mismatch (got 0x%08X expected 0x%08X)", version, crcActual, crcExpected);
        return false;
    }

    archId_ = archId;
    numLayers_ = numLayers;
    moeVec4s_ = UsesMoe() ? ((archId == 8) ? kMoeVec4V8 : kMoeVec4V7) : 0u;
    experts_ = experts;
    totalVec4s_ = totalVec4s;

    weightsBuf_ = CreateGpuBuffer(d12Dev_.Get(), payloadBytes, D3D12_HEAP_TYPE_DEFAULT,
                                  D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    layerOffsetsBuf_ = CreateGpuBuffer(d12Dev_.Get(), tableBytes, D3D12_HEAP_TYPE_DEFAULT,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    auto upW = CreateGpuBuffer(d12Dev_.Get(), payloadBytes, D3D12_HEAP_TYPE_UPLOAD,
                               D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto upO = CreateGpuBuffer(d12Dev_.Get(), tableBytes, D3D12_HEAP_TYPE_UPLOAD,
                               D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!weightsBuf_ || !layerOffsetsBuf_ || !upW || !upO) return false;

    void* p = nullptr;
    upW->Map(0, nullptr, &p);
    std::memcpy(p, raw.data() + payloadOff, payloadBytes);
    upW->Unmap(0, nullptr);

    upO->Map(0, nullptr, &p);
    std::memcpy(p, raw.data() + tableOffset, tableBytes);
    upO->Unmap(0, nullptr);

    auto& initSlot = ring_[0];
    initSlot.alloc->Reset();
    cmd_->Reset(initSlot.alloc.Get(), nullptr);
    cmd_->CopyBufferRegion(weightsBuf_.Get(), 0, upW.Get(), 0, payloadBytes);
    cmd_->CopyBufferRegion(layerOffsetsBuf_.Get(), 0, upO.Get(), 0, tableBytes);
    D3D12_RESOURCE_BARRIER bars[2] = {
        TransitionBarrier(weightsBuf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        TransitionBarrier(layerOffsetsBuf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
    };
    cmd_->ResourceBarrier(2, bars);
    cmd_->Close();
    ID3D12CommandList* lists[] = { cmd_.Get() };
    queue_->ExecuteCommandLists(1, lists);
    return WaitD3D12Idle();
}

bool IfrNetD3D12::CreateRootSigAndPsos(const std::wstring& csoDir) {
    rootSig_ = BuildComputeRootSig(d12Dev_.Get());
    if (!rootSig_) return false;

    static const wchar_t* kCsoNames[PSO_COUNT] = {
        L"CS_EncS1_Conv3x3S2.cso",
        L"CS_EncS1_DwPw.cso",
        L"CS_EncConv3x3.cso",
        L"CS_FastEnc_Conv4x4S4.cso",
        L"CS_FastEnc_Conv6x6S4.cso",
        L"CS_MotionVerify_Enc.cso",
        L"CS_MotionVerify_Dw1.cso",
        L"CS_MotionVerify_Dw2Pw.cso",
        L"CS_MotionVerify_Select.cso",
        L"CS_MotionVerify_Warp.cso",
        L"CS_FrameRouter.cso",
        L"CS_BlendCondConvWeights.cso",
        L"CS_BuildInputD32.cso",
        L"CS_BuildInputD32Temp.cso",
        L"CS_BuildInputLevel.cso",
        L"CS_IFRDec_InProj.cso",
        L"CS_IFRDec_DwMoe.cso",
        L"CS_IFRDec_Dw2Pw2Res.cso",
        L"CS_IFRDec_Out.cso",
        L"CS_FastDec16_In.cso",
        L"CS_FastDecLvl_In.cso",
        L"CS_FastDec_DwPwOut.cso",
        L"CS_PostWarpSynthLite.cso",
        L"CS_ConvexUpsampleAndWarp.cso",
        L"CS_BilateralUpsampleAndWarp.cso",
        L"CS_XeD4In.cso", L"CS_XeD4Out.cso",
        L"CS_XeD8In.cso", L"CS_XeD8Out.cso",
        L"CS_XeSynth.cso", L"CS_XeWarp.cso", L"CS_XeS8.cso",
        L"CS_XeD16Build.cso",
        L"CS_XeD16Proj.cso",
        L"CS_XeD16Out.cso",
        L"CS_XeD32Build.cso",
        L"CS_XeD32Proj.cso",
        L"CS_XeD32Out.cso",
        L"CS_XeCoarseDW.cso",
        L"CS_XeS16.cso",
        L"CS_XeS32.cso",
        L"CS_XePack16.cso",
        L"CS_XeMidWarp.cso",
        L"CS_XeMidEarly.cso",
        L"CS_XeR16FullWarp.cso",
        L"CS_XeR16FullEarly.cso",
        L"CS_XeR16MidWarp.cso",
        L"CS_XeR16MidEarly.cso",
    };

    auto isRequired = [&](uint32_t id) -> bool {
        if (id >= PSO_XE_D4_IN) return false;
        if (archId_ == 13) {
            return id == PSO_ENC_FAST_CONV6X6S4 || id == PSO_ENC_CONV3X3 ||
                   id == PSO_BUILD_D32 || id == PSO_BUILD_LVL ||
                   id == PSO_DEC_INPROJ || id == PSO_FAST_DECLVL_IN ||
                   id == PSO_FAST_DEC_DWPWOUT || id == PSO_DEC_OUT ||
                   id == PSO_SYNTH_LITE || id == PSO_BILATERAL_WARP ||
                   id == PSO_MV_ENC || id == PSO_MV_DW1 || id == PSO_MV_DW2PW ||
                   id == PSO_MV_SELECT || id == PSO_MV_WARP;
        }
        if (archId_ == 12) {
            return id == PSO_ENC_FAST_CONV6X6S4 || id == PSO_ENC_CONV3X3 ||
                   id == PSO_BUILD_D32 || id == PSO_BUILD_LVL ||
                   id == PSO_DEC_INPROJ || id == PSO_FAST_DECLVL_IN ||
                   id == PSO_FAST_DEC_DWPWOUT || id == PSO_DEC_OUT ||
                   id == PSO_SYNTH_LITE || id == PSO_BILATERAL_WARP;
        }
        if (archId_ == 11) {
            return id == PSO_ENC_FAST_CONV4X4S4 || id == PSO_ENC_CONV3X3 ||
                   id == PSO_BUILD_D32_TEMP || id == PSO_BUILD_LVL ||
                   id == PSO_DEC_INPROJ || id == PSO_FAST_DECLVL_IN ||
                   id == PSO_FAST_DEC_DWPWOUT || id == PSO_DEC_OUT ||
                   id == PSO_SYNTH_LITE || id == PSO_BILATERAL_WARP;
        }
        if (archId_ == 10) {
            return id == PSO_ENC_FAST_CONV4X4S4 || id == PSO_ENC_CONV3X3 ||
                   id == PSO_BUILD_D32 || id == PSO_BUILD_LVL ||
                   id == PSO_DEC_INPROJ || id == PSO_FAST_DECLVL_IN ||
                   id == PSO_FAST_DEC_DWPWOUT || id == PSO_DEC_OUT ||
                   id == PSO_SYNTH_LITE || id == PSO_BILATERAL_WARP;
        }
        if (archId_ == 9) {
            return id == PSO_ENC_FAST_CONV4X4S4 || id == PSO_ENC_CONV3X3 ||
                   id == PSO_FAST_DEC16_IN || id == PSO_FAST_DECLVL_IN ||
                   id == PSO_FAST_DEC_DWPWOUT || id == PSO_DEC_OUT ||
                   id == PSO_SYNTH_LITE || id == PSO_BILATERAL_WARP;
        }
        if (archId_ == 8) {
            return id != PSO_ENC_S1_DWPW && id != PSO_ENC_FAST_CONV4X4S4 &&
                   id != PSO_ENC_FAST_CONV6X6S4 &&
                   id != PSO_MV_ENC && id != PSO_MV_DW1 && id != PSO_MV_DW2PW &&
                   id != PSO_MV_SELECT && id != PSO_MV_WARP &&
                   id != PSO_DEC_DW2_PW2_RES && id != PSO_FAST_DEC16_IN &&
                   id != PSO_FAST_DECLVL_IN && id != PSO_FAST_DEC_DWPWOUT &&
                   id != PSO_CONVEX_WARP && id != PSO_BUILD_D32_TEMP;
        }
        return id != PSO_ENC_FAST_CONV4X4S4 && id != PSO_ENC_FAST_CONV6X6S4 &&
               id != PSO_MV_ENC && id != PSO_MV_DW1 && id != PSO_MV_DW2PW &&
               id != PSO_MV_SELECT && id != PSO_MV_WARP &&
               id != PSO_FAST_DEC16_IN &&
               id != PSO_FAST_DECLVL_IN && id != PSO_FAST_DEC_DWPWOUT &&
               id != PSO_SYNTH_LITE && id != PSO_BILATERAL_WARP && id != PSO_BUILD_D32_TEMP;
    };

    constexpr uint32_t xeBits[] = {1u,1u,2u,2u,4u,8u,16u,
        64u,64u,64u,128u,128u,128u,192u,256u,512u,1024u,32u,32u,1024u,1024u,1024u,1024u};
    static_assert(sizeof(xeBits)/sizeof(xeBits[0]) == PSO_COUNT - PSO_XE_D4_IN);
    const uint32_t requested = xeMask_;
    for (uint32_t i = 0; i < PSO_COUNT; ++i) {
        const uint32_t bit = i >= PSO_XE_D4_IN ? xeBits[i - PSO_XE_D4_IN] : 0u;
        if (bit && !(xeMask_ & bit)) continue;
        std::vector<uint8_t> bytecode;
        const std::wstring full = csoDir + L"\\" + kCsoNames[i];
        if (!ReadWholeFile(full, bytecode)) {
            if (bit) {
                LOGW("XeOpt: unavailable %ls, using original v10 kernel for bit %u", kCsoNames[i], bit);
                xeMask_ &= ~bit;
                continue;
            }
            if (isRequired(i)) {
                LOGW("IfrNetD3D12: Missing precompiled cs_6_2 shader: %ls", full.c_str());
                return false;
            }
            continue;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = rootSig_.Get();
        pd.CS.pShaderBytecode = bytecode.data();
        pd.CS.BytecodeLength = bytecode.size();
        if (FAILED(d12Dev_->CreateComputePipelineState(&pd, IID_PPV_ARGS(&psos_[i])))) {
            if (bit) {
                LOGW("XeOpt: unavailable %ls, using original v10 kernel for bit %u", kCsoNames[i], bit);
                xeMask_ &= ~bit;
                continue;
            }
            if (isRequired(i)) {
                LOGW("IfrNetD3D12: CreateComputePipelineState failed for %ls", kCsoNames[i]);
                return false;
            }
        }
    }
    if (!(xeMask_ & 4u)) xeMask_ &= ~1024u;
    if (archId_ == 10) {
        LOGI("XeOpt v10: requested=%u active=%u (d4=1 d8=2 synth=4 warp=8 s8=16 mid=32 d16=64 d32=128 s16=256 s32=512 r16=1024)", requested, xeMask_);
    }
    return true;
}

bool IfrNetD3D12::CreateSharedInterop(uint32_t outW, uint32_t outH) {
    lastReadA_ = lastReadB_ = d11OutDoneFence_ = 0;
    d12SharedA_.Reset(); d12SharedB_.Reset(); d12SharedOut_.Reset();
    d11SharedA_.Reset(); d11SharedB_.Reset(); d11SharedOut_.Reset();

    auto makePair = [&](DXGI_FORMAT fmt, bool uav, CPtr<ID3D11Texture2D>& d11Tex, CPtr<ID3D12Resource>& d12Res) -> bool {
        D3D11_TEXTURE2D_DESC td{};
        td.Width = outW;
        td.Height = outH;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = fmt;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0u);
        td.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
        if (FAILED(d11Dev_->CreateTexture2D(&td, nullptr, &d11Tex))) return false;
        CPtr<IDXGIResource1> dxgiRes;
        if (FAILED(d11Tex->QueryInterface(IID_PPV_ARGS(&dxgiRes)))) return false;
        HANDLE h = nullptr;
        if (FAILED(dxgiRes->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &h))) return false;
        const HRESULT hr = d12Dev_->OpenSharedHandle(h, IID_PPV_ARGS(&d12Res));
        CloseHandle(h);
        return SUCCEEDED(hr);
    };

    const auto inFmt  = static_cast<DXGI_FORMAT>(inFormat_);
    const auto outFmt = static_cast<DXGI_FORMAT>(outFormat_);
    const bool ok = makePair(inFmt,  false, d11SharedA_, d12SharedA_) &&
                    makePair(inFmt,  false, d11SharedB_, d12SharedB_) &&
                    makePair(outFmt, true,  d11SharedOut_, d12SharedOut_);
    if (!ok) {
        LOGW("IfrNetD3D12: CreateSharedInterop failed (inFmt=%u outFmt=%u)", inFormat_, outFormat_);
    }
    return ok;
}

bool IfrNetD3D12::CreatePyramidResources(uint32_t flowW, uint32_t flowH) {
    xeSpread_.Reset();
    encTmpS1_.Reset();
    for (auto& t : encTmp_) t.Reset();

    prevD32Flow_.Reset();
    hasPrevFlow_ = false;
    for (auto& l : lvlsLow_) l = {};
    mvTmp0_.Reset(); mvTmp1_.Reset(); mvEmbLo_.Reset(); mvEmbHi_.Reset(); mvSelOut_.Reset();
    hasLowA_ = false; hasLowB_ = false; midFlowUsesMv_ = false;
    if (archId_ == 10 || archId_ == 11 || archId_ == 12 || archId_ == 13) {
        // FSNW v10/v11 (FlowFastNet v4.5 / v4.6 Temporal): 4 active levels [1]=1/4..[4]=1/32 (zero encTmp)
        static constexpr uint32_t kFeatCh[5] = { 0, 24, 32, 40, 40 };
        static constexpr uint32_t kMidCh[5]  = { 0, 24, 32, 32, 32 };
        static constexpr uint32_t kOutCh[5]  = { 0, 21, 21, 21, 21 };

        auto allocFastPyramid = [&](std::array<LevelRes, 5>& dst, uint32_t fw, uint32_t fh, bool isPrimary) -> bool {
            uint32_t w = fw, h = fh;
            for (int i = 0; i < 5; ++i) {
                w = std::max<uint32_t>(1u, w / 2u);
                h = std::max<uint32_t>(1u, h / 2u);
                auto& L = dst[i];
                L = {};
                L.w = w;
                L.h = h;
                if (i == 0) continue;
                L.featA  = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
                L.featB  = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
                L.decH   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
                L.decOut = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kOutCh[i], 4));
                if (!L.featA || !L.featB || !L.decH || !L.decOut) return false;
                if (i == 4) {
                    const uint32_t d32InSl = (archId_ == 11) ? 31u : 30u;
                    L.decIn = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, d32InSl);
                    L.decHR = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
                    if (!L.decIn || !L.decHR) return false;
                    if (isPrimary && archId_ == 11) {
                        prevD32Flow_ = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 1u);
                        if (!prevD32Flow_) return false;
                    }
                } else if (i == 3) {
                    L.decIn   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 28u);
                    L.decHR   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
                    L.priorUp = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 2u);
                    if (!L.decIn || !L.decHR || !L.priorUp) return false;
                } else {
                    L.priorUp = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 2u);
                    if (!L.priorUp) return false;
                }
                if (i == 1 && isPrimary) {
                    if (xeMask_ & 1024u) {
                        xeSpread_ = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 1u, DXGI_FORMAT_R16_FLOAT);
                        if (!xeSpread_) {
                            xeMask_ &= ~1024u;
                            LOGW("XeOpt R16 allocation failed; restoring packed layout, active=%u",xeMask_);
                        }
                    }
                    L.decIn = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, xeSpread_ ? 2u : 3u);
                    if (!L.decIn) return false;
                }
            }
            return true;
        };
        if (!allocFastPyramid(lvls_, flowW, flowH, true)) return false;
        if (archId_ == 13) {
            lowW_ = AlignUp32(static_cast<uint32_t>(std::round(outW_ * 0.5f)));
            lowH_ = AlignUp32(static_cast<uint32_t>(std::round(outH_ * 0.5f)));
            mvW_  = (outW_ + 3u) / 4u;
            mvH_  = (outH_ + 3u) / 4u;
            if (!allocFastPyramid(lvlsLow_, lowW_, lowH_, false)) return false;
            mvTmp0_   = CreateTex2DArrayFP16(d12Dev_.Get(), mvW_, mvH_, 4u);
            mvTmp1_   = CreateTex2DArrayFP16(d12Dev_.Get(), mvW_, mvH_, 4u);
            mvEmbLo_  = CreateTex2DArrayFP16(d12Dev_.Get(), mvW_, mvH_, 4u);
            mvEmbHi_  = CreateTex2DArrayFP16(d12Dev_.Get(), mvW_, mvH_, 4u);
            mvSelOut_ = CreateTex2DArrayFP16(d12Dev_.Get(), mvW_, mvH_, 2u);
            if (!mvTmp0_ || !mvTmp1_ || !mvEmbLo_ || !mvEmbHi_ || !mvSelOut_) return false;
        }
        return true;
    }

    if (archId_ == 9) {
        // FSNW v9 (FlowFastNet): 3 active levels [1]=1/4, [2]=1/8, [3]=1/16 (zero encTmp, zero d32)
        static constexpr uint32_t kFeatCh[5]  = { 0, 24, 32, 40, 0 };
        static constexpr uint32_t kMidCh[5]   = { 0, 24, 32, 32, 0 };
        static constexpr uint32_t kOutCh[5]   = { 0, 21, 21, 21, 0 };

        uint32_t w = flowW, h = flowH;
        for (int i = 0; i < 5; ++i) {
            w = std::max<uint32_t>(1u, w / 2u);
            h = std::max<uint32_t>(1u, h / 2u);
            auto& L = lvls_[i];
            L = {};
            L.w = w;
            L.h = h;
            if (i == 0 || i == 4) continue;
            L.featA  = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
            L.featB  = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
            L.decH   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
            L.decOut = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kOutCh[i], 4));
            if (!L.featA || !L.featB || !L.decH || !L.decOut) return false;
            if (i == 3) {
                L.decHR = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
                if (!L.decHR) return false;
            } else {
                L.priorUp = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 2u);
                if (!L.priorUp) return false;
            }
            if (i == 1) {
                // Reused for 3-slice packed_4 output of CS_PostWarpSynthLite
                L.decIn = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 3u);
                if (!L.decIn) return false;
            }
        }
        return true;
    }

    if (archId_ == 8) {
        // FSNW v8 (FlowIFRNetLite): 4 levels [1]=1/4, [2]=1/8, [3]=1/16, [4]=1/32
        static constexpr uint32_t kFeatCh[5]  = { 0, 24, 32, 40, 40 };
        static constexpr uint32_t kInCh[5]    = { 0, 70, 94, 119, 117 };
        static constexpr uint32_t kMidCh[5]   = { 0, 20, 24, 32, 40 };
        static constexpr uint32_t kOutCh[5]   = { 0, 21, 21, 29, 29 };
        static constexpr uint32_t kPriorSl[5] = { 0, 2,  2,  2,  1  };

        uint32_t w = flowW, h = flowH;
        for (int i = 0; i < 5; ++i) {
            w = std::max<uint32_t>(1u, w / 2u);
            h = std::max<uint32_t>(1u, h / 2u);
            auto& L = lvls_[i];
            L = {};
            L.w = w;
            L.h = h;
            if (i == 0) {
                encTmpS1_ = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 4);
                if (!encTmpS1_) return false;
                continue;
            }
            L.featA   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
            L.featB   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
            L.decIn   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kInCh[i], 4));
            L.decH    = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
            L.decHR   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
            L.decOut  = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kOutCh[i], 4));
            L.priorUp = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, kPriorSl[i]);
            if (!L.featA || !L.featB || !L.decIn || !L.decH || !L.decHR || !L.decOut || !L.priorUp) {
                return false;
            }
            if (i >= 2) {
                encTmp_[i - 1] = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
                if (!encTmp_[i - 1]) return false;
            }
        }
        return true;
    }

    // FSNW v7 (FlowIFRNet): 5 levels [0]=1/2, [1]=1/4, [2]=1/8, [3]=1/16, [4]=1/32
    static constexpr uint32_t kFeatCh[5]  = { 16, 24, 32, 48, 48 };
    static constexpr uint32_t kInCh[5]    = { 54, 78, 102, 143, 133 };
    static constexpr uint32_t kMidCh[5]   = { 16, 24, 32, 48, 48 };
    static constexpr uint32_t kOutCh[5]   = { 8,  21, 29, 37, 37 };
    static constexpr uint32_t kPriorSl[5] = { 9,  2,  2,  2,  1  };

    uint32_t w = flowW, h = flowH;
    for (int i = 0; i < 5; ++i) {
        w = std::max<uint32_t>(1u, w / 2u);
        h = std::max<uint32_t>(1u, h / 2u);
        auto& L = lvls_[i];
        L = {};
        L.w = w;
        L.h = h;
        L.featA   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
        L.featB   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
        L.decIn   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kInCh[i], 4));
        L.decH    = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
        L.decR1   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
        L.decHR   = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kMidCh[i], 4));
        L.decOut  = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kOutCh[i], 4));
        L.priorUp = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, kPriorSl[i]);
        if (!L.featA || !L.featB || !L.decIn || !L.decH || !L.decR1 || !L.decHR || !L.decOut || !L.priorUp) {
            return false;
        }
        if (i == 0) {
            encTmpS1_ = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, 4);
        } else {
            encTmp_[i - 1] = CreateTex2DArrayFP16(d12Dev_.Get(), w, h, DivCeil(kFeatCh[i], 4));
        }
    }
    return encTmpS1_ != nullptr;
}

bool IfrNetD3D12::Resize(uint32_t outW, uint32_t outH, float flowScale) {
    if (pendingDst_ || !WaitD3D12Idle()) return false;
    outW_ = outW;
    outH_ = outH;
    flowScale_ = std::clamp(flowScale, 0.25f, 1.0f);
    flowW_ = AlignUp32(static_cast<uint32_t>(std::round(outW * flowScale_)));
    flowH_ = AlignUp32(static_cast<uint32_t>(std::round(outH * flowScale_)));
    resStates_.clear();
    hasA_ = false;
    hasB_ = false;
    midFlowValid_ = false;
    return CreateSharedInterop(outW_, outH_) && CreatePyramidResources(flowW_, flowH_);
}

bool IfrNetD3D12::OnNewRealFrame(ID3D11Texture2D* realFrameRgba) {
    if (!ready_ || !realFrameRgba || pendingDst_) return false;

    // 1. Rotate cached A <-> B feature pyramids & shared RGB textures
    if (hasB_) {
        std::swap(d11SharedA_, d11SharedB_);
        std::swap(d12SharedA_, d12SharedB_);
        std::swap(lastReadA_, lastReadB_);
        const int startLvl = (archId_ >= 8) ? 1 : 0;
        const int endLvl   = (archId_ == 9) ? 4 : 5;
        for (int i = startLvl; i < endLvl; ++i) {
            std::swap(lvls_[i].featA, lvls_[i].featB);
        }
        if (archId_ == 13 && hasLowB_) {
            for (int i = 1; i < 5; ++i) {
                std::swap(lvlsLow_[i].featA, lvlsLow_[i].featB);
            }
            hasLowA_ = true;
        }
        hasA_ = true;
        ++realPairSeq_;
    }

    D3D11_TEXTURE2D_DESC srcDesc{};
    realFrameRgba->GetDesc(&srcDesc);
    if (static_cast<uint32_t>(srcDesc.Format) != inFormat_) {
        if (!WaitD3D12Idle()) return false;
        inFormat_ = static_cast<uint32_t>(srcDesc.Format);
        resStates_.clear();
        d11OutDoneFence_ = 0;
        ResetHistory();
        if (!CreateSharedInterop(outW_, outH_)) return false;
    }

    midFlowValid_ = false;
    FrameCtx* slotPtr = nullptr;
    if (!AcquireSlot(&slotPtr)) {
        ResetHistory();
        return false;
    }
    auto& slot = *slotPtr;
    const uint32_t tsBase = static_cast<uint32_t>(&slot - ring_.data()) * kTsPerSlot;

    resStates_[d12SharedB_.Get()] = D3D12_RESOURCE_STATE_COMMON;
    // 2. Copy newly captured real frame into d11SharedB_ and signal D3D11 fence -> D3D12 queue
    const auto inStart = std::chrono::steady_clock::now();
    CPtr<ID3D11DeviceContext4> d11Ctx4;
    if (FAILED(d11Ctx_->QueryInterface(IID_PPV_ARGS(&d11Ctx4)))) return false;
    // A skipped warp leaves no D11 output wait to protect input reuse.
    if (lastReadB_ && d12Fence_->GetCompletedValue() < lastReadB_ &&
        FAILED(d11Ctx4->Wait(d11Fence_.Get(), lastReadB_))) return false;
    d11Ctx_->CopyResource(d11SharedB_.Get(), realFrameRgba);
    ++fenceVal_;
    HRESULT hrSync = d11Ctx4->Signal(upload11_.Get(), fenceVal_);
    if (FAILED(hrSync)) {
        LOGW("IfrNetD3D12: OnNewRealFrame d11 Signal failed (hr=0x%08X, removed=0x%08X)",
             static_cast<unsigned>(hrSync), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
        ResetHistory();
        return false;
    }
    d11Ctx_->Flush(); // CRITICAL: submit D3D11 fence signal immediately so D3D12 never deadlocks in menus/pauses
    hrSync = queue_->Wait(upload12_.Get(), fenceVal_);
    if (FAILED(hrSync)) {
        LOGW("IfrNetD3D12: OnNewRealFrame queue->Wait failed (hr=0x%08X, removed=0x%08X)",
             static_cast<unsigned>(hrSync), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
        ResetHistory();
        return false;
    }

    submitInMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-inStart).count();
    ++submitInCount_;
    // This later D11 signal also covers any previous output copy.
    d11OutDoneFence_ = 0;
    // 3. Record PyramidEncoder on frame B + FrameRouter + CondConv blend (if hasA_)
    if (FAILED(slot.alloc->Reset()) || FAILED(cmd_->Reset(slot.alloc.Get(), nullptr))) {
        LOGW("IfrNetD3D12: OnNewRealFrame alloc/cmd Reset failed");
        return false;
    }
    if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 0);
    ID3D12DescriptorHeap* heaps[] = { slot.srvUavHeap.Get() };
    cmd_->SetDescriptorHeaps(1, heaps);
    cmd_->SetComputeRootSignature(rootSig_.Get());

    uint32_t cbSlot = 0;
    uint32_t descCursor = 0;
    auto pushCb = [&](const void* data, size_t bytes) -> D3D12_GPU_VIRTUAL_ADDRESS {
        const uint32_t off = (cbSlot++) * kCbAlign;
        std::memcpy(slot.cbMapped + off, data, bytes);
        return slot.cbRingBuf->GetGPUVirtualAddress() + off;
    };

    auto bindSrvBuf = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* buf, uint32_t numElems, uint32_t stride) {
        if (buf == activeMoeBuf_.Get()) Transition(buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = numElems;
        d.Buffer.StructureByteStride = stride;
        d12Dev_->CreateShaderResourceView(buf, &d, h);
    };
    auto bindSrvTex2D = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex) {
        Transition(tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = static_cast<DXGI_FORMAT>(inFormat_);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1;
        d12Dev_->CreateShaderResourceView(tex, &d, h);
    };
    auto bindSrvArr = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex, uint32_t slices) {
        Transition(tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2DArray.MipLevels = 1;
        d.Texture2DArray.ArraySize = slices;
        d12Dev_->CreateShaderResourceView(tex, &d, h);
    };
    auto bindUavArr = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex, uint32_t slices) {
        Transition(tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        d.Texture2DArray.ArraySize = slices;
        d12Dev_->CreateUnorderedAccessView(tex, nullptr, &d, h);
    };
    auto bindUavBuf = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* buf, uint32_t numElems, uint32_t stride) {
        Transition(buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        d.Buffer.NumElements = numElems;
        d.Buffer.StructureByteStride = stride;
        d12Dev_->CreateUnorderedAccessView(buf, nullptr, &d, h);
    };
    auto setTables = [&](uint32_t srvBase, uint32_t uavBase) {
        D3D12_GPU_DESCRIPTOR_HANDLE g = slot.srvUavHeap->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE gs = g; gs.ptr += static_cast<UINT64>(srvBase) * descSize_;
        D3D12_GPU_DESCRIPTOR_HANDLE gu = g; gu.ptr += static_cast<UINT64>(uavBase) * descSize_;
        cmd_->SetComputeRootDescriptorTable(1, gs);
        cmd_->SetComputeRootDescriptorTable(2, gu);
    };

    const uint32_t numOffsetElems = numLayers_ + 1u;

    if (IsFastNet()) {
        const PsoId stemPso = (archId_ == 12 || archId_ == 13) ? PSO_ENC_FAST_CONV6X6S4 : PSO_ENC_FAST_CONV4X4S4;
        auto runFastEncoder = [&](const std::array<LevelRes, 5>& pyr, uint32_t srcW, uint32_t srcH, bool recordTs) {
            // 0: RGB -> pyr[1].featB (1/4 res, 24ch, Conv4x4 or Conv6x6 s4)
            {
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 6);
                EncCb cb{ { srcW, srcH }, { pyr[1].w, pyr[1].h }, 1, 6, 24, 0, 0, 4, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvTex2D(sb, 2, d12SharedB_.Get());
                bindUavArr(ub, 0, pyr[1].featB.Get(), 6);
                cmd_->SetPipelineState(psos_[stemPso].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(pyr[1].w, 8), DivCeil(pyr[1].h, 8), 1);
                auto bar = UavBarrier(pyr[1].featB.Get());
                cmd_->ResourceBarrier(1, &bar);
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 7);
            }
            // 1: pyr[1].featB (1/4, 24ch) -> pyr[2].featB (1/8, 32ch, Conv3x3 s2)
            {
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 8);
                EncCb cb{ { pyr[1].w, pyr[1].h }, { pyr[2].w, pyr[2].h }, 6, 8, 32, 1, 0, 2, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, pyr[1].featB.Get(), 6);
                bindUavArr(ub, 0, pyr[2].featB.Get(), 8);
                cmd_->SetPipelineState(psos_[(xeMask_ & 16u) ? PSO_XE_S8 : PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(pyr[2].w, 8), DivCeil(pyr[2].h, 8), 1);
                auto bar = UavBarrier(pyr[2].featB.Get());
                cmd_->ResourceBarrier(1, &bar);
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 9);
            }
            // 2: pyr[2].featB (1/8, 32ch) -> pyr[3].featB (1/16, 40ch, Conv3x3 s2)
            {
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 10);
                EncCb cb{ { pyr[2].w, pyr[2].h }, { pyr[3].w, pyr[3].h }, 8, 10, 40, 2, 0, 2, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, pyr[2].featB.Get(), 8);
                bindUavArr(ub, 0, pyr[3].featB.Get(), 10);
                cmd_->SetPipelineState(psos_[(xeMask_ & 256u) ? PSO_XE_S16 : PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(pyr[3].w, 8), DivCeil(pyr[3].h, 8), 1);
                auto bar = UavBarrier(pyr[3].featB.Get());
                cmd_->ResourceBarrier(1, &bar);
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 11);
            }
            // 3 (v10..v13): pyr[3].featB (1/16, 40ch) -> pyr[4].featB (1/32, 40ch, Conv3x3 s2)
            if (archId_ >= 10) {
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 12);
                EncCb cb{ { pyr[3].w, pyr[3].h }, { pyr[4].w, pyr[4].h }, 10, 10, 40, 3, 0, 2, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, pyr[3].featB.Get(), 10);
                bindUavArr(ub, 0, pyr[4].featB.Get(), 10);
                cmd_->SetPipelineState(psos_[(xeMask_ & 512u) ? PSO_XE_S32 : PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(pyr[4].w, 8), DivCeil(pyr[4].h, 8), 1);
                auto bar = UavBarrier(pyr[4].featB.Get());
                cmd_->ResourceBarrier(1, &bar);
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 13);
            }
        };
        runFastEncoder(lvls_, flowW_, flowH_, true);
        if (archId_ == 13 && motionVerifyEnabled_) {
            runFastEncoder(lvlsLow_, lowW_, lowH_, false);
            hasLowB_ = true;
        } else {
            hasLowA_ = false;
            hasLowB_ = false;
        }
    } else {
    // s1.0: RGB -> encTmpS1_ (16ch at 1/2 res) — identical for both v7 and v8
    {
        EncCb cb{ { flowW_, flowH_ }, { lvls_[0].w, lvls_[0].h }, 1, 4, 16, 0, 0, 2, { 0, 0 } };
        const uint32_t sb = descCursor; descCursor += 8;
        const uint32_t ub = descCursor; descCursor += 2;
        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
        bindSrvTex2D(sb, 2, d12SharedB_.Get());
        bindUavArr(ub, 0, encTmpS1_.Get(), 4);
        cmd_->SetPipelineState(psos_[PSO_ENC_S1_CONV].Get());
        cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
        setTables(sb, ub);
        cmd_->Dispatch(DivCeil(lvls_[0].w, 8), DivCeil(lvls_[0].h, 8), 1);
        auto bar = UavBarrier(encTmpS1_.Get());
        cmd_->ResourceBarrier(1, &bar);
    }

    if (archId_ == 8) {
        // v8 s1.2: encTmpS1_ (1/2 res, 16ch) -> lvls_[1].featB (1/4 res, 24ch), Conv3x3 stride=2
        {
            EncCb cb{ { lvls_[0].w, lvls_[0].h }, { lvls_[1].w, lvls_[1].h }, 4, 6, 24, 1, 0, 2, { 0, 0 } };
            const uint32_t sb = descCursor; descCursor += 8;
            const uint32_t ub = descCursor; descCursor += 2;
            bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
            bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
            bindSrvArr(sb, 3, encTmpS1_.Get(), 4);
            bindUavArr(ub, 0, lvls_[1].featB.Get(), 6);
            cmd_->SetPipelineState(psos_[PSO_ENC_CONV3X3].Get());
            cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
            setTables(sb, ub);
            cmd_->Dispatch(DivCeil(lvls_[1].w, 8), DivCeil(lvls_[1].h, 8), 1);
            auto bar = UavBarrier(lvls_[1].featB.Get());
            cmd_->ResourceBarrier(1, &bar);
        }

        // v8 s2..s4: [2]=1/8 (32ch), [3]=1/16 (40ch), [4]=1/32 (40ch)
        static constexpr uint32_t kEncChV8[5] = { 16, 24, 32, 40, 40 };
        static constexpr uint32_t kEncLayerV8[3][2] = { { 2, 3 }, { 4, 5 }, { 6, 7 } };
        for (int i = 2; i < 5; ++i) {
            const uint32_t inSl = kEncChV8[i - 1] / 4u;
            const uint32_t outSl = kEncChV8[i] / 4u;
            // Stride-2 conv
            {
                EncCb cb{ { lvls_[i - 1].w, lvls_[i - 1].h }, { lvls_[i].w, lvls_[i].h },
                          inSl, outSl, kEncChV8[i], kEncLayerV8[i - 2][0], 0, 2, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, lvls_[i - 1].featB.Get(), inSl);
                bindUavArr(ub, 0, encTmp_[i - 1].Get(), outSl);
                cmd_->SetPipelineState(psos_[PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(lvls_[i].w, 8), DivCeil(lvls_[i].h, 8), 1);
                auto bar = UavBarrier(encTmp_[i - 1].Get());
                cmd_->ResourceBarrier(1, &bar);
            }
            // Stride-1 conv
            {
                EncCb cb{ { lvls_[i].w, lvls_[i].h }, { lvls_[i].w, lvls_[i].h },
                          outSl, outSl, kEncChV8[i], kEncLayerV8[i - 2][1], 0, 1, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, encTmp_[i - 1].Get(), outSl);
                bindUavArr(ub, 0, lvls_[i].featB.Get(), outSl);
                cmd_->SetPipelineState(psos_[PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(lvls_[i].w, 8), DivCeil(lvls_[i].h, 8), 1);
                auto bar = UavBarrier(lvls_[i].featB.Get());
                cmd_->ResourceBarrier(1, &bar);
            }
        }
    } else {
        // v7 s1.2 + s1.3: encTmpS1_ -> lvls_[0].featB (16ch)
        {
            EncCb cb{ { lvls_[0].w, lvls_[0].h }, { lvls_[0].w, lvls_[0].h }, 4, 4, 16, 1, 2, 1, { 0, 0 } };
            const uint32_t sb = descCursor; descCursor += 8;
            const uint32_t ub = descCursor; descCursor += 2;
            bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
            bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
            bindSrvArr(sb, 3, encTmpS1_.Get(), 4);
            bindUavArr(ub, 0, lvls_[0].featB.Get(), 4);
            cmd_->SetPipelineState(psos_[PSO_ENC_S1_DWPW].Get());
            cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
            setTables(sb, ub);
            cmd_->Dispatch(DivCeil(lvls_[0].w, 8), DivCeil(lvls_[0].h, 8), 1);
            auto bar = UavBarrier(lvls_[0].featB.Get());
            cmd_->ResourceBarrier(1, &bar);
        }

        // v7 s2..s5
        static constexpr uint32_t kEncCh[5] = { 16, 24, 32, 48, 48 };
        static constexpr uint32_t kEncLayer[4][2] = { { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } };
        for (int i = 1; i < 5; ++i) {
            const uint32_t inSl = kEncCh[i - 1] / 4u;
            const uint32_t outSl = kEncCh[i] / 4u;
            {
                EncCb cb{ { lvls_[i - 1].w, lvls_[i - 1].h }, { lvls_[i].w, lvls_[i].h },
                          inSl, outSl, kEncCh[i], kEncLayer[i - 1][0], 0, 2, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, lvls_[i - 1].featB.Get(), inSl);
                bindUavArr(ub, 0, encTmp_[i - 1].Get(), outSl);
                cmd_->SetPipelineState(psos_[PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(lvls_[i].w, 8), DivCeil(lvls_[i].h, 8), 1);
                auto bar = UavBarrier(encTmp_[i - 1].Get());
                cmd_->ResourceBarrier(1, &bar);
            }
            {
                EncCb cb{ { lvls_[i].w, lvls_[i].h }, { lvls_[i].w, lvls_[i].h },
                          outSl, outSl, kEncCh[i], kEncLayer[i - 1][1], 0, 1, { 0, 0 } };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, encTmp_[i - 1].Get(), outSl);
                bindUavArr(ub, 0, lvls_[i].featB.Get(), outSl);
                cmd_->SetPipelineState(psos_[PSO_ENC_CONV3X3].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&cb, sizeof(cb)));
                setTables(sb, ub);
                cmd_->Dispatch(DivCeil(lvls_[i].w, 8), DivCeil(lvls_[i].h, 8), 1);
                auto bar = UavBarrier(lvls_[i].featB.Get());
                cmd_->ResourceBarrier(1, &bar);
            }
        }
    }

    }

    // 4. FrameRouter + CondConv MoE weight blend once both A and B are present (v7/v8 only)
    if (hasA_ && UsesMoe()) {
        const uint32_t slices32 = (archId_ == 8) ? 10u : 12u;
        RouterCb rcb{ { lvls_[4].w, lvls_[4].h }, experts_, archId_ };
        const uint32_t sb = descCursor; descCursor += 8;
        const uint32_t ub = descCursor; descCursor += 2;
        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
        bindSrvArr(sb, 2, lvls_[4].featA.Get(), slices32);
        bindSrvArr(sb, 3, lvls_[4].featB.Get(), slices32);
        bindUavBuf(ub, 0, alphaBuf_.Get(), 8, 4);
        bindUavBuf(ub, 1, activeMoeBuf_.Get(), moeVec4s_, 8);
        cmd_->SetComputeRootConstantBufferView(0, pushCb(&rcb, sizeof(rcb)));
        setTables(sb, ub);
        cmd_->SetPipelineState(psos_[PSO_ROUTER].Get());
        cmd_->Dispatch(1, 1, 1);
        auto b1 = UavBarrier(alphaBuf_.Get());
        cmd_->ResourceBarrier(1, &b1);
        cmd_->SetPipelineState(psos_[PSO_BLEND_MOE].Get());
        cmd_->Dispatch(DivCeil(moeVec4s_, 64), 1, 1);
        auto b2 = UavBarrier(activeMoeBuf_.Get());
        cmd_->ResourceBarrier(1, &b2);
    }

    if (tsHeap_ && slot.tsReadback) {
        cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 1);
        cmd_->ResolveQueryData(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase, 2, slot.tsReadback.Get(), 0);
        uint32_t encFlags = 0;
        if (IsFastNet()) {
            const bool hasS32 = (archId_ >= 10);
            cmd_->ResolveQueryData(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 6, hasS32 ? 8u : 6u,
                                   slot.tsReadback.Get(), 6u * sizeof(uint64_t));
            encFlags = hasS32 ? 3u : 1u;
        }
        slot.tsKind = 1;
        slot.tsFlags = encFlags;
    }
    Transition(d12SharedB_.Get(), D3D12_RESOURCE_STATE_COMMON);
    if (FAILED(cmd_->Close())) {
        LOGW("IfrNetD3D12: OnNewRealFrame cmd->Close failed");
        return false;
    }
    ID3D12CommandList* lists[] = { cmd_.Get() };
    queue_->ExecuteCommandLists(1, lists);
    ++fenceVal_;
    const HRESULT hrSig = queue_->Signal(d12Fence_.Get(), fenceVal_);
    if (FAILED(hrSig)) {
        LOGW("IfrNetD3D12: OnNewRealFrame queue->Signal failed (hr=0x%08X, removed=0x%08X)",
             static_cast<unsigned>(hrSig), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
        ResetHistory();
        return false;
    }
    slot.fence = fenceVal_;
    lastD12Fence_ = fenceVal_;
    lastReadB_ = slot.fence;
    hasB_ = true;
    return true;
}

bool IfrNetD3D12::Generate(double t, ID3D11Texture2D* dstD3D11Rgba, bool allowDeferred) {
    if (pendingDst_) return false;
    if (!ready_ || !hasA_ || !hasB_ || !dstD3D11Rgba) return false;

    D3D11_TEXTURE2D_DESC dstDesc{};
    dstD3D11Rgba->GetDesc(&dstDesc);
    if (static_cast<uint32_t>(dstDesc.Format) != outFormat_) {
        if (!WaitD3D12Idle()) return false;
        outFormat_ = static_cast<uint32_t>(dstDesc.Format);
        resStates_.clear();
        d11OutDoneFence_ = 0;
        ResetHistory();
        if (!CreateSharedInterop(outW_, outH_)) return false;
        return false;
    }

    FrameCtx* slotPtr = nullptr;
    if (!AcquireSlot(&slotPtr)) {
        ResetHistory();
        return false;
    }
    auto& slot = *slotPtr;
    const uint32_t tsBase = static_cast<uint32_t>(&slot - ring_.data()) * kTsPerSlot;
    const bool runDecoder = !midFlowValid_;
    const uint32_t numOffsetElems = numLayers_ + 1u;

    if (FAILED(slot.alloc->Reset()) || FAILED(cmd_->Reset(slot.alloc.Get(), nullptr))) {
        LOGW("IfrNetD3D12: Generate alloc/cmd Reset failed");
        return false;
    }
    if (runDecoder && tsHeap_) {
        cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 2);
    }
    ID3D12DescriptorHeap* heaps[] = { slot.srvUavHeap.Get() };
    cmd_->SetDescriptorHeaps(1, heaps);
    cmd_->SetComputeRootSignature(rootSig_.Get());

    uint32_t cbSlot = 0;
    uint32_t descCursor = 0;
    auto pushCb = [&](const void* data, size_t bytes) -> D3D12_GPU_VIRTUAL_ADDRESS {
        const uint32_t off = (cbSlot++) * kCbAlign;
        std::memcpy(slot.cbMapped + off, data, bytes);
        return slot.cbRingBuf->GetGPUVirtualAddress() + off;
    };
    auto bindSrvBuf = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* buf, uint32_t numElems, uint32_t stride) {
        if (buf == activeMoeBuf_.Get()) Transition(buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_UNKNOWN;
        d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Buffer.NumElements = numElems;
        d.Buffer.StructureByteStride = stride;
        d12Dev_->CreateShaderResourceView(buf, &d, h);
    };
    auto bindSrvTex2D = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex, bool spread = false) {
        Transition(tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = spread ? DXGI_FORMAT_R16_FLOAT : static_cast<DXGI_FORMAT>(inFormat_);
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1;
        d12Dev_->CreateShaderResourceView(tex, &d, h);
    };
    auto bindSrvArr = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex, uint32_t slices) {
        Transition(tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2DArray.MipLevels = 1;
        d.Texture2DArray.ArraySize = slices;
        d12Dev_->CreateShaderResourceView(tex, &d, h);
    };
    auto bindUavArr = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex, uint32_t slices) {
        Transition(tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        d.Texture2DArray.ArraySize = slices;
        d12Dev_->CreateUnorderedAccessView(tex, nullptr, &d, h);
    };
    auto bindUavTex2D = [&](uint32_t baseSlot, uint32_t idx, ID3D12Resource* tex, bool spread = false) {
        Transition(tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_CPU_DESCRIPTOR_HANDLE h = slot.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(baseSlot + idx) * descSize_;
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = spread ? DXGI_FORMAT_R16_FLOAT : static_cast<DXGI_FORMAT>(outFormat_);
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        d12Dev_->CreateUnorderedAccessView(tex, nullptr, &d, h);
    };
    auto setTables = [&](uint32_t srvBase, uint32_t uavBase) {
        D3D12_GPU_DESCRIPTOR_HANDLE g = slot.srvUavHeap->GetGPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE gs = g; gs.ptr += static_cast<UINT64>(srvBase) * descSize_;
        D3D12_GPU_DESCRIPTOR_HANDLE gu = g; gu.ptr += static_cast<UINT64>(uavBase) * descSize_;
        cmd_->SetComputeRootDescriptorTable(1, gs);
        cmd_->SetComputeRootDescriptorTable(2, gu);
    };

    struct DecSpec {
        int lvlIdx;
        uint32_t inCh, midCh, outCh, featCh, ctxInCh, dwDil, outK, baseLayer, moeOff, flags;
    };
    static constexpr DecSpec kSpecsV7[5] = {
        { 4, 133, 48, 37, 48,  0, 2, 3, 13,    0, 1u }, // d32
        { 3, 143, 48, 37, 48, 32, 2, 3, 19,  588, 2u }, // d16
        { 2, 102, 32, 29, 32, 32, 1, 1, 25, 1176, 0u }, // d8
        { 1,  78, 24, 21, 24, 24, 1, 1, 31, 1440, 0u }, // d4
        { 0,  54, 16, 44, 16, 16, 1, 1, 37, 1590, 4u }, // d2
    };
    static constexpr DecSpec kSpecsV8[4] = {
        { 4, 117, 40, 29, 40,  0, 2, 3, 10,   0, 1u | 8u }, // d32
        { 3, 119, 32, 29, 40, 24, 2, 3, 14, 410, 2u | 8u }, // d16
        { 2,  94, 24, 21, 32, 24, 1, 1, 18, 674, 0u | 8u }, // d8
        { 1,  70, 20, 21, 24, 16, 1, 1, 22, 824, 0u | 8u }, // d4
    };

    const bool isV10 = (archId_ == 10);
    const bool isV11 = (archId_ == 11);
    const bool isV12 = (archId_ == 12);
    const bool isV13 = (archId_ == 13);
    const bool isV9  = (archId_ == 9);
    const bool isV8  = (archId_ == 8);
    const bool useMv = isV13 && motionVerifyEnabled_ && hasLowA_ && hasLowB_;
    const DecSpec* specs = isV8 ? kSpecsV8 : kSpecsV7;
    const uint32_t numSpecs = isV8 ? 4u : 5u;

    if (runDecoder && (isV10 || isV11 || isV12 || isV13)) {
        // FSNW v10..v13: d32(4) + d16(4) + d8(2) + d4(2) (+ synth OR MotionVerify inspector)
        static constexpr DecSpec kSpecsV10[4] = {
            { 4, 117, 32, 21, 40,  0, 2, 3,  4, 0, 1u | 8u }, // d32 (4 dispatches; inCh=122 for v11)
            { 3, 111, 32, 21, 40, 16, 2, 3,  8, 0, 2u | 8u }, // d16 (4 dispatches)
            { 2,  86, 32, 21, 32, 16, 1, 1, 12, 0, 0u | 8u }, // d8  (2 dispatches)
            { 1,  70, 24, 21, 24, 16, 1, 1, 16, 0, 0u | 8u }, // d4  (2 dispatches)
        };
        auto runFastDecoder = [&](const std::array<LevelRes, 5>& pyr, bool recordTs) {
            for (uint32_t si = 0; si < 4u; ++si) {
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 14u + si * 2u);
                const auto& sp = kSpecsV10[si];
                const auto& L = pyr[sp.lvlIdx];
                const uint32_t effInCh = (isV11 && si == 0u) ? 122u : sp.inCh;
                const bool prevFlowFresh = hasPrevFlow_ && (prevFlowPairSeq_ + 1u == realPairSeq_);
                const uint32_t effFlags = (isV11 && si == 0u && prevFlowFresh) ? (sp.flags | 16u) : sp.flags;
                const uint32_t prevW = (sp.lvlIdx < 4) ? pyr[sp.lvlIdx + 1].w : L.w;
                const uint32_t prevH = (sp.lvlIdx < 4) ? pyr[sp.lvlIdx + 1].h : L.h;
                DecCb cb{
                    { L.w, L.h }, { prevW, prevH },
                    effInCh, sp.midCh, sp.outCh, sp.featCh, sp.ctxInCh,
                    sp.dwDil, sp.outK, sp.baseLayer, 0u,
                    0.5f, effFlags, 0
                };
                const D3D12_GPU_VIRTUAL_ADDRESS cbAddr = pushCb(&cb, sizeof(cb));
                const uint32_t gx = DivCeil(L.w, 8), gy = DivCeil(L.h, 8);
                const uint32_t inSl   = DivCeil(effInCh, 4);
                const uint32_t midSl  = sp.midCh / 4u;
                const uint32_t featSl = sp.featCh / 4u;

                if (sp.outK != 1u) {
                    const bool top = (si == 0u);
                    const bool coarse = (xeMask_ & (top ? 128u : 64u)) != 0;
                    {
                        const uint32_t sb = descCursor; descCursor += 8;
                        const uint32_t ub = descCursor; descCursor += 2;
                        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                        bindSrvArr(sb, 3, L.featA.Get(), featSl);
                        bindSrvArr(sb, 4, L.featB.Get(), featSl);
                        if ((sp.flags & 1u) == 0u) {
                            bindSrvArr(sb, 5, pyr[sp.lvlIdx + 1].decOut.Get(), 6u);
                        } else if (isV11 && prevD32Flow_) {
                            Transition(prevD32Flow_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                            bindSrvArr(sb, 5, prevD32Flow_.Get(), 1u);
                        }
                        bindUavArr(ub, 0, L.decIn.Get(), inSl);
                        if ((sp.flags & 1u) == 0u) {
                            bindUavArr(ub, 1, L.priorUp.Get(), 2u);
                        }
                        const PsoId buildPso = (sp.flags & 1u) ? (isV11 ? PSO_BUILD_D32_TEMP : PSO_BUILD_D32) : PSO_BUILD_LVL;
                        cmd_->SetPipelineState(psos_[coarse ? (top ? PSO_XE_D32BUILD : PSO_XE_D16BUILD) : buildPso].Get());
                        cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                        setTables(sb, ub);
                        cmd_->Dispatch(gx, gy, 1);
                        if ((sp.flags & 1u) == 0u) {
                            D3D12_RESOURCE_BARRIER bs[2] = { UavBarrier(L.decIn.Get()), UavBarrier(L.priorUp.Get()) };
                            cmd_->ResourceBarrier(2, bs);
                        } else {
                            auto b = UavBarrier(L.decIn.Get());
                            cmd_->ResourceBarrier(1, &b);
                        }
                    }
                    {
                        const uint32_t sb = descCursor; descCursor += 8;
                        const uint32_t ub = descCursor; descCursor += 2;
                        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                        bindSrvArr(sb, 6, L.decIn.Get(), inSl);
                        bindUavArr(ub, 0, L.decH.Get(), midSl);
                        cmd_->SetPipelineState(psos_[coarse ? (top ? PSO_XE_D32PROJ : PSO_XE_D16PROJ) : PSO_DEC_INPROJ].Get());
                        cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                        setTables(sb, ub);
                        cmd_->Dispatch(gx, gy, 1);
                        auto b = UavBarrier(L.decH.Get());
                        cmd_->ResourceBarrier(1, &b);
                    }
                    {
                        const uint32_t sb = descCursor; descCursor += 8;
                        const uint32_t ub = descCursor; descCursor += 2;
                        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                        bindSrvArr(sb, 6, L.decH.Get(), midSl);
                        bindUavArr(ub, 0, L.decHR.Get(), midSl);
                        cmd_->SetPipelineState(psos_[coarse ? PSO_XE_COARSEDW : PSO_FAST_DEC_DWPWOUT].Get());
                        cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                        setTables(sb, ub);
                        cmd_->Dispatch(gx, gy, 1);
                        auto b = UavBarrier(L.decHR.Get());
                        cmd_->ResourceBarrier(1, &b);
                    }
                    {
                        const uint32_t sb = descCursor; descCursor += 8;
                        const uint32_t ub = descCursor; descCursor += 2;
                        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                        bindSrvArr(sb, 6, L.decHR.Get(), midSl);
                        if ((sp.flags & 1u) == 0u) {
                            bindSrvArr(sb, 7, L.priorUp.Get(), 2u);
                        }
                        bindUavArr(ub, 0, L.decOut.Get(), 6u);
                        cmd_->SetPipelineState(psos_[coarse ? (top ? PSO_XE_D32OUT : PSO_XE_D16OUT) : PSO_DEC_OUT].Get());
                        cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                        setTables(sb, ub);
                        cmd_->Dispatch(gx, gy, 1);
                        auto b = UavBarrier(L.decOut.Get());
                        cmd_->ResourceBarrier(1, &b);
                        if (isV11 && si == 0u && prevD32Flow_) {
                            Transition(L.decOut.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
                            Transition(prevD32Flow_.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
                            D3D12_TEXTURE_COPY_LOCATION srcLoc{};
                            srcLoc.pResource = L.decOut.Get();
                            srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                            srcLoc.SubresourceIndex = 0;
                            D3D12_TEXTURE_COPY_LOCATION dstLoc{};
                            dstLoc.pResource = prevD32Flow_.Get();
                            dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                            dstLoc.SubresourceIndex = 0;
                            cmd_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
                            Transition(L.decOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                            Transition(prevD32Flow_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                            hasPrevFlow_ = true;
                            prevFlowPairSeq_ = realPairSeq_;
                        }
                    }
                } else {
                    const bool d4 = (sp.lvlIdx == 1);
                    const bool xe = (xeMask_ & (d4 ? 1u : 2u)) != 0;
                    const PsoId inputPso = xe ? (d4 ? PSO_XE_D4_IN : PSO_XE_D8_IN) : PSO_FAST_DECLVL_IN;
                    const PsoId outputPso = xe ? (d4 ? PSO_XE_D4_OUT : PSO_XE_D8_OUT) : PSO_FAST_DEC_DWPWOUT;
                    {
                        const uint32_t sb = descCursor; descCursor += 8;
                        const uint32_t ub = descCursor; descCursor += 2;
                        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                        bindSrvArr(sb, 3, L.featA.Get(), featSl);
                        bindSrvArr(sb, 4, L.featB.Get(), featSl);
                        bindSrvArr(sb, 5, pyr[sp.lvlIdx + 1].decOut.Get(), 6u);
                        bindUavArr(ub, 0, L.decH.Get(), midSl);
                        bindUavArr(ub, 1, L.priorUp.Get(), 2u);
                        cmd_->SetPipelineState(psos_[inputPso].Get());
                        cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                        setTables(sb, ub);
                        cmd_->Dispatch(gx, gy, 1);
                        {
                            D3D12_RESOURCE_BARRIER bs[2] = { UavBarrier(L.decH.Get()), UavBarrier(L.priorUp.Get()) };
                            cmd_->ResourceBarrier(2, bs);
                        }
                    }
                    {
                        const uint32_t sb = descCursor; descCursor += 8;
                        const uint32_t ub = descCursor; descCursor += 2;
                        bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                        bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                        bindSrvArr(sb, 6, L.decH.Get(), midSl);
                        bindSrvArr(sb, 7, L.priorUp.Get(), 2u);
                        bindUavArr(ub, 0, L.decOut.Get(), 6u);
                        cmd_->SetPipelineState(psos_[outputPso].Get());
                        cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                        setTables(sb, ub);
                        cmd_->Dispatch(gx, gy, 1);
                        auto b = UavBarrier(L.decOut.Get());
                        cmd_->ResourceBarrier(1, &b);
                    }
                }
                if (recordTs && tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 15u + si * 2u);
            }
        };

        runFastDecoder(lvls_, true);
        if (useMv) {
            runFastDecoder(lvlsLow_, false);
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 22u);
            const auto& Llo = lvlsLow_[1];
            const auto& Lhi = lvls_[1];
            const uint32_t mvGx = DivCeil(mvW_, 8u);
            const uint32_t mvGy = DivCeil(mvH_, 8u);
            for (uint32_t cand = 0u; cand < 2u; ++cand) {
                MotionVerifyCb mcb{
                    { outW_, outH_ }, { mvW_, mvH_ },
                    { static_cast<float>(outW_) / static_cast<float>(Llo.w),
                      static_cast<float>(outH_) / static_cast<float>(Llo.h) },
                    { static_cast<float>(outW_) / static_cast<float>(Lhi.w),
                      static_cast<float>(outH_) / static_cast<float>(Lhi.h) },
                    cand, 23u, 0.5f, 0u
                };
                const D3D12_GPU_VIRTUAL_ADDRESS mcbAddr = pushCb(&mcb, sizeof(mcb));
                // Enc (24 -> 16)
                {
                    const uint32_t sb = descCursor; descCursor += 8;
                    const uint32_t ub = descCursor; descCursor += 2;
                    bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                    bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                    bindSrvTex2D(sb, 2, d12SharedA_.Get());
                    bindSrvTex2D(sb, 3, d12SharedB_.Get());
                    bindSrvArr(sb, 4, Llo.decOut.Get(), 6u);
                    bindSrvArr(sb, 5, Lhi.decOut.Get(), 6u);
                    bindUavArr(ub, 0, mvTmp0_.Get(), 4u);
                    cmd_->SetPipelineState(psos_[PSO_MV_ENC].Get());
                    cmd_->SetComputeRootConstantBufferView(0, mcbAddr);
                    setTables(sb, ub);
                    cmd_->Dispatch(mvGx, mvGy, 1);
                    auto b = UavBarrier(mvTmp0_.Get());
                    cmd_->ResourceBarrier(1, &b);
                }
                // Dw1 (pad=1, dil=1)
                {
                    const uint32_t sb = descCursor; descCursor += 8;
                    const uint32_t ub = descCursor; descCursor += 2;
                    bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                    bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                    bindSrvArr(sb, 6, mvTmp0_.Get(), 4u);
                    bindUavArr(ub, 0, mvTmp1_.Get(), 4u);
                    cmd_->SetPipelineState(psos_[PSO_MV_DW1].Get());
                    cmd_->SetComputeRootConstantBufferView(0, mcbAddr);
                    setTables(sb, ub);
                    cmd_->Dispatch(mvGx, mvGy, 1);
                    auto b = UavBarrier(mvTmp1_.Get());
                    cmd_->ResourceBarrier(1, &b);
                }
                // Dw2 (pad=2, dil=2) + Pw -> mvEmbLo_ / mvEmbHi_
                {
                    ID3D12Resource* dstEmb = (cand == 0u) ? mvEmbLo_.Get() : mvEmbHi_.Get();
                    const uint32_t sb = descCursor; descCursor += 8;
                    const uint32_t ub = descCursor; descCursor += 2;
                    bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                    bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                    bindSrvArr(sb, 6, mvTmp1_.Get(), 4u);
                    bindUavArr(ub, 0, dstEmb, 4u);
                    cmd_->SetPipelineState(psos_[PSO_MV_DW2PW].Get());
                    cmd_->SetComputeRootConstantBufferView(0, mcbAddr);
                    setTables(sb, ub);
                    cmd_->Dispatch(mvGx, mvGy, 1);
                    auto b = UavBarrier(dstEmb);
                    cmd_->ResourceBarrier(1, &b);
                }
            }
            // Cross-candidate pooling + Head + Lo/Hi Argmax -> mvSelOut_
            {
                MotionVerifyCb mcb{
                    { outW_, outH_ }, { mvW_, mvH_ },
                    { static_cast<float>(outW_) / static_cast<float>(Llo.w),
                      static_cast<float>(outH_) / static_cast<float>(Llo.h) },
                    { static_cast<float>(outW_) / static_cast<float>(Lhi.w),
                      static_cast<float>(outH_) / static_cast<float>(Lhi.h) },
                    0u, 23u, 0.5f, 0u
                };
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 4, Llo.decOut.Get(), 6u);
                bindSrvArr(sb, 5, Lhi.decOut.Get(), 6u);
                bindSrvArr(sb, 6, mvEmbLo_.Get(), 4u);
                bindSrvArr(sb, 7, mvEmbHi_.Get(), 4u);
                bindUavArr(ub, 0, mvSelOut_.Get(), 2u);
                cmd_->SetPipelineState(psos_[PSO_MV_SELECT].Get());
                cmd_->SetComputeRootConstantBufferView(0, pushCb(&mcb, sizeof(mcb)));
                setTables(sb, ub);
                cmd_->Dispatch(mvGx, mvGy, 1);
                auto b = UavBarrier(mvSelOut_.Get());
                cmd_->ResourceBarrier(1, &b);
            }
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 23u);
            midFlowUsesMv_ = true;
        } else {
            // Single-scale PostWarpSynthHead at 1/4 res (layers 20, 21, 22) -> L4.decIn
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 22u);
            const auto& L4 = lvls_[1];
            SynthCb scb{ { L4.w, L4.h }, 20u, 0u };
            const uint32_t sb = descCursor; descCursor += 8;
            const uint32_t ub = descCursor; descCursor += 2;
            bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
            bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
            bindSrvTex2D(sb, 2, d12SharedA_.Get());
            bindSrvTex2D(sb, 3, d12SharedB_.Get());
            bindSrvArr(sb, 4, L4.decOut.Get(), 6u);
            bindUavArr(ub, 0, L4.decIn.Get(), xeSpread_ ? 2u : 3u);
            if (xeSpread_) bindUavTex2D(ub, 1, xeSpread_.Get(), true);
            cmd_->SetPipelineState(psos_[xeSpread_ ? PSO_XE_PACK16 : ((xeMask_ & 4u) ? PSO_XE_SYNTH : PSO_SYNTH_LITE)].Get());
            cmd_->SetComputeRootConstantBufferView(0, pushCb(&scb, sizeof(scb)));
            setTables(sb, ub);
            cmd_->Dispatch(DivCeil(L4.w, 8), DivCeil(L4.h, 8), 1);
            auto b = UavBarrier(L4.decIn.Get());
            cmd_->ResourceBarrier(1, &b);
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 23u);
            midFlowUsesMv_ = false;
        }

        if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 3);
        midFlowValid_ = true;
    } else if (runDecoder && isV9) {
        // FSNW v9 (FlowFastNet): 7 decoder dispatches + 1 synth dispatch = 8 total
        static constexpr DecSpec kSpecsV9[3] = {
            { 3, 99, 32, 21, 40,  0, 2, 3,  3, 0, 1u | 8u }, // d16 (3 dispatches)
            { 2, 86, 32, 21, 32, 16, 1, 1,  7, 0, 0u | 8u }, // d8  (2 dispatches)
            { 1, 70, 24, 21, 24, 16, 1, 1, 11, 0, 0u | 8u }, // d4  (2 dispatches)
        };
        for (uint32_t si = 0; si < 3u; ++si) {
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 16u + si * 2u);
            const auto& sp = kSpecsV9[si];
            const auto& L = lvls_[sp.lvlIdx];
            const uint32_t prevW = (sp.lvlIdx < 3) ? lvls_[sp.lvlIdx + 1].w : L.w;
            const uint32_t prevH = (sp.lvlIdx < 3) ? lvls_[sp.lvlIdx + 1].h : L.h;
            DecCb cb{
                { L.w, L.h }, { prevW, prevH },
                sp.inCh, sp.midCh, sp.outCh, sp.featCh, sp.ctxInCh,
                sp.dwDil, sp.outK, sp.baseLayer, 0u,
                0.5f, sp.flags, 0
            };
            const D3D12_GPU_VIRTUAL_ADDRESS cbAddr = pushCb(&cb, sizeof(cb));
            const uint32_t gx = DivCeil(L.w, 8), gy = DivCeil(L.h, 8);
            const uint32_t midSl = sp.midCh / 4u;
            const uint32_t featSl = sp.featCh / 4u;

            // Pass 1: Fused BuildInput + in_proj -> decH (+ priorUp for d8/d4)
            {
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 3, L.featA.Get(), featSl);
                bindSrvArr(sb, 4, L.featB.Get(), featSl);
                if (sp.lvlIdx < 3) {
                    bindSrvArr(sb, 5, lvls_[sp.lvlIdx + 1].decOut.Get(), 6u);
                }
                bindUavArr(ub, 0, L.decH.Get(), midSl);
                if (sp.lvlIdx < 3) {
                    bindUavArr(ub, 1, L.priorUp.Get(), 2u);
                }
                cmd_->SetPipelineState(psos_[(sp.lvlIdx == 3) ? PSO_FAST_DEC16_IN : PSO_FAST_DECLVL_IN].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier();
                cmd_->ResourceBarrier(1, &b);
            }

            // Pass 2: Fused DW + PW + Res (+ 1x1 out_conv + priorUp for d8/d4)
            {
                ID3D12Resource* dstRes = (sp.outK == 1u) ? L.decOut.Get() : L.decHR.Get();
                const uint32_t dstSl = (sp.outK == 1u) ? 6u : midSl;
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 6, L.decH.Get(), midSl);
                if (sp.outK == 1u) {
                    bindSrvArr(sb, 7, L.priorUp.Get(), 2u);
                }
                bindUavArr(ub, 0, dstRes, dstSl);
                cmd_->SetPipelineState(psos_[PSO_FAST_DEC_DWPWOUT].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier(dstRes);
                cmd_->ResourceBarrier(1, &b);
            }

            // Pass 3 (d16 only): 3x3 out_conv -> decOut
            if (sp.outK != 1u) {
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 6, L.decHR.Get(), midSl);
                bindUavArr(ub, 0, L.decOut.Get(), 6u);
                cmd_->SetPipelineState(psos_[PSO_DEC_OUT].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier(L.decOut.Get());
                cmd_->ResourceBarrier(1, &b);
            }
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 17u + si * 2u);
        }

        // Pass 8: Fused PostWarpSynthHead at 1/4 res (layers 15, 16, 17) -> L4.decIn (3 slices)
        {
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 22u);
            const auto& L4 = lvls_[1];
            SynthCb scb{ { L4.w, L4.h }, 15u, 0u };
            const uint32_t sb = descCursor; descCursor += 8;
            const uint32_t ub = descCursor; descCursor += 2;
            bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
            bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
            bindSrvTex2D(sb, 2, d12SharedA_.Get());
            bindSrvTex2D(sb, 3, d12SharedB_.Get());
            bindSrvArr(sb, 4, L4.decOut.Get(), 6u);
            bindUavArr(ub, 0, L4.decIn.Get(), 3u);
            cmd_->SetPipelineState(psos_[PSO_SYNTH_LITE].Get());
            cmd_->SetComputeRootConstantBufferView(0, pushCb(&scb, sizeof(scb)));
            setTables(sb, ub);
            cmd_->Dispatch(DivCeil(L4.w, 8), DivCeil(L4.h, 8), 1);
            auto b = UavBarrier(L4.decIn.Get());
            cmd_->ResourceBarrier(1, &b);
            if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 23u);
        }

        if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 3);
        midFlowValid_ = true;
    } else if (runDecoder) {
        for (uint32_t si = 0; si < numSpecs; ++si) {
            const auto& sp = specs[si];
            const auto& L = lvls_[sp.lvlIdx];
            const uint32_t prevW = (sp.lvlIdx < 4) ? lvls_[sp.lvlIdx + 1].w : L.w;
            const uint32_t prevH = (sp.lvlIdx < 4) ? lvls_[sp.lvlIdx + 1].h : L.h;
            DecCb cb{
                { L.w, L.h }, { prevW, prevH },
                sp.inCh, sp.midCh, sp.outCh, sp.featCh, sp.ctxInCh,
                sp.dwDil, sp.outK, sp.baseLayer, sp.moeOff,
                0.5f, sp.flags, 0
            };
            const D3D12_GPU_VIRTUAL_ADDRESS cbAddr = pushCb(&cb, sizeof(cb));
            const uint32_t gx = DivCeil(L.w, 8), gy = DivCeil(L.h, 8);
            const uint32_t inSl = DivCeil(sp.inCh, 4);
            const uint32_t midSl = sp.midCh / 4u;
            const uint32_t featSl = sp.featCh / 4u;

            // Pass A: Build input (+ prior_up for d16..d4/d2)
            {
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvBuf(sb, 2, activeMoeBuf_.Get(), moeVec4s_, 8);
                bindSrvArr(sb, 3, L.featA.Get(), featSl);
                bindSrvArr(sb, 4, L.featB.Get(), featSl);
                if (sp.lvlIdx < 4) {
                    uint32_t prevOutSl = 8;
                    if (isV8) {
                        prevOutSl = (sp.lvlIdx >= 2) ? 8u : 6u;
                    } else {
                        prevOutSl = (sp.lvlIdx == 3) ? 10u : ((sp.lvlIdx == 2) ? 10u : ((sp.lvlIdx == 1) ? 8u : 6u));
                    }
                    bindSrvArr(sb, 5, lvls_[sp.lvlIdx + 1].decOut.Get(), prevOutSl);
                }
                bindUavArr(ub, 0, L.decIn.Get(), inSl);
                if (sp.lvlIdx < 4) {
                    bindUavArr(ub, 1, L.priorUp.Get(), (!isV8 && sp.lvlIdx == 0) ? 9u : 2u);
                }
                cmd_->SetPipelineState(psos_[(sp.flags & 1u) ? PSO_BUILD_D32 : PSO_BUILD_LVL].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier();
                cmd_->ResourceBarrier(1, &b);
            }

            // Pass B1: in_proj (decIn -> decH)
            {
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 6, L.decIn.Get(), inSl);
                bindUavArr(ub, 0, L.decH.Get(), midSl);
                cmd_->SetPipelineState(psos_[PSO_DEC_INPROJ].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier(L.decH.Get());
                cmd_->ResourceBarrier(1, &b);
            }

            // Pass B2: dw + CondConv MoE (v7: decH -> decR1; v8: decH -> decHR with fused residual + h)
            {
                ID3D12Resource* dstRes = isV8 ? L.decHR.Get() : L.decR1.Get();
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvBuf(sb, 2, activeMoeBuf_.Get(), moeVec4s_, 8);
                bindSrvArr(sb, 6, L.decH.Get(), midSl);
                bindUavArr(ub, 0, dstRes, midSl);
                cmd_->SetPipelineState(psos_[PSO_DEC_DW_MOE].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier(dstRes);
                cmd_->ResourceBarrier(1, &b);
            }

            // Pass B3 (v7 only): dw2 + pw2 + residual (+ decH) -> decHR
            if (!isV8) {
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 6, L.decH.Get(), midSl);
                bindSrvArr(sb, 7, L.decR1.Get(), midSl);
                bindUavArr(ub, 0, L.decHR.Get(), midSl);
                cmd_->SetPipelineState(psos_[PSO_DEC_DW2_PW2_RES].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier(L.decHR.Get());
                cmd_->ResourceBarrier(1, &b);
            }

            // Pass B4: out_conv + prior add -> decOut
            {
                const uint32_t sb = descCursor; descCursor += 8;
                const uint32_t ub = descCursor; descCursor += 2;
                bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
                bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
                bindSrvArr(sb, 6, L.decHR.Get(), midSl);
                if ((sp.flags & 1u) == 0u) {
                    bindSrvArr(sb, 7, L.priorUp.Get(), (!isV8 && sp.lvlIdx == 0) ? 9u : 2u);
                }
                bindUavArr(ub, 0, L.decOut.Get(), (!isV8 && sp.lvlIdx == 0) ? 2u : DivCeil(sp.outCh, 4));
                if (!isV8 && sp.lvlIdx == 0) {
                    bindUavArr(ub, 1, L.decIn.Get(), 9u);
                }
                cmd_->SetPipelineState(psos_[PSO_DEC_OUT].Get());
                cmd_->SetComputeRootConstantBufferView(0, cbAddr);
                setTables(sb, ub);
                cmd_->Dispatch(gx, gy, 1);
                auto b = UavBarrier();
                cmd_->ResourceBarrier(1, &b);
            }
        }

        // Pass S (v8 only): Fused PostWarpSynthHead at 1/4 res -> writes 3-slice packed_4 into lvls_[1].decIn
        if (isV8) {
            const auto& L4 = lvls_[1];
            SynthCb scb{ { L4.w, L4.h }, 26u, 0u };
            const uint32_t sb = descCursor; descCursor += 8;
            const uint32_t ub = descCursor; descCursor += 2;
            bindSrvBuf(sb, 0, weightsBuf_.Get(), totalVec4s_, 8);
            bindSrvBuf(sb, 1, layerOffsetsBuf_.Get(), numOffsetElems, 4);
            bindSrvTex2D(sb, 2, d12SharedA_.Get());
            bindSrvTex2D(sb, 3, d12SharedB_.Get());
            bindSrvArr(sb, 4, L4.decOut.Get(), 6u);
            bindUavArr(ub, 0, L4.decIn.Get(), 3u); // Reuse L4.decIn (18 slices >= 3 slices)
            cmd_->SetPipelineState(psos_[PSO_SYNTH_LITE].Get());
            cmd_->SetComputeRootConstantBufferView(0, pushCb(&scb, sizeof(scb)));
            setTables(sb, ub);
            cmd_->Dispatch(DivCeil(L4.w, 8), DivCeil(L4.h, 8), 1);
            auto b = UavBarrier(L4.decIn.Get());
            cmd_->ResourceBarrier(1, &b);
        }

        if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 3);
        midFlowValid_ = true;
    }

    if (tsHeap_) cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 4);

    // Final Pass: Fused Upsampler + Soft-Occlusion Warp directly into d12SharedOut_
    if (midFlowUsesMv_) {
        MotionVerifyCb mcb{
            { outW_, outH_ }, { mvW_, mvH_ },
            { 1.0f, 1.0f }, { 1.0f, 1.0f },
            0u, 23u, static_cast<float>(t), 0u
        };
        const uint32_t sb = descCursor; descCursor += 8;
        const uint32_t ub = descCursor; descCursor += 2;
        bindSrvTex2D(sb, 2, d12SharedA_.Get());
        bindSrvTex2D(sb, 3, d12SharedB_.Get());
        bindSrvArr(sb, 6, mvSelOut_.Get(), 2u);
        bindUavTex2D(ub, 1, d12SharedOut_.Get());
        cmd_->SetPipelineState(psos_[PSO_MV_WARP].Get());
        cmd_->SetComputeRootConstantBufferView(0, pushCb(&mcb, sizeof(mcb)));
        setTables(sb, ub);
        cmd_->Dispatch(DivCeil(outW_, 8), DivCeil(outH_, 8), 1);
        Transition(d12SharedOut_.Get(), D3D12_RESOURCE_STATE_COMMON);
    } else if (isV8 || isV9 || isV10 || isV11 || isV12 || isV13) {
        const auto& L4 = lvls_[1];
        WarpCb wcb{
            { outW_, outH_ },
            { L4.w, L4.h },
            { static_cast<float>(outW_) / static_cast<float>(L4.w),
              static_cast<float>(outH_) / static_cast<float>(L4.h) },
            static_cast<float>(t), 0.0f
        };
        const uint32_t sb = descCursor; descCursor += 8;
        const uint32_t ub = descCursor; descCursor += 2;
        bindSrvTex2D(sb, 0, d12SharedA_.Get());
        bindSrvTex2D(sb, 1, d12SharedB_.Get());
        bindSrvArr(sb, 2, L4.decIn.Get(), xeSpread_ ? 2u : 3u);
        if (xeSpread_) bindSrvTex2D(sb, 4, xeSpread_.Get(), true);
        bindUavTex2D(ub, 0, d12SharedOut_.Get());
        const bool early = (xeMask_ & 8u) != 0;
        const bool mid = (xeMask_ & 32u) && wcb.tParam == 0.5f;
        PsoId warpPso = early ? PSO_XE_WARP : PSO_BILATERAL_WARP;
        if (xeSpread_) {
            warpPso = mid ? (early ? PSO_XE_R16MIDEARLY : PSO_XE_R16MIDWARP)
                          : (early ? PSO_XE_R16FULLEARLY : PSO_XE_R16FULLWARP);
        } else if (mid) {
            warpPso = early ? PSO_XE_MIDEARLY : PSO_XE_MIDWARP;
        }
        cmd_->SetPipelineState(psos_[warpPso].Get());
        cmd_->SetComputeRootConstantBufferView(0, pushCb(&wcb, sizeof(wcb)));
        setTables(sb, ub);
        cmd_->Dispatch(DivCeil(outW_, 8), DivCeil(outH_, 8), 1);
        Transition(d12SharedOut_.Get(), D3D12_RESOURCE_STATE_COMMON);
    } else {
        WarpCb wcb{
            { outW_, outH_ },
            { lvls_[0].w, lvls_[0].h },
            { static_cast<float>(outW_) / static_cast<float>(lvls_[0].w * 2u),
              static_cast<float>(outH_) / static_cast<float>(lvls_[0].h * 2u) },
            static_cast<float>(t), 0.0f
        };
        const uint32_t sb = descCursor; descCursor += 8;
        const uint32_t ub = descCursor; descCursor += 2;
        bindSrvTex2D(sb, 0, d12SharedA_.Get());
        bindSrvTex2D(sb, 1, d12SharedB_.Get());
        bindSrvArr(sb, 2, lvls_[0].decOut.Get(), 2u);
        bindSrvArr(sb, 3, lvls_[0].decIn.Get(), 9u);
        bindUavTex2D(ub, 0, d12SharedOut_.Get());
        cmd_->SetPipelineState(psos_[PSO_CONVEX_WARP].Get());
        cmd_->SetComputeRootConstantBufferView(0, pushCb(&wcb, sizeof(wcb)));
        setTables(sb, ub);
        cmd_->Dispatch(DivCeil(outW_, 8), DivCeil(outH_, 8), 1);
        Transition(d12SharedOut_.Get(), D3D12_RESOURCE_STATE_COMMON);
    }

    if (tsHeap_ && slot.tsReadback) {
        cmd_->EndQuery(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 5);
        const uint32_t startQ = runDecoder ? (tsBase + 2) : (tsBase + 4);
        const uint32_t countQ = runDecoder ? 4u : 2u;
        const uint64_t dstOff = runDecoder ? (2u * sizeof(uint64_t)) : (4u * sizeof(uint64_t));
        cmd_->ResolveQueryData(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, startQ, countQ, slot.tsReadback.Get(), dstOff);
        uint32_t decFlags = 0;
        if (runDecoder && (isV10 || isV11 || isV12 || isV13)) {
            cmd_->ResolveQueryData(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 14u, 10u,
                                   slot.tsReadback.Get(), 14u * sizeof(uint64_t));
            decFlags = 12u; // bit2 (d32) | bit3 (d16..syn)
        } else if (runDecoder && isV9) {
            cmd_->ResolveQueryData(tsHeap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 16u, 8u,
                                   slot.tsReadback.Get(), 16u * sizeof(uint64_t));
            decFlags = 8u;  // bit3 (d16..syn)
        }
        slot.tsKind = runDecoder ? 2u : 3u;
        slot.tsFlags = decFlags;
    }
    Transition(d12SharedA_.Get(), D3D12_RESOURCE_STATE_COMMON);
    Transition(d12SharedB_.Get(), D3D12_RESOURCE_STATE_COMMON);
    if (FAILED(cmd_->Close())) {
        LOGW("IfrNetD3D12: Generate cmd->Close failed");
        ResetHistory();
        return false;
    }
    if (d11OutDoneFence_ > 0) {
        // Wait for prior D3D11 CopyResource from d11SharedOut_ before D3D12 overwrites d12SharedOut_ (x3/x4 safe)
        const HRESULT hrWaitOut = queue_->Wait(upload12_.Get(), d11OutDoneFence_);
        if (FAILED(hrWaitOut)) {
            LOGW("IfrNetD3D12: Generate queue->Wait(outDone) failed (hr=0x%08X, removed=0x%08X)",
                 static_cast<unsigned>(hrWaitOut), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
            ResetHistory();
            return false;
        }
    }
    ID3D12CommandList* lists[] = { cmd_.Get() };
    queue_->ExecuteCommandLists(1, lists);

    ++fenceVal_;
    const HRESULT hrSig12 = queue_->Signal(d12Fence_.Get(), fenceVal_);
    if (FAILED(hrSig12)) {
        LOGW("IfrNetD3D12: Generate queue->Signal failed (hr=0x%08X, removed=0x%08X)",
             static_cast<unsigned>(hrSig12), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
        ResetHistory();
        return false;
    }
    slot.fence = fenceVal_;
    lastD12Fence_ = fenceVal_;
    lastReadA_ = lastReadB_ = slot.fence;
    if (allowDeferred && gpu::Deferred(schedule_) && archId_ == 10) {
        pendingDst_ = dstD3D11Rgba;
        pendingFence_ = slot.fence;
        ++deferredCount_;
        return true;
    }
    return CopyOutput(dstD3D11Rgba, slot.fence);
}

// Only the playout thread accesses the immediate context. One outstanding
// deferred warp owns the shared output until copied or explicitly discarded.
bool IfrNetD3D12::PollOutput() {
    if (!pendingDst_) return true;
    const auto done = d12Fence_->GetCompletedValue();
    if (done == UINT64_MAX) return false;
    if (done < pendingFence_) return true;
    if (!CopyOutput(pendingDst_.Get(), pendingFence_)) return false;
    ++resolvedCount_;
    pendingDst_.Reset();
    return true;
}

bool IfrNetD3D12::CopyOutput(ID3D11Texture2D* dstD3D11Rgba, uint64_t produced) {
    CPtr<ID3D11DeviceContext4> d11Ctx4;
    if (FAILED(d11Ctx_->QueryInterface(IID_PPV_ARGS(&d11Ctx4)))) {
        ResetHistory();
        return false;
    }
    const auto outStart = std::chrono::steady_clock::now();
    const HRESULT hrWait11 = d11Ctx4->Wait(d11Fence_.Get(), produced);
    if (FAILED(hrWait11)) {
        LOGW("IfrNetD3D12: Generate d11->Wait failed (hr=0x%08X, removed=0x%08X)",
             static_cast<unsigned>(hrWait11), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
        ResetHistory();
        return false;
    }
    d11Ctx_->CopyResource(dstD3D11Rgba, d11SharedOut_.Get());
    ++fenceVal_;
    const HRESULT hrSig11 = d11Ctx4->Signal(upload11_.Get(), fenceVal_);
    if (FAILED(hrSig11)) {
        LOGW("IfrNetD3D12: Generate d11->Signal failed (hr=0x%08X, removed=0x%08X)",
             static_cast<unsigned>(hrSig11), static_cast<unsigned>(d12Dev_->GetDeviceRemovedReason()));
        ResetHistory();
        return false;
    }
    d11Ctx_->Flush();
    d11OutDoneFence_ = fenceVal_;
    submitOutMs_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-outStart).count();
    ++submitOutCount_;
    return true;
}

} // namespace fs
