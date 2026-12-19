// OSFG / FlowIFRNet & FlowIFRNetLite — Fused Upsampler + Soft-Occlusion Bidirectional Warp (D3D12 cs_6_2).
//   - CS_ConvexUpsampleAndWarp (FSNW v7): groupshared 7x7 gPacked2 + deduplicated 9-tap softmax per flowPx
//   - CS_BilateralUpsampleAndWarp (FSNW v8): 4-tap Lorentzian edge-aware joint bilateral upsample from 1/4 res
#include "ifrnet_common.hlsli"

cbuffer WarpCb : register(b0) {
    uint2  gOutSize;    // Full output resolution (e.g. 2560 x 1440)
    uint2  gHalfSize;   // v7: d2 res (1/2 flow); v8: d4 res (1/4 flow, e.g. 320 x 180)
    float2 gFlowScale;  // v7: outSize/(2*gHalfSize); v8: outSize/gHalfSize
    float  gTParam;     // Target interpolation time t in [0, 1]
    float  _pad;
};

Texture2D<float4>           gPrevRgb     : register(t0);
Texture2D<float4>           gCurRgb      : register(t1);
Texture2DArray<float16_t4>  gPacked2     : register(t2); // v7: 2 slices packed_2; v8: 3 slices packed_4 (+ guide_lr)
Texture2DArray<float16_t4>  gUpMask      : register(t3); // v7 only: 9 slices (36ch)
RWTexture2D<unorm float4>   gOutRgba     : register(u0);
SamplerState                gLinearClamp : register(s0);

// Groupshared caches for fast convex 3x3 upsampling (v7)
groupshared float16_t4 gsP0[7][7];
groupshared float16_t4 gsP1[7][7];
groupshared float4     gsAcc0[8][8];
groupshared float4     gsAcc1[8][8];

[numthreads(8, 8, 1)]
void CS_ConvexUpsampleAndWarp(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint2 flowFull = gHalfSize * 2u;
    const float2 ratio = float2(flowFull) / float2(gOutSize);
    const int2 maxFlowCoord = int2(flowFull) - int2(1, 1);
    const int2 halfSz = (int2)gHalfSize;

    const int2 gOrigin = int2(gid.xy) * 8;
    const int2 gEnd    = min(gOrigin + int2(7, 7), int2(gOutSize) - int2(1, 1));

    const int2 minFlowPx = clamp(int2(round((float2(gOrigin) + 0.5f) * ratio - 0.5f)), int2(0, 0), maxFlowCoord);
    const int2 maxFlowPx = clamp(int2(round((float2(gEnd)    + 0.5f) * ratio - 0.5f)), int2(0, 0), maxFlowCoord);
    const int2 spanFlow  = maxFlowPx - minFlowPx + int2(1, 1);

    const int2 minBase2  = minFlowPx >> 1;
    const int2 maxBase2  = maxFlowPx >> 1;
    const int2 spanBase  = maxBase2 - minBase2 + int2(1, 1);

    const bool useFastShared = (spanFlow.x >= 1 && spanFlow.y >= 1 &&
                                spanFlow.x <= 8 && spanFlow.y <= 8 &&
                                spanBase.x >= 1 && spanBase.y >= 1 &&
                                spanBase.x <= 5 && spanBase.y <= 5);

    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = (tid.x < gOutSize.x && tid.y < gOutSize.y);

    float4 acc0 = 0.0f;
    float4 acc1 = 0.0f;

    if (useFastShared) {
        const uint pW = (uint)(spanBase.x + 2);
        const uint pH = (uint)(spanBase.y + 2);
        const uint pTotal = pW * pH;
        if (lid < pTotal) {
            uint py = lid / pW;
            uint px = lid - py * pW;
            int2 q = minBase2 - int2(1, 1) + int2((int)px, (int)py);
            if (q.x >= 0 && q.y >= 0 && q.x < halfSz.x && q.y < halfSz.y) {
                gsP0[py][px] = gPacked2.Load(int4(q.x, q.y, 0, 0));
                gsP1[py][px] = gPacked2.Load(int4(q.x, q.y, 1, 0));
            } else {
                gsP0[py][px] = (float16_t4)0.0h;
                gsP1[py][px] = (float16_t4)0.0h;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        const uint fW = (uint)spanFlow.x;
        const uint fTotal = fW * (uint)spanFlow.y;
        if (lid < fTotal) {
            uint ly = lid / fW;
            uint lx = lid - ly * fW;
            int2 fpx = minFlowPx + int2((int)lx, (int)ly);
            int2 b2 = fpx >> 1;
            uint subLane = (uint)(fpx.y & 1) * 2u + (uint)(fpx.x & 1);

            float logits[9];
            float maxL = -1e30f;
            [unroll]
            for (uint k = 0; k < 9; ++k) {
                float4 m = float4(gUpMask.Load(int4(b2.x, b2.y, (int)k, 0)));
                float v = m[subLane];
                logits[k] = v;
                maxL = max(maxL, v);
            }

            float w[9];
            float sumW = 0.0f;
            [unroll]
            for (uint k = 0; k < 9; ++k) {
                w[k] = exp(logits[k] - maxL);
                sumW += w[k];
            }
            const float invSum = 1.0f / max(sumW, 1e-12f);

            int2 locB = b2 - minBase2;
            float4 a0 = 0.0f;
            float4 a1 = 0.0f;
            [unroll]
            for (int ky = 0; ky < 3; ++ky) {
                [unroll]
                for (int kx = 0; kx < 3; ++kx) {
                    float wk = w[ky * 3 + kx] * invSum;
                    a0 += wk * float4(gsP0[locB.y + ky][locB.x + kx]);
                    a1 += wk * float4(gsP1[locB.y + ky][locB.x + kx]);
                }
            }
            gsAcc0[ly][lx] = a0;
            gsAcc1[ly][lx] = a1;
        }
        GroupMemoryBarrierWithGroupSync();

        if (!inBounds) return;

        const float2 fPos = (float2(tid.xy) + 0.5f) * ratio - 0.5f;
        const int2 flowPx = clamp(int2(round(fPos)), int2(0, 0), maxFlowCoord);
        const int2 lf = flowPx - minFlowPx;
        acc0 = gsAcc0[lf.y][lf.x];
        acc1 = gsAcc1[lf.y][lf.x];
    } else {
        if (!inBounds) return;

        const float2 fPos = (float2(tid.xy) + 0.5f) * ratio - 0.5f;
        const int2 flowPx = clamp(int2(round(fPos)), int2(0, 0), maxFlowCoord);
        const int2 base2 = flowPx >> 1;
        const uint subLane = (uint)(flowPx.y & 1) * 2u + (uint)(flowPx.x & 1);

        float logits[9];
        float maxL = -1e30f;
        [unroll]
        for (uint k = 0; k < 9; ++k) {
            float4 m = float4(gUpMask.Load(int4(base2.x, base2.y, (int)k, 0)));
            float v = m[subLane];
            logits[k] = v;
            maxL = max(maxL, v);
        }

        float w[9];
        float sumW = 0.0f;
        [unroll]
        for (uint k = 0; k < 9; ++k) {
            w[k] = exp(logits[k] - maxL);
            sumW += w[k];
        }
        const float invSum = 1.0f / max(sumW, 1e-12f);

        [unroll]
        for (int ky = 0; ky < 3; ++ky) {
            [unroll]
            for (int kx = 0; kx < 3; ++kx) {
                float wk = w[ky * 3 + kx] * invSum;
                int2 q = base2 + int2(kx - 1, ky - 1);
                if (q.x >= 0 && q.y >= 0 && q.x < halfSz.x && q.y < halfSz.y) {
                    acc0 += wk * float4(gPacked2.Load(int4(q.x, q.y, 0, 0)));
                    acc1 += wk * float4(gPacked2.Load(int4(q.x, q.y, 1, 0)));
                }
            }
        }
    }

    const float tClamped = saturate(gTParam);
    const float sA = 2.0f * tClamped;
    const float sB = 2.0f * (1.0f - tClamped);

    const float2 f01 = acc0.xy * gFlowScale * sA;
    const float2 f10 = acc0.zw * gFlowScale * sB;
    const float  maskLogit = acc1.x;
    const float3 resFull   = acc1.yzw;

    const float2 invOut = 1.0f / float2(gOutSize);
    const float2 uvA = (float2(tid.xy) + 0.5f + f01) * invOut;
    const float2 uvB = (float2(tid.xy) + 0.5f + f10) * invOut;

    const float3 wA = gPrevRgb.SampleLevel(gLinearClamp, uvA, 0).rgb;
    const float3 wB = gCurRgb.SampleLevel(gLinearClamp, uvB, 0).rgb;

    const float midWeight = saturate(4.0f * tClamped * (1.0f - tClamped));
    const float3 diff = abs(wA - wB);
    const float err = (diff.r + diff.g + diff.b) * (1.0f / 3.0f);
    const float occ = SmoothstepF(0.03f, 0.14f, err);
    const float failFade = 1.0f - SmoothstepF(0.22f, 0.42f, err);
    const float3 resGated = resFull * (occ * failFade * midWeight);

    const float maskSig = SigmoidF(maskLogit);
    const float wa = maskSig * (1.0f - tClamped);
    const float wb = (1.0f - maskSig) * tClamped;
    const float blendA = wa / max(wa + wb, 1e-5f);

    const float3 outRgb = saturate(wA * blendA + wB * (1.0f - blendA) + resGated);
    gOutRgba[tid.xy] = float4(outRgb, 1.0f);
}

// ===========================================================================
// FSNW v8 (FlowIFRNetLite): 4-Tap Lorentzian Joint Bilateral Upsample + Warp
// Exact 1:1 math parity with joint_bilateral_upsample(sigma=0.06) in train_triplets.py.
// Barrier-free for maximum wave occupancy on Intel Iris Xe (~1.3-1.6 ms at 1440p).
// ===========================================================================
[numthreads(8, 8, 1)]
void CS_BilateralUpsampleAndWarp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gOutSize.x || tid.y >= gOutSize.y) return;

    const float2 invOut = 1.0f / float2(gOutSize);
    const float2 qSizeF = float2(gHalfSize); // 1/4 flow grid size (w4, h4)
    const int2   qMax   = int2(gHalfSize) - int2(1, 1);

    // High-res edge-aware luma guide at output pixel
    const float2 uv0 = (float2(tid.xy) + 0.5f) * invOut;
    const float3 a0 = gPrevRgb.SampleLevel(gLinearClamp, uv0, 0).rgb;
    const float3 b0 = gCurRgb.SampleLevel(gLinearClamp, uv0, 0).rgb;
    const float  guideHr = 0.5f * (dot(a0, float3(0.299f, 0.587f, 0.114f)) + dot(b0, float3(0.299f, 0.587f, 0.114f)));

    // Continuous 1/4-grid coordinate matching PyTorch align_corners=False
    const float2 fPos = clamp((float2(tid.xy) + 0.5f) * (qSizeF * invOut) - 0.5f, float2(0.0f, 0.0f), qSizeF - 1.0f);
    const int2   p0   = int2(floor(fPos));
    const int2   p1   = min(p0 + int2(1, 1), qMax);
    const float2 wf   = fPos - float2(p0);

    // Load 4 corners of packed_4 (slice 0=flows, slice 1=mask+res, slice 2.x=guide_lr)
    const float g00 = (float)gPacked2.Load(int4(p0.x, p0.y, 2, 0)).x;
    const float g01 = (float)gPacked2.Load(int4(p1.x, p0.y, 2, 0)).x;
    const float g10 = (float)gPacked2.Load(int4(p0.x, p1.y, 2, 0)).x;
    const float g11 = (float)gPacked2.Load(int4(p1.x, p1.y, 2, 0)).x;

    // Lorentzian bilateral weights: sigma = 0.06 -> 1 / sigma^2 = 277.777778
    const float invSig2 = 277.777778f;
    const float d00 = guideHr - g00;
    const float d01 = guideHr - g01;
    const float d10 = guideHr - g10;
    const float d11 = guideHr - g11;

    const float w00 = (1.0f - wf.x) * (1.0f - wf.y) / (1.0f + d00 * d00 * invSig2) + 1e-5f;
    const float w01 = wf.x          * (1.0f - wf.y) / (1.0f + d01 * d01 * invSig2) + 1e-5f;
    const float w10 = (1.0f - wf.x) * wf.y          / (1.0f + d10 * d10 * invSig2) + 1e-5f;
    const float w11 = wf.x          * wf.y          / (1.0f + d11 * d11 * invSig2) + 1e-5f;
    const float invW = 1.0f / (w00 + w01 + w10 + w11);

    const float4 acc0 = (float4(gPacked2.Load(int4(p0.x, p0.y, 0, 0))) * w00 +
                         float4(gPacked2.Load(int4(p1.x, p0.y, 0, 0))) * w01 +
                         float4(gPacked2.Load(int4(p0.x, p1.y, 0, 0))) * w10 +
                         float4(gPacked2.Load(int4(p1.x, p1.y, 0, 0))) * w11) * invW;

    const float4 acc1 = (float4(gPacked2.Load(int4(p0.x, p0.y, 1, 0))) * w00 +
                         float4(gPacked2.Load(int4(p1.x, p0.y, 1, 0))) * w01 +
                         float4(gPacked2.Load(int4(p0.x, p1.y, 1, 0))) * w10 +
                         float4(gPacked2.Load(int4(p1.x, p1.y, 1, 0))) * w11) * invW;

    // Scale cached midpoint flow (t=0.5) to requested time t
    const float tClamped = saturate(gTParam);
    const float sA = 2.0f * tClamped;
    const float sB = 2.0f * (1.0f - tClamped);

    const float2 f01 = acc0.xy * gFlowScale * sA;
    const float2 f10 = acc0.zw * gFlowScale * sB;
    const float  maskLogit = acc1.x;
    const float3 resFull   = acc1.yzw;

    const float2 uvA = (float2(tid.xy) + 0.5f + f01) * invOut;
    const float2 uvB = (float2(tid.xy) + 0.5f + f10) * invOut;

    const float3 wA = gPrevRgb.SampleLevel(gLinearClamp, uvA, 0).rgb;
    const float3 wB = gCurRgb.SampleLevel(gLinearClamp, uvB, 0).rgb;

    const float midWeight = saturate(4.0f * tClamped * (1.0f - tClamped));
    const float3 diff = abs(wA - wB);
    const float err = (diff.r + diff.g + diff.b) * (1.0f / 3.0f);
    const float occ = SmoothstepF(0.02f, 0.10f, err);
    const float failFade = 1.0f - SmoothstepF(0.24f, 0.45f, err);
    const float3 resGated = resFull * (occ * failFade * midWeight);

    const float maskSig = SigmoidF(maskLogit);
    const float wa = maskSig * (1.0f - tClamped);
    const float wb = (1.0f - maskSig) * tClamped;
    const float blendA = wa / max(wa + wb, 1e-5f);

    const float3 outRgb = saturate(wA * blendA + wB * (1.0f - blendA) + resGated);
    gOutRgba[tid.xy] = float4(outRgb, 1.0f);
}
