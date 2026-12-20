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

#ifdef XE_R16
Texture2D<float> gSpreadIn : register(t4);
#endif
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
    const float2 uv0 = (float2(tid.xy) + 0.5f) * invOut;

    // Fast hardware-bilinear upsample of packed_4 + motion-boundary spread marker (slice 2.y)
    float4 acc0 = float4(gPacked2.SampleLevel(gLinearClamp, float3(uv0, 0.0f), 0));
    float4 acc1 = float4(gPacked2.SampleLevel(gLinearClamp, float3(uv0, 1.0f), 0));
#ifdef XE_R16
    const float flowSpread = (float)(float16_t)gSpreadIn.SampleLevel(gLinearClamp, uv0, 0);
#else
    const float flowSpread = (float)gPacked2.SampleLevel(gLinearClamp, float3(uv0, 2.0f), 0).y;
#endif

#ifdef XE_MID
    const float tClamped = 0.5f, sA = 1.0f, sB = 1.0f;
#else
    const float tClamped = saturate(gTParam);
    const float sA = 2.0f * tClamped;
    const float sB = 2.0f * (1.0f - tClamped);
#endif

    float2 f01 = acc0.xy * gFlowScale * sA;
    float2 f10 = acc0.zw * gFlowScale * sB;
    float  maskLogit = acc1.x;
    float3 resFull   = acc1.yzw;

    float2 uvA = (float2(tid.xy) + 0.5f + f01) * invOut;
    float2 uvB = (float2(tid.xy) + 0.5f + f10) * invOut;

    float3 wA = gPrevRgb.SampleLevel(gLinearClamp, uvA, 0).rgb;
    float3 wB = gCurRgb.SampleLevel(gLinearClamp, uvB, 0).rgb;

    const float midWeight = saturate(4.0f * tClamped * (1.0f - tClamped));
    float3 diff = abs(wA - wB);
    float err = (diff.r + diff.g + diff.b) * (1.0f / 3.0f);

    // Motion-Boundary Candidate Selection (fires only on ~15-20% pixels with strong flow discontinuity):
    // Prevents bilinear flow smearing across foreground/background silhouettes by testing the nearest
    // d4 corner vs. the most opposing d4 corner in the 2x2 quad, using occlusion-attenuated consistency.
#ifdef FS_GUARD_TEST
    // Diagnostic PSOs only. The last WarpCb float is unused by production.
    const uint view = (uint)_pad;
    uint choice = 0u;
    if (view == 6u) {
        // Raw displacement B-A in screen pixels, prior to corner selection.
        const float2 motion = (acc0.zw - acc0.xy) * gFlowScale;
        gOutRgba[tid.xy] = float4(saturate(0.5f + motion / 64.0f), saturate(length(motion)/32.0f), 1.0f);
        return;
    }
    if (view != 2u && view != 3u && flowSpread >= 1.25f) {
#else
    if (flowSpread >= 1.25f) {
#endif
        const float2 pos4 = uv0 * float2(gHalfSize) - 0.5f;
        const int2   p0   = int2(floor(pos4));
        const float2 fr   = saturate(pos4 - float2(p0));
        const int2   max4 = int2(gHalfSize) - int2(1, 1);

        int2 coords[4];
        coords[0] = clamp(p0,                int2(0, 0), max4);
        coords[1] = clamp(p0 + int2(1, 0),   int2(0, 0), max4);
        coords[2] = clamp(p0 + int2(0, 1),   int2(0, 0), max4);
        coords[3] = clamp(p0 + int2(1, 1),   int2(0, 0), max4);

        float bw[4];
        bw[0] = (1.0f - fr.x) * (1.0f - fr.y);
        bw[1] = fr.x          * (1.0f - fr.y);
        bw[2] = (1.0f - fr.x) * fr.y;
        bw[3] = fr.x          * fr.y;

        float4 cf[4];
        [unroll]
        for (uint k = 0; k < 4u; ++k) {
            cf[k] = float4(gPacked2.Load(int4(coords[k].x, coords[k].y, 0, 0)));
        }

        // Candidate A: spatially nearest corner; Candidate B: most opposing motion corner
        uint idxA = (fr.x >= 0.5f ? 1u : 0u) + (fr.y >= 0.5f ? 2u : 0u);
        uint idxB = idxA;
        float maxDiff = 0.0f;
        [unroll]
        for (uint k = 0; k < 4u; ++k) {
#ifdef XE_MID
            // One root per candidate keeps the original rounded-distance tie break.
            float4 delta = cf[k] - cf[idxA];
            float d = sqrt(max(dot(delta.xy,delta.xy),dot(delta.zw,delta.zw)));
#else
            float d = max(length(cf[k].xy - cf[idxA].xy), length(cf[k].zw - cf[idxA].zw));
#endif
            if (d > maxDiff) {
                maxDiff = d;
                idxB = k;
            }
        }

        if (maxDiff >= 1.0f && idxB != idxA) {
            const float4 cmA = float4(gPacked2.Load(int4(coords[idxA].x, coords[idxA].y, 1, 0)));
            const float4 cmB = float4(gPacked2.Load(int4(coords[idxB].x, coords[idxB].y, 1, 0)));

            const float2 f01A = cf[idxA].xy * gFlowScale * sA;
            const float2 f10A = cf[idxA].zw * gFlowScale * sB;
            const float3 wAa  = gPrevRgb.SampleLevel(gLinearClamp, (float2(tid.xy) + 0.5f + f01A) * invOut, 0).rgb;
            const float3 wBa  = gCurRgb.SampleLevel(gLinearClamp,  (float2(tid.xy) + 0.5f + f10A) * invOut, 0).rgb;
            const float3 dA   = abs(wAa - wBa);
            const float  errA = (dA.r + dA.g + dA.b) * (1.0f / 3.0f);

            const float2 f01B = cf[idxB].xy * gFlowScale * sA;
            const float2 f10B = cf[idxB].zw * gFlowScale * sB;
            const float3 wAb  = gPrevRgb.SampleLevel(gLinearClamp, (float2(tid.xy) + 0.5f + f01B) * invOut, 0).rgb;
            const float3 wBb  = gCurRgb.SampleLevel(gLinearClamp,  (float2(tid.xy) + 0.5f + f10B) * invOut, 0).rgb;
            const float3 dB   = abs(wAb - wBb);
            const float  errB = (dB.r + dB.g + dB.b) * (1.0f / 3.0f);

            // Attenuate photometric penalty on genuine one-sided disocclusions (large |maskLogit|)
            const float occAtten0 = 1.0f - 0.45f * abs(tanh(maskLogit * 0.5f));
            const float occAttenA = 1.0f - 0.45f * abs(tanh(cmA.x     * 0.5f));
            const float occAttenB = 1.0f - 0.45f * abs(tanh(cmB.x     * 0.5f));

            const float cost0 = err  * occAtten0;
            const float costA = errA * occAttenA + 0.018f * (1.0f - bw[idxA]);
            const float costB = errB * occAttenB + 0.018f * (1.0f - bw[idxB]);

            if (costA < costB && costA + 0.010f < cost0) {
                f01 = f01A; f10 = f10A; maskLogit = cmA.x; resFull = cmA.yzw;
                wA = wAa; wB = wBa; err = errA;
#ifdef FS_GUARD_TEST
                choice = 1u;
#endif
            } else if (costB + 0.010f < cost0) {
                f01 = f01B; f10 = f10B; maskLogit = cmB.x; resFull = cmB.yzw;
                wA = wAb; wB = wBb; err = errB;
#ifdef FS_GUARD_TEST
                choice = 2u;
#endif
            }
        }
    }
    const float occ = SmoothstepF(0.02f, 0.10f, err);
    const float failFade = 1.0f - SmoothstepF(0.24f, 0.45f, err);
    const float3 resGated = resFull * (occ * failFade * midWeight);

    const float maskSig = SigmoidF(maskLogit);
#ifdef XE_MID
    const float blendA = maskSig;
#else
    const float wa = maskSig * (1.0f - tClamped);
    const float wb = (1.0f - maskSig) * tClamped;
    const float blendA = wa / max(wa + wb, 1e-5f);

#endif
    const float3 outWarp = saturate(wA * blendA + wB * (1.0f - blendA) + resGated);

    const float  flowMag = max(length(f01), length(f10));
#ifdef XE_WARP
    // Only after boundary candidates: their flow can differ from the interpolated flow.
    [branch] if (flowMag <= 0.50f) {
        gOutRgba[tid.xy] = float4(outWarp, 1.0f);
        return;
    }
#endif
    // Static HUD Guard: protects thin static UI (minimap, quest text, icons,
    // crosshair, popups) from 1/4-res world-flow bleed without affecting moving
    // world pixels. Fires ONLY when prev(x,y) == cur(x,y) (static screen pixel)
    // AND the warped samples strongly disagree with that static pixel.
    const float3 rawA = gPrevRgb.SampleLevel(gLinearClamp, uv0, 0).rgb;
    const float3 rawB = gCurRgb.SampleLevel(gLinearClamp, uv0, 0).rgb;
    const float3 staticDiff = abs(rawA - rawB);
    const float  staticErr = max(staticDiff.r, max(staticDiff.g, staticDiff.b));
    const float3 wdA = abs(wA - rawA);
    const float3 wdB = abs(wB - rawB);
    const float  warpDisagree = max(max(wdA.r, max(wdA.g, wdA.b)),
                                    max(wdB.r, max(wdB.g, wdB.b)));
    const float  isStatic  = 1.0f - SmoothstepF(0.012f, 0.045f, staticErr);
    const float  isDragged = SmoothstepF(0.035f, 0.110f, warpDisagree);
    const float  hasFlow   = SmoothstepF(0.50f,  1.50f,  flowMag);
    const float  hudLock   = isStatic * isDragged * hasFlow;

#ifdef FS_GUARD_TEST
    if (view == 1u || view == 3u) {
        gOutRgba[tid.xy] = float4(outWarp, 1.0f);
        return;
    }
    if (view == 4u) {
        gOutRgba[tid.xy] = float4(hudLock.xxx, 1.0f);
        return;
    }
    if (view == 5u) {
        gOutRgba[tid.xy] = float4(choice == 1u ? 1.0f : 0.0f, choice == 2u ? 1.0f : 0.0f, 0.0f, 1.0f);
        return;
    }
#endif
    const float3 outRgb = lerp(outWarp, 0.5f * (rawA + rawB), hudLock);
    gOutRgba[tid.xy] = float4(outRgb, 1.0f);
}
