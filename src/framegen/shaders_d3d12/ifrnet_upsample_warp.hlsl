// OSFG / FlowIFRNet — FUSED Convex 3x3 2x Upsampler + Soft-Occlusion Bidirectional Warp (D3D12 cs_6_2).
// Debug patch: set OSFG_IFRNET_DEBUG_MODE to:
//   0 = normal neural output (identical to osfg_d3d12_perf_patch)
//   1 = diagnostic split screen (FULL SCREEN raw neural diagnostics):
//         Left half:      f01 midpoint flow vector (R=+dx, G=+dy, neutral gray=0, saturates at 32 px)
//         Top-right:      maskSig visibility (black=0 -> frame B, gray=0.5, white=1 -> frame A)
//         Bottom-right:   photometric warp error mean(|wA - wB|) * 4 (black=aligned, bright=mismatch)
#include "ifrnet_common.hlsli"

#ifndef OSFG_IFRNET_DEBUG_MODE
#define OSFG_IFRNET_DEBUG_MODE 1
#endif

cbuffer WarpCb : register(b0) {
    uint2  gOutSize;    // Full output resolution (e.g. 2560 x 1440)
    uint2  gHalfSize;   // d2 resolution (e.g. 768 x 432 at 60% flow scale, or 640 x 360 at 50%)
    float2 gFlowScale;  // Scale from flow-grid full-res (2*gHalfSize) to gOutSize (e.g. 2560/1536)
    float  gTParam;     // Target interpolation time t in [0, 1] (0.0 on pre-perf-patch -> defaults to 0.5)
    float  _pad;
};

Texture2D<float4>           gPrevRgb     : register(t0);
Texture2D<float4>           gCurRgb      : register(t1);
Texture2DArray<float16_t4>  gPacked2     : register(t2); // 2 slices: [f01*2, f10*2], [mask_2, res_2.rgb]
Texture2DArray<float16_t4>  gUpMask      : register(t3); // 9 slices (36ch): k*4 + sy*2 + sx
RWTexture2D<unorm float4>   gOutRgba     : register(u0);
SamplerState                gLinearClamp : register(s0);

[numthreads(8, 8, 1)]
void CS_ConvexUpsampleAndWarp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gOutSize.x || tid.y >= gOutSize.y) return;

    // Map full-res output pixel to flow-grid full-res (2 * gHalfSize)
    const uint2 flowFull = gHalfSize * 2u;
    const float2 fPos = (float2(tid.xy) + 0.5f) * (float2(flowFull) / float2(gOutSize)) - 0.5f;
    const int2 flowPx = clamp(int2(round(fPos)), int2(0, 0), int2(flowFull) - 1);

    const int2 base2 = flowPx >> 1;    // pixel in gHalfSize
    const uint sx = (uint)(flowPx.x & 1);
    const uint sy = (uint)(flowPx.y & 1);
    const uint subLane = sy * 2u + sx; // 0..3 -> exact lane in slice k of gUpMask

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

    // 3x3 convex combination (zero-padded at border, matching PyTorch F.unfold padding=1)
    const int2 halfSz = (int2)gHalfSize;
    float4 acc0 = 0.0f; // [f01.xy, f10.xy] in flowFull pixel units at t=0.5
    float4 acc1 = 0.0f; // [mask_logit, res.rgb]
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

    const float2 invOut = 1.0f / float2(gOutSize);
    const float  maskLogit = acc1.x;
    const float  maskSig = SigmoidF(maskLogit);

#if OSFG_IFRNET_DEBUG_MODE == 1
    // Raw midpoint (t=0.5) flow & warp error, independent of gTParam
    const float2 f01Mid = acc0.xy * gFlowScale;
    const float2 f10Mid = acc0.zw * gFlowScale;
    const float3 wAMid = gPrevRgb.SampleLevel(gLinearClamp, (float2(tid.xy) + 0.5f + f01Mid) * invOut, 0).rgb;
    const float3 wBMid = gCurRgb.SampleLevel(gLinearClamp,  (float2(tid.xy) + 0.5f + f10Mid) * invOut, 0).rgb;
    const float3 dMid = abs(wAMid - wBMid);
    const float  errMid = (dMid.r + dMid.g + dMid.b) * (1.0f / 3.0f);

    const uint halfW = gOutSize.x >> 1;
    const uint halfH = gOutSize.y >> 1;
    float3 dbg;
    if (tid.x < halfW) {
        // Left half: sample full-screen f01 flow scaled onto [0..1]
        // R = +dx, G = +dy, B = magnitude; neutral gray (0.5, 0.5, 0) = zero flow
        const float2 fx = clamp(f01Mid * (1.0f / 32.0f), -1.0f, 1.0f);
        const float  mag = saturate(length(f01Mid) * (1.0f / 48.0f));
        dbg = float3(0.5f + 0.5f * fx.x, 0.5f + 0.5f * fx.y, mag);
    } else if (tid.y < halfH) {
        // Top-right: visibility mask sigmoid (0=black/B, 0.5=gray, 1=white/A)
        dbg = maskSig.xxx;
    } else {
        // Bottom-right: photometric alignment error * 4 (black=aligned, bright=mismatch)
        const float e = saturate(errMid * 4.0f);
        dbg = float3(e, e * 0.6f, e * 0.2f);
    }
    // Thin white crosshair separating panels
    if (tid.x == halfW || (tid.x >= halfW && tid.y == halfH)) {
        dbg = float3(1.0f, 1.0f, 1.0f);
    }
    gOutRgba[tid.xy] = float4(dbg, 1.0f);
    return;
#endif

    // Scale cached midpoint flow (t=0.5) to requested time t
    const float tClamped = (gTParam > 0.001f) ? saturate(gTParam) : 0.5f;
    const float sA = 2.0f * tClamped;
    const float sB = 2.0f * (1.0f - tClamped);

    const float2 f01 = acc0.xy * gFlowScale * sA;
    const float2 f10 = acc0.zw * gFlowScale * sB;
    const float3 resFull = acc1.yzw;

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

    const float wa = maskSig * (1.0f - tClamped);
    const float wb = (1.0f - maskSig) * tClamped;
    const float blendA = wa / max(wa + wb, 1e-5f);

    const float3 outRgb = saturate(wA * blendA + wB * (1.0f - blendA) + resGated);
    gOutRgba[tid.xy] = float4(outRgb, 1.0f);
}
