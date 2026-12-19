// OSFG / FlowIFRNet — FUSED Convex 3x3 2x Upsampler + Soft-Occlusion Bidirectional Warp (D3D12 cs_6_2).

// Optimized drop-in for Intel Iris Xe / low-bandwidth GPUs (exact 1:1 math parity):

//   - Cooperatively caches gPacked2 (<= 7x7 tile) in groupshared memory (up to ~50x fewer gPacked2 loads)

//   - Evaluates 9-tap gUpMask softmax + 3x3 convex sum ONCE per unique flowFull pixel per 8x8 tile

//     (4x..7x fewer gUpMask loads & exp() calls at 35%..50% flow scale, zero C++ changes required!)

#include "ifrnet_common.hlsli"



cbuffer WarpCb : register(b0) {

    uint2  gOutSize;    // Full output resolution (e.g. 2560 x 1440)

    uint2  gHalfSize;   // d2 resolution (e.g. 768 x 432 at 60% flow scale, or 640 x 360 at 50%)

    float2 gFlowScale;  // Scale from flow-grid full-res (2*gHalfSize) to gOutSize (e.g. 2560/1536)

    float  gTParam;     // Target interpolation time t in [0, 1]

    float  _pad;

};



Texture2D&lt;float4&gt;           gPrevRgb     : register(t0);

Texture2D&lt;float4&gt;           gCurRgb      : register(t1);

Texture2DArray<float16_t4>  gPacked2     : register(t2); // 2 slices: [f01*2, f10*2], [mask_2, res_2.rgb]

Texture2DArray<float16_t4>  gUpMask      : register(t3); // 9 slices (36ch): k*4 + sy*2 + sx

RWTexture2D&lt;unorm float4&gt;   gOutRgba     : register(u0);

SamplerState                gLinearClamp : register(s0);



// Groupshared caches for fast convex 3x3 upsampling (total ~2.8 KB — zero occupancy penalty)

groupshared float16_t4 gsP0[7][7];   // gPacked2 slice 0 covering [minBase2 - 1 .. maxBase2 + 1]

groupshared float16_t4 gsP1[7][7];   // gPacked2 slice 1 covering [minBase2 - 1 .. maxBase2 + 1]

groupshared float4     gsAcc0[8][8]; // Upsampled [f01.xy, f10.xy] per unique flowPx in group

groupshared float4     gsAcc1[8][8]; // Upsampled [mask_logit, res.rgb] per unique flowPx in group



[numthreads(8, 8, 1)]

void CS_ConvexUpsampleAndWarp(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {

    const uint2 flowFull = gHalfSize * 2u;

    const float2 ratio = float2(flowFull) / float2(gOutSize);

    const int2 maxFlowCoord = int2(flowFull) - int2(1, 1);

    const int2 halfSz = (int2)gHalfSize;



    // Uniform group-wide bounds in flowFull and gHalfSize coordinates

    const int2 gOrigin = int2(gid.xy) * 8;

    const int2 gEnd    = min(gOrigin + int2(7, 7), int2(gOutSize) - int2(1, 1));



    const int2 minFlowPx = clamp(int2(round((float2(gOrigin) + 0.5f) * ratio - 0.5f)), int2(0, 0), maxFlowCoord);

    const int2 maxFlowPx = clamp(int2(round((float2(gEnd)    + 0.5f) * ratio - 0.5f)), int2(0, 0), maxFlowCoord);

    const int2 spanFlow  = maxFlowPx - minFlowPx + int2(1, 1);



    const int2 minBase2  = minFlowPx >> 1;

    const int2 maxBase2  = maxFlowPx >> 1;

    const int2 spanBase  = maxBase2 - minBase2 + int2(1, 1);



    // Always true whenever flow scale <= 100% (100% uniform across all 64 threads in the group)

    const bool useFastShared = (spanFlow.x >= 1 && spanFlow.y >= 1 &&

                                spanFlow.x <= 8 && spanFlow.y <= 8 &&

                                spanBase.x >= 1 && spanBase.y >= 1 &&

                                spanBase.x <= 5 && spanBase.y <= 5);



    const uint lid = gtid.y * 8u + gtid.x;

    const bool inBounds = (tid.x < gOutSize.x && tid.y < gOutSize.y);



    float4 acc0 = 0.0f;

    float4 acc1 = 0.0f;



    if (useFastShared) {

        // Step 1: Cooperative load of gPacked2 [minBase2 - 1 .. maxBase2 + 1] (<= 7x7 = 49 texels <= 64 threads)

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



        // Step 2: Evaluate 9-tap softmax + 3x3 convex sum ONCE per unique flowPx in this 8x8 tile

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



            int2 locB = b2 - minBase2; // offset into gsP0/gsP1 (shifted by +1 for border halo)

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



        // Direct fallback (only used if flow scale > 100%)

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



    // Scale cached midpoint flow (t=0.5) to requested time t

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



    // Fade residual gently toward real endpoints (1.0 at t=0.5, 0.0 at t=0 or t=1)

    const float midWeight = saturate(4.0f * tClamped * (1.0f - tClamped));

    const float3 diff = abs(wA - wB);

    const float err = (diff.r + diff.g + diff.b) * (1.0f / 3.0f);

    const float occ = SmoothstepF(0.03f, 0.14f, err);

    const float failFade = 1.0f - SmoothstepF(0.22f, 0.42f, err);

    const float3 resGated = resFull * (occ * failFade * midWeight);



    // Distance-aware visibility mask (exact sigmoid(maskLogit) at t=0.5)

    const float maskSig = SigmoidF(maskLogit);

    const float wa = maskSig * (1.0f - tClamped);

    const float wb = (1.0f - maskSig) * tClamped;

    const float blendA = wa / max(wa + wb, 1e-5f);



    const float3 outRgb = saturate(wA * blendA + wB * (1.0f - blendA) + resGated);

    gOutRgba[tid.xy] = float4(outRgb, 1.0f);

}

