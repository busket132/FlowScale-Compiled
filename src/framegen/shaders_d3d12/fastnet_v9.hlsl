// OSFG v4 / FlowFastNet (FSNW v9) — iGPU-first Decoder Compute Shaders (D3D12 cs_6_2 FP16).
// Designed for Intel Iris Xe (Gen12) at 50% (720p) and 75% (1080p) flow resolution:
//   - Zero MoE, zero d32, fused BuildInput+InProj and fused DW+PW+Res+Out1x1
//   - Strictly low-register (< 56 VGPRs, zero GRF spilling)
//   - Exact 1:1 math parity with FlowFastNet in train_triplets.py
#include "ifrnet_common.hlsli"

cbuffer DecCb : register(b0) {
    uint2 gSize;        // Current level W, H
    uint2 gPrevSize;    // Coarser level W, H (for upsampling prior/ctx)
    uint  gInCh;        // Logical input channels (d16: 99, d8: 86, d4: 70)
    uint  gMidCh;       // cmid (d16: 32, d8: 32, d4: 24)
    uint  gOutCh;       // cout (21 = f01(2)+f10(2)+mask(1)+ctx(16))
    uint  gFeatCh;      // Encoder feature channels at this level (d16: 40, d8: 32, d4: 24)
    uint  gCtxInCh;     // Upsampled context channels from coarser level (d8/d4: 16)
    uint  gDwDilation;  // 2 for d16, 1 for d8/d4
    uint  gOutKernel;   // 3 for d16 (runs CS_IFRDec_Out next), 1 for d8/d4 (fused in CS_FastDec_DwPwOut)
    uint  gBaseLayer;   // Layer index of in_proj (d16: 3, d8: 7, d4: 11)
    uint  gMoeOffset;   // Unused in v9
    float gTParam;      // Interpolation time t in (0, 1)
    uint  gLevelFlags;  // bit0: isTop (d16, no prior_up), bit3: isLite (8u)
    uint  _pad;
};

StructuredBuffer<float16_t4> gWeights      : register(t0);
StructuredBuffer<uint>       gLayerOffsets : register(t1);
Texture2DArray<float16_t4>   gFa           : register(t3); // Encoder features A at this level
Texture2DArray<float16_t4>   gFb           : register(t4); // Encoder features B at this level
Texture2DArray<float16_t4>   gPrevOut      : register(t5); // Coarser decoder output [p(5), ctx(16)]
Texture2DArray<float16_t4>   gAuxIn0       : register(t6); // Stage intermediate input (decH)
Texture2DArray<float16_t4>   gAuxIn1       : register(t7); // Stage intermediate input (priorUp)

RWTexture2DArray<float16_t4> gOut0         : register(u0); // Primary output (decH / decHR / decOut)
RWTexture2DArray<float16_t4> gOut1         : register(u1); // Secondary output (priorUp for d8/d4)

SamplerState gLinearClamp : register(s0);

// Shared tile for 3x3 depthwise convolution (10x10 for dil=1, 12x12 for dil=2)
#ifdef XE_SLICES
// One plane per FP16 vec4. All 64 lanes populate halo + center before one barrier.
#ifdef XE_COARSE_DW
#define XE_DIL 2u
#define XE_SIDE 12u
#else
#define XE_DIL 1u
#define XE_SIDE 10u
#endif
groupshared float16_t4 xeDw[XE_SLICES][XE_SIDE][XE_SIDE];
#else
groupshared float16_t4 gsFastDwTile[12][12];
#endif

// ---------------------------------------------------------------------------
// Entry 1: CS_FastDec16_In
//   Fused d16 BuildInput [fa16(40), fb16(40), corr_d1(9), corr_d3(9), t(1)] (99ch = 25 slices)
//   + in_proj PW1x1 (99 -> 32, 8 slices) + LeakyReLU(0.1) -> gOut0 (decH).
//   Eliminates decIn texture and 1 dispatch + barrier; ~50 VGPRs, zero spilling.
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_FastDec16_In(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 p = int2(tid.xy);
    const int2 sz = (int2)gSize;
    const uint base = gLayerOffsets[gBaseLayer + 0u];
    const uint wStart = base + 8u; // mslices = 8 (32ch)
    const uint islices = 25u;      // ceil(99 / 4) = 25

    float16_t4 acc[8];
    [unroll]
    for (uint os0 = 0; os0 < 8u; ++os0) {
        acc[os0] = gWeights[base + os0];
    }

    // 1) Stream fa16 (slices 0..9) and fb16 (slices 10..19) directly into acc[0..7]
    //    while accumulating L2 norms and center dot product.
    float16_t4 faNorm[10];
    float sqA = 0.0f;
    float sqB0 = 0.0f;
    float dotCenter = 0.0f;

    [unroll]
    for (uint s = 0; s < 10u; ++s) {
        float16_t4 a = gFa.Load(int4(p.x, p.y, (int)s, 0));
        float16_t4 b = gFb.Load(int4(p.x, p.y, (int)s, 0));
        faNorm[s] = a;
        float4 af = float4(a);
        float4 bf = float4(b);
        sqA += dot(af, af);
        sqB0 += dot(bf, bf);
        dotCenter += dot(af, bf);

        [unroll]
        for (uint os = 0; os < 8u; ++os) {
            uint ocBase = os * 4u;
            acc[os].x += dot(a, gWeights[wStart + (ocBase + 0u) * islices + s])
                       + dot(b, gWeights[wStart + (ocBase + 0u) * islices + (10u + s)]);
            acc[os].y += dot(a, gWeights[wStart + (ocBase + 1u) * islices + s])
                       + dot(b, gWeights[wStart + (ocBase + 1u) * islices + (10u + s)]);
            acc[os].z += dot(a, gWeights[wStart + (ocBase + 2u) * islices + s])
                       + dot(b, gWeights[wStart + (ocBase + 2u) * islices + (10u + s)]);
            acc[os].w += dot(a, gWeights[wStart + (ocBase + 3u) * islices + s])
                       + dot(b, gWeights[wStart + (ocBase + 3u) * islices + (10u + s)]);
        }
    }

    const float invA = rsqrt(sqA + 1e-4f);
    const float16_t invAh = (float16_t)invA;
    [unroll]
    for (uint sn = 0; sn < 10u; ++sn) {
        faNorm[sn] *= invAh;
    }
    const float corrCenter = dotCenter * invA * rsqrt(sqB0 + 1e-4f);

    // 2) Compute 18 local correlations (d=1 and d=3, 3x3 each) + t -> pack into 5 vec4h (slices 20..24)
    float16_t4 tail[5];
    [unroll]
    for (uint ti = 0; ti < 5u; ++ti) {
        tail[ti] = (float16_t4)0.0h;
    }

    static const int kDils[2] = { 1, 3 };
    uint cIdx = 0u;
    [unroll]
    for (uint di = 0; di < 2u; ++di) {
        int dil = kDils[di];
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                float val;
                if (dx == 0 && dy == 0) {
                    val = corrCenter;
                } else {
                    int2 q = clamp(p + int2(dx * dil, dy * dil), int2(0, 0), sz - 1);
                    float sqB = 0.0f;
                    float dotAB = 0.0f;
                    [unroll]
                    for (uint sc = 0; sc < 10u; ++sc) {
                        float16_t4 bv = gFb.Load(int4(q.x, q.y, (int)sc, 0));
                        float4 bvf = float4(bv);
                        sqB += dot(bvf, bvf);
                        dotAB += (float)dot(faNorm[sc], bv);
                    }
                    val = dotAB * rsqrt(sqB + 1e-4f);
                }
                tail[cIdx >> 2u][cIdx & 3u] = (float16_t)val;
                ++cIdx;
            }
        }
    }
    tail[4].z = (float16_t)gTParam;
    tail[4].w = (float16_t)0.0h;

    // 3) Accumulate slices 20..24 into acc[0..7]
    [unroll]
    for (uint ts = 0; ts < 5u; ++ts) {
        uint isl = 20u + ts;
        float16_t4 xv = tail[ts];
        [unroll]
        for (uint os = 0; os < 8u; ++os) {
            uint ocBase = os * 4u;
            acc[os].x += dot(xv, gWeights[wStart + (ocBase + 0u) * islices + isl]);
            acc[os].y += dot(xv, gWeights[wStart + (ocBase + 1u) * islices + isl]);
            acc[os].z += dot(xv, gWeights[wStart + (ocBase + 2u) * islices + isl]);
            acc[os].w += dot(xv, gWeights[wStart + (ocBase + 3u) * islices + isl]);
        }
    }

    [unroll]
    for (uint os2 = 0; os2 < 8u; ++os2) {
        gOut0[uint3(tid.xy, os2)] = LeakyRelu01(acc[os2]);
    }
}

// ---------------------------------------------------------------------------
// Entry 2: CS_FastDecLvl_In
//   Fused d8 / d4 BuildInput [wfa, wfb, ctx_up(16), prior_up(5), t(1)] + in_proj + LeakyReLU(0.1).
//   Writes decH to gOut0 and priorUp (2 slices) to gOut1. ~28 VGPRs, zero spilling.
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_FastDecLvl_In(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const float2 invDst = 1.0f / float2(gSize);
    const float2 uv = (float2(tid.xy) + 0.5f) * invDst;
    const float2 flowRatio = float2(gSize) / float2(max(gPrevSize, uint2(1, 1)));

    // Upsample prior [f01(2), f10(2), mask(1)] from gPrevOut slices 0..1
    float4 p0 = float4(gPrevOut.SampleLevel(gLinearClamp, float3(uv, 0.0f), 0));
    float4 p1 = float4(gPrevOut.SampleLevel(gLinearClamp, float3(uv, 1.0f), 0));
    float2 f01 = p0.xy * flowRatio;
    float2 f10 = p0.zw * flowRatio;
    float  msk = p1.x;

    // Save upsampled prior for residual add in CS_FastDec_DwPwOut
    gOut1[uint3(tid.xy, 0)] = float16_t4(float4(f01, f10));
    gOut1[uint3(tid.xy, 1)] = float16_t4((float16_t)msk, (float16_t)0.0h, (float16_t)0.0h, (float16_t)0.0h);

    const uint base = gLayerOffsets[gBaseLayer + 0u];
#ifdef XE_SLICES
    const uint islices = 2u * XE_SLICES + 6u;
    const uint mslices = XE_SLICES;
    const uint featSlices = XE_SLICES;
    const uint ctxSlices = 4u;
#else
    const uint islices = (gInCh + 3u) / 4u;  // 22 (d8) or 18 (d4)
    const uint mslices = gMidCh / 4u;        // 8 (d8) or 6 (d4)
    const uint featSlices = gFeatCh / 4u;    // 8 (d8) or 6 (d4)
    const uint ctxSlices = gCtxInCh / 4u;    // 4 (16ch)
#endif
    const uint wStart = base + mslices;

    float16_t4 acc[8];
    for (uint os0 = 0; os0 < mslices; ++os0) {
        acc[os0] = gWeights[base + os0];
    }

    const float2 uvA = (float2(tid.xy) + 0.5f + f01) * invDst;
    const float2 uvB = (float2(tid.xy) + 0.5f + f10) * invDst;

    // 1) Stream wfa (0..featSlices-1) and wfb (featSlices..2*featSlices-1)
    for (uint s = 0; s < featSlices; ++s) {
        float16_t4 va = gFa.SampleLevel(gLinearClamp, float3(uvA, (float)s), 0);
        float16_t4 vb = gFb.SampleLevel(gLinearClamp, float3(uvB, (float)s), 0);
        for (uint os = 0; os < mslices; ++os) {
            uint ocBase = os * 4u;
            acc[os].x += dot(va, gWeights[wStart + (ocBase + 0u) * islices + s])
                       + dot(vb, gWeights[wStart + (ocBase + 0u) * islices + (featSlices + s)]);
            acc[os].y += dot(va, gWeights[wStart + (ocBase + 1u) * islices + s])
                       + dot(vb, gWeights[wStart + (ocBase + 1u) * islices + (featSlices + s)]);
            acc[os].z += dot(va, gWeights[wStart + (ocBase + 2u) * islices + s])
                       + dot(vb, gWeights[wStart + (ocBase + 2u) * islices + (featSlices + s)]);
            acc[os].w += dot(va, gWeights[wStart + (ocBase + 3u) * islices + s])
                       + dot(vb, gWeights[wStart + (ocBase + 3u) * islices + (featSlices + s)]);
        }
    }

    // 2) Stream ctx_up (16ch = 4 slices) from gPrevOut slices 1..5
    const uint baseCtxSlice = featSlices * 2u;
    float4 prevLo = p1;
    for (uint cs = 0; cs < ctxSlices; ++cs) {
        float4 hi = float4(gPrevOut.SampleLevel(gLinearClamp, float3(uv, (float)(cs + 2u)), 0));
        float16_t4 cv = float16_t4(float4(prevLo.y, prevLo.z, prevLo.w, hi.x));
        prevLo = hi;
        uint isl = baseCtxSlice + cs;
        for (uint os = 0; os < mslices; ++os) {
            uint ocBase = os * 4u;
            acc[os].x += dot(cv, gWeights[wStart + (ocBase + 0u) * islices + isl]);
            acc[os].y += dot(cv, gWeights[wStart + (ocBase + 1u) * islices + isl]);
            acc[os].z += dot(cv, gWeights[wStart + (ocBase + 2u) * islices + isl]);
            acc[os].w += dot(cv, gWeights[wStart + (ocBase + 3u) * islices + isl]);
        }
    }

    // 3) Stream prior_up(5) + t(1) -> 2 tail slices
    const uint tailBase = baseCtxSlice + ctxSlices;
    const float16_t4 t0 = float16_t4(float4(f01, f10));
    const float16_t4 t1 = float16_t4((float16_t)msk, (float16_t)gTParam, (float16_t)0.0h, (float16_t)0.0h);
    for (uint os = 0; os < mslices; ++os) {
        uint ocBase = os * 4u;
        acc[os].x += dot(t0, gWeights[wStart + (ocBase + 0u) * islices + tailBase])
                   + dot(t1, gWeights[wStart + (ocBase + 0u) * islices + (tailBase + 1u)]);
        acc[os].y += dot(t0, gWeights[wStart + (ocBase + 1u) * islices + tailBase])
                   + dot(t1, gWeights[wStart + (ocBase + 1u) * islices + (tailBase + 1u)]);
        acc[os].z += dot(t0, gWeights[wStart + (ocBase + 2u) * islices + tailBase])
                   + dot(t1, gWeights[wStart + (ocBase + 2u) * islices + (tailBase + 1u)]);
        acc[os].w += dot(t0, gWeights[wStart + (ocBase + 3u) * islices + tailBase])
                   + dot(t1, gWeights[wStart + (ocBase + 3u) * islices + (tailBase + 1u)]);
    }

    for (uint os2 = 0; os2 < mslices; ++os2) {
        gOut0[uint3(tid.xy, os2)] = LeakyRelu01(acc[os2]);
    }
}

// ---------------------------------------------------------------------------
// Entry 3: CS_FastDec_DwPwOut
//   Fused DW3x3 (SLM 10x10 or 12x12) + PW1x1 + LeakyReLU(0.1) + residual (+ h).
//   - If gOutKernel != 1u (d16): writes (h + r) to gOut0 (decHR), then CS_IFRDec_Out runs 3x3 out_conv.
//   - If gOutKernel == 1u (d8/d4): fuses 1x1 out_conv + prior_up residual add and writes decOut directly!
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_FastDec_DwPwOut(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 sz = (int2)gSize;
#ifdef XE_SLICES
    const uint mslices = XE_SLICES;
    const uint dwBase = gLayerOffsets[gBaseLayer + 1u];
    const uint pwBase = gLayerOffsets[gBaseLayer + 2u];
    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = all(tid.xy < gSize);
    const int2 origin = int2(gid.xy) * 8 - int2(XE_DIL,XE_DIL);
    // Keep slice indices uniform across lanes for coalesced array texture reads.
    for (uint s = 0; s < XE_SLICES; ++s) {
        for (uint n = lid; n < XE_SIDE * XE_SIDE; n += 64u) {
            uint y = n / XE_SIDE;
            uint x = n - XE_SIDE * y;
            xeDw[s][y][x] = LoadZeroPad(gAuxIn0, origin + int2(x,y), s, sz);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    float16_t4 dwOut[XE_SLICES];
    if (inBounds) {
        [unroll]
        for (uint s = 0; s < XE_SLICES; ++s) {
            float16_t4 acc = gWeights[dwBase + s];
            uint wBase = dwBase + mslices + s * 9u;
            [unroll]
            for (uint ky = 0; ky < 3u; ++ky) {
                [unroll]
                for (uint kx = 0; kx < 3u; ++kx)
                    acc += xeDw[s][gtid.y + ky * XE_DIL][gtid.x + kx * XE_DIL] * gWeights[wBase + ky * 3u + kx];
            }
            dwOut[s] = acc;
        }
    }
#else
    const int dil = (int)gDwDilation;
    const uint dwBase = gLayerOffsets[gBaseLayer + 1u];
    const uint pwBase = gLayerOffsets[gBaseLayer + 2u];
    const uint mslices = gMidCh / 4u; // 8 (d16/d8) or 6 (d4)
    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = (tid.x < gSize.x && tid.y < gSize.y);

    const int2 groupOrigin = int2(gid.xy) * 8 - int2(dil, dil);
    const uint tileW = (uint)(8 + 2 * dil); // 10 for dil=1, 12 for dil=2
    const uint totalTexels = tileW * tileW;

    const uint tyA = lid / tileW;
    const uint txA = lid - tyA * tileW;
    const uint idxB = lid + 64u;
    const bool hasB = (idxB < totalTexels);
    const uint tyB = hasB ? (idxB / tileW) : 0u;
    const uint txB = hasB ? (idxB - tyB * tileW) : 0u;
    const uint idxC = lid + 128u;
    const bool hasC = (idxC < totalTexels);
    const uint tyC = hasC ? (idxC / tileW) : 0u;
    const uint txC = hasC ? (idxC - tyC * tileW) : 0u;

    float16_t4 dwOut[8];
    for (uint s = 0; s < mslices; ++s) {
        gsFastDwTile[tyA][txA] = LoadZeroPad(gAuxIn0, groupOrigin + int2((int)txA, (int)tyA), s, sz);
        if (hasB) gsFastDwTile[tyB][txB] = LoadZeroPad(gAuxIn0, groupOrigin + int2((int)txB, (int)tyB), s, sz);
        if (hasC) gsFastDwTile[tyC][txC] = LoadZeroPad(gAuxIn0, groupOrigin + int2((int)txC, (int)tyC), s, sz);
        GroupMemoryBarrierWithGroupSync();

        if (inBounds) {
            float16_t4 acc = gWeights[dwBase + s];
            uint wBase = dwBase + mslices + s * 9u;
            [unroll]
            for (int ky = 0; ky < 3; ++ky) {
                uint ty = gtid.y + (uint)(ky * dil);
                [unroll]
                for (int kx = 0; kx < 3; ++kx) {
                    uint tx = gtid.x + (uint)(kx * dil);
                    acc += gsFastDwTile[ty][tx] * gWeights[wBase + (uint)(ky * 3 + kx)];
                }
            }
            dwOut[s] = acc;
        }
        GroupMemoryBarrierWithGroupSync();
    }

#endif
    if (!inBounds) return;

    float16_t4 hr[8];
    for (uint os = 0; os < mslices; ++os) {
        float16_t4 acc = gWeights[pwBase + os];
        [unroll]
        for (uint lane = 0; lane < 4u; ++lane) {
            uint oc = os * 4u + lane;
            uint wBase = pwBase + mslices + oc * mslices;
            float16_t sum = 0.0h;
            for (uint isl = 0; isl < mslices; ++isl) {
                sum += dot(dwOut[isl], gWeights[wBase + isl]);
            }
            acc[lane] += sum;
        }
#ifdef XE_SLICES
        hr[os] = LeakyRelu01(acc) + xeDw[os][gtid.y + XE_DIL][gtid.x + XE_DIL];
#else
        hr[os] = LeakyRelu01(acc) + gAuxIn0.Load(int4(tid.xy, (int)os, 0));
#endif
    }

#ifdef XE_COARSE_DW
    // d16/d32 feed a separate 3x3 convolution. No prior is added here.
    [unroll]
    for (uint j = 0; j < XE_SLICES; ++j) gOut0[uint3(tid.xy, j)] = hr[j];
#else
#ifdef XE_SLICES
    // d4 and d8 always use the 21-channel 1x1 output with a prior.
    const uint outChannels = 21u;
#else
    const uint outChannels = gOutCh;
    if (gOutKernel != 1u) {
        for (uint os2 = 0; os2 < mslices; ++os2) {
            gOut0[uint3(tid.xy, os2)] = hr[os2];
        }
        return;
    }

#endif
    // Fused 1x1 out_conv (32/24 -> 21, 6 slices) + upsampled prior residual add
    const uint outBase = gLayerOffsets[gBaseLayer + 3u];
    const uint oslices = (outChannels + 3u) / 4u; // 6 for 21ch
    float4 prior0 = 0.0f;
    float  priorMask = 0.0f;
    if ((gLevelFlags & 1u) == 0u) {
        prior0    = float4(gAuxIn1.Load(int4(tid.xy, 0, 0)));
        priorMask = (float)gAuxIn1.Load(int4(tid.xy, 1, 0)).x;
    }

    for (uint os3 = 0; os3 < oslices; ++os3) {
        float4 acc = float4(gWeights[outBase + os3]);
        [unroll]
        for (uint lane = 0; lane < 4u; ++lane) {
            uint oc = os3 * 4u + lane;
            if (oc < outChannels) {
                uint wBase = outBase + oslices + oc * mslices;
                float16_t sum = 0.0h;
                for (uint isl = 0; isl < mslices; ++isl) {
                    sum += dot(hr[isl], gWeights[wBase + isl]);
                }
                acc[lane] += (float)sum;
            }
        }
        if ((gLevelFlags & 1u) == 0u) {
            if (os3 == 0u) acc += prior0;
            if (os3 == 1u) acc.x += priorMask;
        }
        gOut0[uint3(tid.xy, os3)] = float16_t4(acc);
    }
#endif // XE_COARSE_DW
}
