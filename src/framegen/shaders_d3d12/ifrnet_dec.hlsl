// OSFG / FlowIFRNet & FlowIFRNetLite — Multi-scale IFR Decoder in D3D12 cs_6_2 FP16.
// Optimized for Intel Iris Xe / low-bandwidth GPUs (exact 1:1 math parity with PyTorch):
//   - Dynamic featSlices (12 for v7 48ch, 10 for v8 40ch) in CS_BuildInputD32 & CS_BuildInputLevel
//   - CS_IFRDec_InProj: inverted loop (loads each input slice ONCE instead of mslices times)
//   - CS_IFRDec_DwMoe & CS_IFRDec_Dw2Pw2Res: groupshared 10x10 / 12x12 tiling
//   - FSNW v8 (gLevelFlags & 8u): single-block IFRDecBlockLite adds residual (+ h) right inside CS_IFRDec_DwMoe
//     and reads out_conv from gBaseLayer + 3 in CS_IFRDec_Out (skipping CS_IFRDec_Dw2Pw2Res completely!).
#include "ifrnet_common.hlsli"

cbuffer DecCb : register(b0) {
    uint2 gSize;        // Current level W, H
    uint2 gPrevSize;    // Coarser level W, H (for upsampling prior/ctx)
    uint  gInCh;        // Logical input channels
    uint  gMidCh;       // cmid (v7: 48..16; v8: 40, 32, 24, 20)
    uint  gOutCh;       // cout (v7: 37..44; v8: 29, 29, 21, 21)
    uint  gFeatCh;      // Encoder feature channels at this level (v7: 48..16; v8: 40, 40, 32, 24)
    uint  gCtxInCh;     // Upsampled context channels from coarser level
    uint  gDwDilation;  // 2 for d32/d16, 1 for d8/d4/d2
    uint  gOutKernel;   // 3 for d32/d16, 1 for d8/d4/d2
    uint  gBaseLayer;   // Layer index of in_proj for this block
    uint  gMoeOffset;   // Offset in gActiveMoe
    float gTParam;      // Interpolation time t in (0, 1)
    uint  gLevelFlags;  // bit0: isD32, bit1: isD16 (warped corr), bit2: isD2 (v7 final split), bit3: isLite (v8)
    uint  _pad;
};

StructuredBuffer<float16_t4> gWeights      : register(t0);
StructuredBuffer<uint>       gLayerOffsets : register(t1);
StructuredBuffer<float16_t4> gActiveMoe    : register(t2);

Texture2DArray<float16_t4>   gFa           : register(t3); // Encoder features A at this level
Texture2DArray<float16_t4>   gFb           : register(t4); // Encoder features B at this level
Texture2DArray<float16_t4>   gPrevOut      : register(t5); // Coarser decoder output [p(5), ctx(...)]
Texture2DArray<float16_t4>   gAuxIn0       : register(t6); // Stage intermediate input 0 (assembled / h)
Texture2DArray<float16_t4>   gAuxIn1       : register(t7); // Stage intermediate input 1 (dw / r / prior_up)

RWTexture2DArray<float16_t4> gOut0         : register(u0); // Primary output
RWTexture2DArray<float16_t4> gOut1         : register(u1); // Optional secondary output (prior_up / up_mask)

SamplerState gLinearClamp : register(s0);

// Compile-time constants apply AFTER cbuffer declarations (unchanged register ABI).
#ifdef XE_COARSE_LEVEL
#define gFeatCh 40u
#define gMidCh 32u
#define gOutCh 21u
#define gOutKernel 3u
#define gCtxInCh 16u
#if XE_COARSE_LEVEL == 32
#define gInCh 117u
#define gLevelFlags 9u
#else
#define gInCh 111u
#define gLevelFlags 10u
#endif
#endif

// Shared tile for 3x3 depthwise convolution (8x8 + 2*dil halo: 10x10 for dil=1, 12x12 for dil=2)
groupshared float16_t4 gsDwTile[12][12];

// ---------------------------------------------------------------------------
// Pass A1: Assemble d32 input [fa32(featCh), fb32(featCh), corr_d1,2,4,8(36), t(1)]
//   v7: 48+48+36+1 = 133ch (34 slices, featSlices = 12)
//   v8: 40+40+36+1 = 117ch (30 slices, featSlices = 10)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_BuildInputD32(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 p = int2(tid.xy);
    const int2 sz = (int2)gSize;
    const uint featSlices = gFeatCh / 4u; // 12 (v7) or 10 (v8)

    float4 fa[12];
    float4 fbCenter[12];
    float sqA = 0.0f;
    float sqB0 = 0.0f;
    for (uint s = 0; s < featSlices; ++s) {
        float16_t4 a = gFa.Load(int4(p.x, p.y, (int)s, 0));
        float16_t4 b = gFb.Load(int4(p.x, p.y, (int)s, 0));
        gOut0[uint3(tid.xy, s)]              = a;
        gOut0[uint3(tid.xy, featSlices + s)] = b;
        fa[s] = float4(a);
        fbCenter[s] = float4(b);
        sqA  += dot(fa[s], fa[s]);
        sqB0 += dot(fbCenter[s], fbCenter[s]);
    }
    float invA = rsqrt(sqA + 1e-4f);
    float dotCenter = 0.0f;
    for (uint s = 0; s < featSlices; ++s) {
        fa[s] *= invA;
        dotCenter += dot(fa[s], fbCenter[s]);
    }
    const float corrCenter = dotCenter * rsqrt(sqB0 + 1e-4f);

    // 36 correlation channels (d=1, 2, 4, 8) + 1 t channel = 37ch -> 10 slices starting at featSlices*2
    float corrBuf[40];
    [unroll]
    for (uint i = 0; i < 40; ++i) corrBuf[i] = 0.0f;

    static const int kDils[4] = { 1, 2, 4, 8 };
    uint cIdx = 0;
    [unroll]
    for (uint di = 0; di < 4; ++di) {
        int dil = kDils[di];
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    corrBuf[cIdx++] = corrCenter;
                } else {
                    int2 q = clamp(p + int2(dx * dil, dy * dil), int2(0, 0), sz - 1);
                    float sqB = 0.0f;
                    float dotAB = 0.0f;
                    for (uint s = 0; s < featSlices; ++s) {
                        float4 bv = float4(gFb.Load(int4(q.x, q.y, (int)s, 0)));
                        sqB += dot(bv, bv);
                        dotAB += dot(fa[s], bv);
                    }
                    corrBuf[cIdx++] = dotAB * rsqrt(sqB + 1e-4f);
                }
            }
        }
    }
    corrBuf[36] = gTParam;

    const uint corrBaseSlice = featSlices * 2u;
    [unroll]
    for (uint cs = 0; cs < 10; ++cs) {
        gOut0[uint3(tid.xy, corrBaseSlice + cs)] = float16_t4(
            (float16_t)corrBuf[cs * 4 + 0],
            (float16_t)corrBuf[cs * 4 + 1],
            (float16_t)corrBuf[cs * 4 + 2],
            (float16_t)corrBuf[cs * 4 + 3]
        );
    }
}

// ---------------------------------------------------------------------------
// Pass A2: Assemble d16 / d8 / d4 / d2 input:
//   [wfa(featCh), wfb(featCh), ctx_up(ctxInCh), prior_up(5), t(1), (optional corr_w(9) for d16)]
//   Also writes prior_up [f01.xy, f10.xy] (slice 0) and [mask, 0, 0, 0] (slice 1) to gOut1 for residual add.
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_BuildInputLevel(uint3 tid : SV_DispatchThreadID) {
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

    // Save upsampled prior for final residual add in CS_IFRDec_Out
    gOut1[uint3(tid.xy, 0)] = float16_t4(float4(f01, f10));
    gOut1[uint3(tid.xy, 1)] = float16_t4((float16_t)msk, (float16_t)0.0h, (float16_t)0.0h, (float16_t)0.0h);

    const uint featSlices = gFeatCh / 4u;
    const float2 uvA = (float2(tid.xy) + 0.5f + f01) * invDst;
    const float2 uvB = (float2(tid.xy) + 0.5f + f10) * invDst;

    const bool isD16 = ((gLevelFlags & 2u) != 0u);

    // 1) wfa (featSlices), 2) wfb (featSlices) — cache on d16 to avoid redundant SampleLevel calls
    float4 na[12];
    float4 fbCenter[12];
    float sqA = 0.0f;
    float sqB0 = 0.0f;
    for (uint s = 0; s < featSlices; ++s) {
        float16_t4 va = gFa.SampleLevel(gLinearClamp, float3(uvA, (float)s), 0);
        float16_t4 vb = gFb.SampleLevel(gLinearClamp, float3(uvB, (float)s), 0);
        gOut0[uint3(tid.xy, s)]              = va;
        gOut0[uint3(tid.xy, featSlices + s)] = vb;
        if (isD16) {
            float4 fa4 = float4(va);
            float4 fb4 = float4(vb);
            na[s] = fa4;
            fbCenter[s] = fb4;
            sqA  += dot(fa4, fa4);
            sqB0 += dot(fb4, fb4);
        }
    }

    // 3) ctx_up (gCtxInCh channels): stored in gPrevOut starting at channel 5 (slice 1.yzw, slice 2..).
    const uint ctxSlices = gCtxInCh / 4u;
    const uint baseCtxSlice = featSlices * 2u;
    float4 prevLo = p1; // slice 1 already sampled above!
    for (uint cs = 0; cs < ctxSlices; ++cs) {
        float4 hi = float4(gPrevOut.SampleLevel(gLinearClamp, float3(uv, (float)(cs + 2u)), 0));
        gOut0[uint3(tid.xy, baseCtxSlice + cs)] = float16_t4(float4(prevLo.y, prevLo.z, prevLo.w, hi.x));
        prevLo = hi;
    }

    // 4) Tail: [f01.x, f01.y, f10.x, f10.y, mask, t, (optional 9 warped corr for d16)]
    const uint tailBase = baseCtxSlice + ctxSlices;
    gOut0[uint3(tid.xy, tailBase + 0)] = float16_t4(float4(f01, f10));

    if (!isD16) {
        // d8 / d4 / d2: only [mask, t, 0, 0]
        gOut0[uint3(tid.xy, tailBase + 1)] = float16_t4((float16_t)msk, (float16_t)gTParam, (float16_t)0.0h, (float16_t)0.0h);
    } else {
        // d16: [mask, t, corr0..corr8] = 11 floats -> 3 slices (tailBase + 1..3)
        float invA = rsqrt(sqA + 1e-4f);
        float dotCenter = 0.0f;
        for (uint s = 0; s < featSlices; ++s) {
            na[s] *= invA;
            dotCenter += dot(na[s], fbCenter[s]);
        }

        float c9[9];
        uint ci = 0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) {
                    c9[ci++] = dotCenter * rsqrt(sqB0 + 1e-4f);
                } else {
                    float2 uvBn = (float2(tid.xy) + 0.5f + f10 + float2((float)dx, (float)dy)) * invDst;
                    float sqB = 0.0f;
                    float d = 0.0f;
                    for (uint s = 0; s < featSlices; ++s) {
                        float4 bv = float4(gFb.SampleLevel(gLinearClamp, float3(uvBn, (float)s), 0));
                        sqB += dot(bv, bv);
                        d += dot(na[s], bv);
                    }
                    c9[ci++] = d * rsqrt(sqB + 1e-4f);
                }
            }
        }
        gOut0[uint3(tid.xy, tailBase + 1)] = float16_t4((float16_t)msk, (float16_t)gTParam, (float16_t)c9[0], (float16_t)c9[1]);
        gOut0[uint3(tid.xy, tailBase + 2)] = float16_t4((float16_t)c9[2], (float16_t)c9[3], (float16_t)c9[4], (float16_t)c9[5]);
        gOut0[uint3(tid.xy, tailBase + 3)] = float16_t4((float16_t)c9[6], (float16_t)c9[7], (float16_t)c9[8], (float16_t)0.0h);
    }
}

// ---------------------------------------------------------------------------
// Pass B1: IFRDecBlock / IFRDecBlockLite — in_proj (PW1x1 + LeakyReLU) -> writes h to gOut0
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_InProj(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const uint base = gLayerOffsets[gBaseLayer + 0];
    const uint islices = (gInCh + 3u) / 4u;
    const uint mslices = gMidCh / 4u;

    float16_t4 acc[12];
    for (uint os = 0; os < mslices; ++os) {
        acc[os] = gWeights[base + os];
    }

    const uint wStart = base + mslices;
    for (uint isl = 0; isl < islices; ++isl) {
        float16_t4 x = gAuxIn0.Load(int4(tid.xy, (int)isl, 0));
        for (uint os = 0; os < mslices; ++os) {
            uint ocBase = os * 4u;
            acc[os].x += dot(x, gWeights[wStart + (ocBase + 0u) * islices + isl]);
            acc[os].y += dot(x, gWeights[wStart + (ocBase + 1u) * islices + isl]);
            acc[os].z += dot(x, gWeights[wStart + (ocBase + 2u) * islices + isl]);
            acc[os].w += dot(x, gWeights[wStart + (ocBase + 3u) * islices + isl]);
        }
    }

    for (uint os2 = 0; os2 < mslices; ++os2) {
        gOut0[uint3(tid.xy, os2)] = LeakyRelu01(acc[os2]);
    }
}

// ---------------------------------------------------------------------------
// Pass B2: Fused DW3x3 (groupshared tiled, dil 1 or 2) + Active CondConv PW1x1 + LeakyReLU(0.1)
//   v7 (gLevelFlags & 8u == 0): writes r1 to gOut0.
//   v8 (gLevelFlags & 8u != 0): adds residual (+ h) right here and writes (h + r1) to gOut0!
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_DwMoe(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 sz = (int2)gSize;
    const int dil = (int)gDwDilation;
    const uint dwBase = gLayerOffsets[gBaseLayer + 1];
    const uint mslices = gMidCh / 4u;
    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = (tid.x < gSize.x && tid.y < gSize.y);
    const bool addResidual = ((gLevelFlags & 8u) != 0u);

    const int2 groupOrigin = int2(gid.xy) * 8 - int2(dil, dil);
    const uint tileW = (uint)(8 + 2 * dil); // 10 for dil=1, 12 for dil=2
    const uint totalTexels = tileW * tileW;

    float16_t4 dwOut[12]; // max mslices == 12 (48ch)
    for (uint s = 0; s < mslices; ++s) {
        for (uint idx = lid; idx < totalTexels; idx += 64u) {
            uint ty = idx / tileW;
            uint tx = idx - ty * tileW;
            gsDwTile[ty][tx] = LoadZeroPad(gAuxIn0, groupOrigin + int2((int)tx, (int)ty), s, sz);
        }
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
                    acc += gsDwTile[ty][tx] * gWeights[wBase + (uint)(ky * 3 + kx)];
                }
            }
            dwOut[s] = acc;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds) return;

    const uint moeBase = gMoeOffset;
    for (uint os = 0; os < mslices; ++os) {
        float16_t4 acc = gActiveMoe[moeBase + os];
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4u + lane;
            uint wBase = moeBase + mslices + oc * mslices;
            float16_t sum = 0.0h;
            for (uint isl = 0; isl < mslices; ++isl) {
                sum += dot(dwOut[isl], gActiveMoe[wBase + isl]);
            }
            acc[lane] += sum;
        }
        float16_t4 r = LeakyRelu01(acc);
        if (addResidual) {
            r += gAuxIn0.Load(int4(tid.xy, (int)os, 0));
        }
        gOut0[uint3(tid.xy, os)] = r;
    }
}

// ---------------------------------------------------------------------------
// Pass B3 (v7 only): Fused DW2 (groupshared 10x10 tiled, 3x3 d=1) + PW2 (1x1 + LeakyReLU) + Residual (+ h)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_Dw2Pw2Res(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 sz = (int2)gSize;
    const uint dw2Base = gLayerOffsets[gBaseLayer + 3];
    const uint pw2Base = gLayerOffsets[gBaseLayer + 4];
    const uint mslices = gMidCh / 4u;
    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = (tid.x < gSize.x && tid.y < gSize.y);

    const int2 groupOrigin = int2(gid.xy) * 8 - int2(1, 1);

    float16_t4 dwOut[12];
    for (uint s = 0; s < mslices; ++s) {
        for (uint idx = lid; idx < 100u; idx += 64u) {
            uint ty = idx / 10u;
            uint tx = idx - ty * 10u;
            gsDwTile[ty][tx] = LoadZeroPad(gAuxIn1, groupOrigin + int2((int)tx, (int)ty), s, sz);
        }
        GroupMemoryBarrierWithGroupSync();

        if (inBounds) {
            float4 acc = float4(gWeights[dw2Base + s]);
            uint wBase = dw2Base + mslices + s * 9u;
            [unroll]
            for (int ky = 0; ky < 3; ++ky) {
                [unroll]
                for (int kx = 0; kx < 3; ++kx) {
                    acc += float4(gsDwTile[gtid.y + (uint)ky][gtid.x + (uint)kx] * gWeights[wBase + (uint)(ky * 3 + kx)]);
                }
            }
            dwOut[s] = float16_t4(acc);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds) return;

    for (uint os = 0; os < mslices; ++os) {
        float4 acc = float4(gWeights[pw2Base + os]);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4u + lane;
            uint wBase = pw2Base + mslices + oc * mslices;
            float sum = 0.0f;
            for (uint isl = 0; isl < mslices; ++isl) {
                sum += (float)dot(dwOut[isl], gWeights[wBase + isl]);
            }
            acc[lane] += sum;
        }
        float16_t4 h = gAuxIn0.Load(int4(tid.xy, (int)os, 0));
        gOut0[uint3(tid.xy, os)] = h + LeakyRelu01(float16_t4(acc));
    }
}

// ---------------------------------------------------------------------------
// Pass B4: out_conv (Conv3x3 for d32/d16, PW1x1 for d8/d4/d2) + prior residual add.
//   v7: out_conv is at gBaseLayer + 5
//   v8 (gLevelFlags & 8u): out_conv is at gBaseLayer + 3
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_Out(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 sz = (int2)gSize;
    const uint outLayerOff = ((gLevelFlags & 8u) != 0u) ? 3u : 5u;
    const uint outBase = gLayerOffsets[gBaseLayer + outLayerOff];
    const uint mslices = gMidCh / 4u;
    const uint oslices = (gOutCh + 3u) / 4u;

    float4 prior0 = 0.0f;
    float  priorMask = 0.0f;
    if ((gLevelFlags & 1u) == 0u) {
        prior0    = float4(gAuxIn1.Load(int4(tid.xy, 0, 0)));
        priorMask = (float)gAuxIn1.Load(int4(tid.xy, 1, 0)).x;
    }

    // Inverted loop (isl outer, os inner) with FP16 accumulators: loads each
    // 3x3 patch ONCE instead of oslices times (8-10x fewer texture loads on d32/d16).
    float16_t4 outAcc[12];
    for (uint os0 = 0; os0 < oslices; ++os0) {
        outAcc[os0] = gWeights[outBase + os0];
    }

    if (gOutKernel == 1u) {
        for (uint isl = 0; isl < mslices; ++isl) {
            float16_t4 xv = gAuxIn0.Load(int4(tid.xy, (int)isl, 0));
            for (uint os = 0; os < oslices; ++os) {
                [unroll]
                for (uint lane = 0; lane < 4; ++lane) {
                    uint oc = os * 4u + lane;
                    if (oc < gOutCh) {
                        outAcc[os][lane] += dot(xv, gWeights[outBase + oslices + oc * mslices + isl]);
                    }
                }
            }
        }
    } else {
        for (uint isl = 0; isl < mslices; ++isl) {
            float16_t4 patch[9];
            [unroll]
            for (int ky = 0; ky < 3; ++ky) {
                [unroll]
                for (int kx = 0; kx < 3; ++kx) {
                    patch[ky * 3 + kx] = LoadZeroPad(gAuxIn0, int2(tid.xy) + int2(kx - 1, ky - 1), isl, sz);
                }
            }
            for (uint os = 0; os < oslices; ++os) {
                [unroll]
                for (uint lane = 0; lane < 4; ++lane) {
                    uint oc = os * 4u + lane;
                    if (oc < gOutCh) {
                        uint wBase = outBase + oslices + (oc * mslices + isl) * 9u;
                        float16_t sum = 0.0h;
                        [unroll]
                        for (uint k = 0; k < 9; ++k) {
                            sum += dot(patch[k], gWeights[wBase + k]);
                        }
                        outAcc[os][lane] += sum;
                    }
                }
            }
        }
    }

    for (uint os = 0; os < oslices; ++os) {
        float4 acc = float4(outAcc[os]);

        // Add upsampled flow/mask prior to channels 0..4 (for d16..d2)
        if ((gLevelFlags & 1u) == 0u) {
            if (os == 0u) acc += prior0;
            if (os == 1u) acc.x += priorMask;
        }

        if ((gLevelFlags & 4u) != 0u) {
            // v7 d2 final split:
            //   slice 0: [f01_2 * 2, f10_2 * 2] -> gOut0 slice 0
            //   slice 1: [mask_2, 0.20*tanh(res_2.rgb)] -> gOut0 slice 1
            //   slices 2..10: up_mask (36ch = 9 slices) -> gOut1 slices 0..8
            if (os == 0u) {
                gOut0[uint3(tid.xy, 0)] = float16_t4(acc * 2.0f);
            } else if (os == 1u) {
                float4 r = float4(acc.x, 0.20f * tanh(acc.y), 0.20f * tanh(acc.z), 0.20f * tanh(acc.w));
                gOut0[uint3(tid.xy, 1)] = float16_t4(r);
            } else {
                gOut1[uint3(tid.xy, os - 2u)] = float16_t4(acc);
            }
        } else {
            gOut0[uint3(tid.xy, os)] = float16_t4(acc);
        }
    }
}
