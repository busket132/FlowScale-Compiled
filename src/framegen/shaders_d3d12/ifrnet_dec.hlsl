// OSFG / FlowIFRNet — Multi-scale IFR Decoder (d32 -> d16 -> d8 -> d4 -> d2) in D3D12 cs_6_2 FP16.
// Exact 1:1 match with FlowIFRNet in train_triplets.py:
//   - L2-normalized dilated local_corr (d=1,2,4,8) at 1/32
//   - Warped local_corr at 1/16
//   - Bilinear flow_upsample_ratio + feature warp + residual IFRDecBlock
#include "ifrnet_common.hlsli"

cbuffer DecCb : register(b0) {
    uint2 gSize;        // Current level W, H
    uint2 gPrevSize;    // Coarser level W, H (for upsampling prior/ctx)
    uint  gInCh;        // Logical input channels (133, 143, 102, 78, 54)
    uint  gMidCh;       // cmid (48, 48, 32, 24, 16)
    uint  gOutCh;       // cout (37, 37, 29, 21, 44)
    uint  gFeatCh;      // Encoder feature channels at this level (48, 48, 32, 24, 16)
    uint  gCtxInCh;     // Upsampled context channels from coarser level (0, 32, 32, 24, 16)
    uint  gDwDilation;  // 2 for d32/d16, 1 for d8/d4/d2
    uint  gOutKernel;   // 3 for d32/d16, 1 for d8/d4/d2
    uint  gBaseLayer;   // L_D32_IN / L_D16_IN / L_D8_IN / L_D4_IN / L_D2_IN
    uint  gMoeOffset;   // MOE_OFF_D32 .. MOE_OFF_D2
    float gTParam;      // Interpolation time t in (0, 1)
    uint  gLevelFlags;  // bit0: isD32, bit1: isD16 (has warped corr), bit2: isD2 (final packed output)
    uint  _pad;
};

StructuredBuffer<float16_t4> gWeights      : register(t0);
StructuredBuffer<uint>       gLayerOffsets : register(t1);
StructuredBuffer<float16_t4> gActiveMoe    : register(t2);

Texture2DArray<float16_t4>   gFa           : register(t3); // Encoder features A at this level
Texture2DArray<float16_t4>   gFb           : register(t4); // Encoder features B at this level
Texture2DArray<float16_t4>   gPrevOut      : register(t5); // Coarser decoder output [p(5), ctx(...)]
Texture2DArray<float16_t4>   gAuxIn0       : register(t6); // Stage intermediate input 0 (assembled / h)
Texture2DArray<float16_t4>   gAuxIn1       : register(t7); // Stage intermediate input 1 (dw / r)

RWTexture2DArray<float16_t4> gOut0         : register(u0); // Primary output
RWTexture2DArray<float16_t4> gOut1         : register(u1); // Optional secondary output (prior_up / up_mask)

SamplerState gLinearClamp : register(s0);

// ---------------------------------------------------------------------------
// Pass A1: Assemble d32 input [fa32(48), fb32(48), corr_d1,2,4,8(36), t(1)] = 133ch (34 slices)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_BuildInputD32(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 p = int2(tid.xy);
    const int2 sz = (int2)gSize;
    const uint featSlices = 12; // 48ch

    float4 fa[12];
    float sqA = 0.0f;
    [unroll]
    for (uint s = 0; s < 12; ++s) {
        float16_t4 a = gFa.Load(int4(p.x, p.y, s, 0));
        float16_t4 b = gFb.Load(int4(p.x, p.y, s, 0));
        gOut0[uint3(tid.xy, s)]      = a;
        gOut0[uint3(tid.xy, 12 + s)] = b;
        fa[s] = float4(a);
        sqA += dot(fa[s], fa[s]);
    }
    float invA = rsqrt(sqA + 1e-4f);
    [unroll]
    for (uint s = 0; s < 12; ++s) fa[s] *= invA;

    // 36 correlation channels (d=1, 2, 4, 8) + 1 t channel = 37ch -> slices 24..33 (10 slices)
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
                int2 q = clamp(p + int2(dx * dil, dy * dil), int2(0, 0), sz - 1);
                float sqB = 0.0f;
                float dotAB = 0.0f;
                [unroll]
                for (uint s = 0; s < 12; ++s) {
                    float4 bv = float4(gFb.Load(int4(q.x, q.y, s, 0)));
                    sqB += dot(bv, bv);
                    dotAB += dot(fa[s], bv);
                }
                corrBuf[cIdx++] = dotAB * rsqrt(sqB + 1e-4f);
            }
        }
    }
    corrBuf[36] = gTParam;

    [unroll]
    for (uint cs = 0; cs < 10; ++cs) {
        gOut0[uint3(tid.xy, 24 + cs)] = float16_t4(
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

    // 1) wfa (featSlices), 2) wfb (featSlices)
    for (uint s = 0; s < featSlices; ++s) {
        gOut0[uint3(tid.xy, s)]              = gFa.SampleLevel(gLinearClamp, float3(uvA, (float)s), 0);
        gOut0[uint3(tid.xy, featSlices + s)] = gFb.SampleLevel(gLinearClamp, float3(uvB, (float)s), 0);
    }

    // 3) ctx_up (gCtxInCh channels): stored in gPrevOut starting at channel 5 (slice 1.yzw, slice 2..).
    //    Since all featCh and ctxInCh are multiples of 4, ctx_up starts at exact slice 2*featSlices!
    const uint ctxSlices = gCtxInCh / 4u;
    const uint baseCtxSlice = featSlices * 2u;
    for (uint cs = 0; cs < ctxSlices; ++cs) {
        // Channel 5 + cs*4 .. 5 + cs*4 + 3 spans gPrevOut slices (cs+1) and (cs+2)
        float4 lo = float4(gPrevOut.SampleLevel(gLinearClamp, float3(uv, (float)(cs + 1u)), 0));
        float4 hi = float4(gPrevOut.SampleLevel(gLinearClamp, float3(uv, (float)(cs + 2u)), 0));
        gOut0[uint3(tid.xy, baseCtxSlice + cs)] = float16_t4(float4(lo.y, lo.z, lo.w, hi.x));
    }

    // 4) Tail: [f01.x, f01.y, f10.x, f10.y, mask, t, (optional 9 warped corr for d16)]
    const uint tailBase = baseCtxSlice + ctxSlices;
    gOut0[uint3(tid.xy, tailBase + 0)] = float16_t4(float4(f01, f10));

    if ((gLevelFlags & 2u) == 0u) {
        // d8 / d4 / d2: only [mask, t, 0, 0]
        gOut0[uint3(tid.xy, tailBase + 1)] = float16_t4((float16_t)msk, (float16_t)gTParam, (float16_t)0.0h, (float16_t)0.0h);
    } else {
        // d16: [mask, t, corr0..corr8] = 11 floats -> 3 slices (tailBase + 1..3)
        float4 na[12];
        float sqA = 0.0f;
        [unroll]
        for (uint s = 0; s < 12; ++s) {
            float4 v = float4(gFa.SampleLevel(gLinearClamp, float3(uvA, (float)s), 0));
            na[s] = v;
            sqA += dot(v, v);
        }
        float invA = rsqrt(sqA + 1e-4f);
        [unroll]
        for (uint s = 0; s < 12; ++s) na[s] *= invA;

        float c9[9];
        uint ci = 0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                float2 uvBn = (float2(tid.xy) + 0.5f + f10 + float2((float)dx, (float)dy)) * invDst;
                float sqB = 0.0f;
                float d = 0.0f;
                [unroll]
                for (uint s = 0; s < 12; ++s) {
                    float4 bv = float4(gFb.SampleLevel(gLinearClamp, float3(uvBn, (float)s), 0));
                    sqB += dot(bv, bv);
                    d += dot(na[s], bv);
                }
                c9[ci++] = d * rsqrt(sqB + 1e-4f);
            }
        }
        gOut0[uint3(tid.xy, tailBase + 1)] = float16_t4((float16_t)msk, (float16_t)gTParam, (float16_t)c9[0], (float16_t)c9[1]);
        gOut0[uint3(tid.xy, tailBase + 2)] = float16_t4((float16_t)c9[2], (float16_t)c9[3], (float16_t)c9[4], (float16_t)c9[5]);
        gOut0[uint3(tid.xy, tailBase + 3)] = float16_t4((float16_t)c9[6], (float16_t)c9[7], (float16_t)c9[8], (float16_t)0.0h);
    }
}

// ---------------------------------------------------------------------------
// Pass B1: IFRDecBlock — in_proj (PW1x1 + LeakyReLU) -> writes h to gOut0
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_InProj(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const uint base = gLayerOffsets[gBaseLayer + 0];
    const uint islices = (gInCh + 3u) / 4u;
    const uint mslices = gMidCh / 4u;

    for (uint os = 0; os < mslices; ++os) {
        float4 acc = float4(gWeights[base + os]);
        for (uint isl = 0; isl < islices; ++isl) {
            float16_t4 x = gAuxIn0.Load(int4(tid.xy, (int)isl, 0));
            [unroll]
            for (uint lane = 0; lane < 4; ++lane) {
                uint oc = os * 4 + lane;
                uint wIdx = base + mslices + oc * islices + isl;
                acc[lane] += (float)dot(x, gWeights[wIdx]);
            }
        }
        gOut0[uint3(tid.xy, os)] = LeakyRelu01(float16_t4(acc));
    }
}

// ---------------------------------------------------------------------------
// Pass B2: IFRDecBlock — Fused DW3x3 (dilation 1 or 2) + Active CondConv PW1x1 + LeakyReLU(0.1)
// Reads h from gAuxIn0, writes r1 to gOut0.
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_DwMoe(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 sz = (int2)gSize;
    const int dil = (int)gDwDilation;
    const uint dwBase = gLayerOffsets[gBaseLayer + 1];
    const uint mslices = gMidCh / 4u;

    float16_t4 dwOut[12]; // max mslices == 12 (48ch)
    for (uint s = 0; s < mslices; ++s) {
        float4 acc = float4(gWeights[dwBase + s]);
        uint wBase = dwBase + mslices + s * 9;
        [unroll]
        for (int ky = 0; ky < 3; ++ky) {
            [unroll]
            for (int kx = 0; kx < 3; ++kx) {
                float16_t4 x = LoadZeroPad(gAuxIn0, int2(tid.xy) + int2((kx - 1) * dil, (ky - 1) * dil), s, sz);
                acc += float4(x * gWeights[wBase + (uint)(ky * 3 + kx)]);
            }
        }
        dwOut[s] = float16_t4(acc);
    }

    // Active per-frame blended CondConv 1x1 from gActiveMoe
    const uint moeBase = gMoeOffset;
    for (uint os = 0; os < mslices; ++os) {
        float4 acc = float4(gActiveMoe[moeBase + os]);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4 + lane;
            uint wBase = moeBase + mslices + oc * mslices;
            float sum = 0.0f;
            for (uint isl = 0; isl < mslices; ++isl) {
                sum += (float)dot(dwOut[isl], gActiveMoe[wBase + isl]);
            }
            acc[lane] += sum;
        }
        gOut0[uint3(tid.xy, os)] = LeakyRelu01(float16_t4(acc));
    }
}

// ---------------------------------------------------------------------------
// Pass B3: IFRDecBlock — Fused DW2 (3x3 d=1) + PW2 (1x1 + LeakyReLU) + Residual (+ h)
// Reads h from gAuxIn0, r1 from gAuxIn1, writes (h + r2) to gOut0.
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_Dw2Pw2Res(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 sz = (int2)gSize;
    const uint dw2Base = gLayerOffsets[gBaseLayer + 3];
    const uint pw2Base = gLayerOffsets[gBaseLayer + 4];
    const uint mslices = gMidCh / 4u;

    float16_t4 dwOut[12];
    for (uint s = 0; s < mslices; ++s) {
        float4 acc = float4(gWeights[dw2Base + s]);
        uint wBase = dw2Base + mslices + s * 9;
        [unroll]
        for (int ky = 0; ky < 3; ++ky) {
            [unroll]
            for (int kx = 0; kx < 3; ++kx) {
                float16_t4 x = LoadZeroPad(gAuxIn1, int2(tid.xy) + int2(kx - 1, ky - 1), s, sz);
                acc += float4(x * gWeights[wBase + (uint)(ky * 3 + kx)]);
            }
        }
        dwOut[s] = float16_t4(acc);
    }

    for (uint os = 0; os < mslices; ++os) {
        float4 acc = float4(gWeights[pw2Base + os]);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4 + lane;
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
// Pass B4: IFRDecBlock — out_conv (Conv3x3 for d32/d16, PW1x1 for d8/d4/d2) + prior residual add.
// Reads (h+r) from gAuxIn0, upsampled prior from gAuxIn1 (for d16..d2).
// For d32..d4: writes [p(5), ctx(...)] to gOut0.
// For d2 (gLevelFlags & 4): writes packed_2 [f01*2, f10*2, mask_2, res_2] (2 slices) to gOut0,
//                           and up_mask (36ch = 9 slices) to gOut1.
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_IFRDec_Out(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 sz = (int2)gSize;
    const uint outBase = gLayerOffsets[gBaseLayer + 5];
    const uint mslices = gMidCh / 4u;
    const uint oslices = (gOutCh + 3u) / 4u;

    float4 prior0 = 0.0f;
    float  priorMask = 0.0f;
    if ((gLevelFlags & 1u) == 0u) {
        prior0    = float4(gAuxIn1.Load(int4(tid.xy, 0, 0)));
        priorMask = (float)gAuxIn1.Load(int4(tid.xy, 1, 0)).x;
    }

    // Cache current pixel slices for fast 1x1 path
    float16_t4 center[12];
    if (gOutKernel == 1u) {
        for (uint isl = 0; isl < mslices; ++isl) {
            center[isl] = gAuxIn0.Load(int4(tid.xy, (int)isl, 0));
        }
    }

    for (uint os = 0; os < oslices; ++os) {
        float4 acc = float4(gWeights[outBase + os]);
        if (gOutKernel == 1u) {
            [unroll]
            for (uint lane = 0; lane < 4; ++lane) {
                uint oc = os * 4 + lane;
                if (oc < gOutCh) {
                    uint wBase = outBase + oslices + oc * mslices;
                    float sum = 0.0f;
                    for (uint isl = 0; isl < mslices; ++isl) {
                        sum += (float)dot(center[isl], gWeights[wBase + isl]);
                    }
                    acc[lane] += sum;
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
                [unroll]
                for (uint lane = 0; lane < 4; ++lane) {
                    uint oc = os * 4 + lane;
                    if (oc < gOutCh) {
                        uint wBase = outBase + oslices + (oc * mslices + isl) * 9;
                        float sum = 0.0f;
                        [unroll]
                        for (uint k = 0; k < 9; ++k) {
                            sum += (float)dot(patch[k], gWeights[wBase + k]);
                        }
                        acc[lane] += sum;
                    }
                }
            }
        }

        // Add upsampled flow/mask prior to channels 0..4 (for d16..d2)
        if ((gLevelFlags & 1u) == 0u) {
            if (os == 0u) acc += prior0;
            if (os == 1u) acc.x += priorMask;
        }

        if ((gLevelFlags & 4u) != 0u) {
            // d2 final split:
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
