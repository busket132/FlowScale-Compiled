// FlowScale MotionVerify V1.3.2 — D3D12 Compute Shaders (cs_6_2, -enable-16bit-types)
//
// Implements exact inference parity with FastNetMotion/motion.py:
//   - MotionInspector (24-ch per-candidate features -> 16-ch DW+DilDW+PW embedding
//     -> masked cross-candidate mean pooling -> 32->16->1 logit head -> Lo/Hi argmax)
//   - blend_from_candidates warp (no synth RGB residual; supports arbitrary t in (0, 1))
//
// Universal root signature:
//   b0:     MotionVerifyCb
//   t0..t7: SRVs (StructuredBuffers / Texture2D / Texture2DArray)
//   u0..u1: UAVs (RWTexture2DArray / RWTexture2D)
//   s0:     Linear Clamp Sampler

#include "ifrnet_common.hlsli"

cbuffer MotionVerifyCb : register(b0) {
    uint2  gOutSize;    // Full-res output (outW, outH)
    uint2  gMvSize;     // Quarter-res inspection grid ((outW+3)/4, (outH+3)/4)
    float2 gLoScale;    // (outW / L_lo.w, outH / L_lo.h)
    float2 gHiScale;    // (outW / L_hi.w, outH / L_hi.h)
    uint   gCandIdx;    // 0 = Lo, 1 = Hi
    uint   gBaseLayer;  // 23 (inspector.enc.0)
    float  gTParam;     // Interpolation timestep t in (0, 1); 0.5 for x2
    uint   gPad;
};

// Shared SRV bindings (bound per-pass according to pass contract)
StructuredBuffer<float16_t4>  gWeights      : register(t0);
StructuredBuffer<uint>        gLayerOffsets : register(t1);
Texture2D<float4>             gRgbA         : register(t2);
Texture2D<float4>             gRgbB         : register(t3);
Texture2DArray<float16_t4>    gDecLo        : register(t4);
Texture2DArray<float16_t4>    gDecHi        : register(t5);
Texture2DArray<float16_t4>    gFeatIn       : register(t6);
Texture2DArray<float16_t4>    gEmbHi        : register(t7);

RWTexture2DArray<float16_t4>  gArrOut       : register(u0);
RWTexture2D<float4>           gRgbOut       : register(u1);
SamplerState                  gLinearClamp  : register(s0);

// Sample candidate flow (in full-res pixel units) from 1/4-res decoder output at grid cell p
float4 SampleCandidateFlow(Texture2DArray<float16_t4> decTex, float2 scaleToFull, int2 p, uint2 mvSz) {
    int2 pc = clamp(p, int2(0, 0), int2((int)mvSz.x - 1, (int)mvSz.y - 1));
    float2 uv = (float2(pc) + 0.5f) / float2(mvSz);
    float4 raw = float4(decTex.SampleLevel(gLinearClamp, float3(uv, 0.0f), 0));
    return float4(raw.x * scaleToFull.x, raw.y * scaleToFull.y,
                  raw.z * scaleToFull.x, raw.w * scaleToFull.y);
}

float SampleCandidateMask(Texture2DArray<float16_t4> decTex, int2 p, uint2 mvSz) {
    int2 pc = clamp(p, int2(0, 0), int2((int)mvSz.x - 1, (int)mvSz.y - 1));
    float2 uv = (float2(pc) + 0.5f) / float2(mvSz);
    float4 raw = float4(decTex.SampleLevel(gLinearClamp, float3(uv, 1.0f), 0));
    return raw.x;
}

// Check whether a warped endpoint lies inside [0, outW-1] x [0, outH-1]
float CheckInBounds(float2 fullPos, float2 flow, uint2 outSz) {
    float2 p = fullPos + flow;
    bool ok = (p.x >= 0.0f) && (p.x <= float(outSz.x - 1u)) &&
              (p.y >= 0.0f) && (p.y <= float(outSz.y - 1u));
    return ok ? 1.0f : 0.0f;
}

// Bilinear warp matching PyTorch grid_sample(align_corners=False, padding_mode="zeros")
float3 SampleWarpedZeroPad(Texture2D<float4> img, float2 fullPos, float2 flow, uint2 outSz) {
    float2 p = fullPos + flow;
    if (p.x < -0.5f || p.x > float(outSz.x) - 0.5f ||
        p.y < -0.5f || p.y > float(outSz.y) - 0.5f) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    float2 uv = (p + 0.5f) / float2(outSz);
    return img.SampleLevel(gLinearClamp, uv, 0).rgb;
}

float4 LeakyRelu01F4(float4 x) {
    return max(x, x * 0.1f);
}

// ---------------------------------------------------------------------------
// Pass 1: Build 24-ch MotionInspector features for candidate gCandIdx (0=Lo, 1=Hi)
//         and run Layer gBaseLayer (inspector.enc.0: PW1x1 24->16 + LeakyReLU 0.1)
// Inputs:  t0=weights, t1=offsets, t2=RgbA, t3=RgbB, t4=DecLo, t5=DecHi
// Outputs: u0=mvTmp0 (4 slices FP16, gMvSize)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_MotionVerify_Enc(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gMvSize.x || tid.y >= gMvSize.y) return;

    const int2 p = int2(tid.xy);
    const float4 fLo = SampleCandidateFlow(gDecLo, gLoScale, p, gMvSize);
    const float4 fHi = SampleCandidateFlow(gDecHi, gHiScale, p, gMvSize);
    const float4 f   = (gCandIdx == 0u) ? fLo : fHi;

    // Forward finite differences with replicate padding at right/bottom edge
    float4 fRx, fDy;
    if (gCandIdx == 0u) {
        fRx = SampleCandidateFlow(gDecLo, gLoScale, p + int2(1, 0), gMvSize);
        fDy = SampleCandidateFlow(gDecLo, gLoScale, p + int2(0, 1), gMvSize);
    } else {
        fRx = SampleCandidateFlow(gDecHi, gHiScale, p + int2(1, 0), gMvSize);
        fDy = SampleCandidateFlow(gDecHi, gHiScale, p + int2(0, 1), gMvSize);
    }

    const float2 fullPos = (float2(tid.xy) + 0.5f) * (float2(gOutSize) / float2(gMvSize)) - 0.5f;
    const float3 wa = SampleWarpedZeroPad(gRgbA, fullPos, f.xy, gOutSize);
    const float3 wb = SampleWarpedZeroPad(gRgbB, fullPos, f.zw, gOutSize);
    const float3 diff = abs(wa - wb);
    const float va = CheckInBounds(fullPos, f.xy, gOutSize);
    const float vb = CheckInBounds(fullPos, f.zw, gOutSize);

    const float4 dx = abs(fRx - f);
    const float4 dy = abs(fDy - f);
    const float gmagA = (dx.x + dx.y + dy.x + dy.y) * 0.125f;
    const float gmagB = (dx.z + dx.w + dy.z + dy.w) * 0.125f;

    const float4 fScaled = f * (1.0f / 32.0f);
    const float dLoA = 0.5f * (abs(f.x - fLo.x) + abs(f.y - fLo.y)) * (1.0f / 16.0f);
    const float dLoB = 0.5f * (abs(f.z - fLo.z) + abs(f.w - fLo.w)) * (1.0f / 16.0f);
    const float dHiA = 0.5f * (abs(f.x - fHi.x) + abs(f.y - fHi.y)) * (1.0f / 16.0f);
    const float dHiB = 0.5f * (abs(f.z - fHi.z) + abs(f.w - fHi.w)) * (1.0f / 16.0f);
    const float cid0 = (gCandIdx == 0u) ? 1.0f : 0.0f;
    const float cid1 = (gCandIdx == 1u) ? 1.0f : 0.0f;

    // Pack exact 24 input channels into 6 vec4 slices matching motion.py:257-260:
    //  ch 0..2:   wa (3)
    //  ch 3..5:   wb (3)
    //  ch 6..8:   |wa - wb| (3)
    //  ch 9..10:  va, vb (2)
    //  ch 11..12: gmagA, gmagB (2)
    //  ch 13..16: f / 32 (4)
    //  ch 17..18: d_lo (2)
    //  ch 19..20: d_hi (2)
    //  ch 21..23: cid (3)
    float4 x[6];
    x[0] = float4(wa.x, wa.y, wa.z, wb.x);
    x[1] = float4(wb.y, wb.z, diff.x, diff.y);
    x[2] = float4(diff.z, va, vb, gmagA);
    x[3] = float4(gmagB, fScaled.x, fScaled.y, fScaled.z);
    x[4] = float4(fScaled.w, dLoA, dLoB, dHiA);
    x[5] = float4(dHiB, cid0, cid1, 0.0f);

    // Layer gBaseLayer: PW1x1 (24 -> 16) + LeakyReLU(0.1)
    const uint base = gLayerOffsets[gBaseLayer];
    const uint wStart = base + 4u; // 4 bias vec4s for 16ch

    [unroll]
    for (uint os = 0u; os < 4u; ++os) {
        float4 acc = float4(gWeights[base + os]);
        uint ocBase = os * 4u;
        [unroll]
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row = wStart + (ocBase + lane) * 6u;
            float sum = 0.0f;
            [unroll]
            for (uint isl = 0u; isl < 6u; ++isl) {
                sum += dot(x[isl], float4(gWeights[row + isl]));
            }
            acc[lane] += sum;
        }
        gArrOut[uint3(tid.xy, os)] = float16_t4(LeakyRelu01F4(acc));
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Layer gBaseLayer+1 (inspector.enc.2: DW3x3 16ch, pad=1, dil=1, linear)
// Inputs:  t0=weights, t1=offsets, t6=mvTmp0 (4 slices)
// Outputs: u0=mvTmp1 (4 slices)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_MotionVerify_Dw1(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gMvSize.x || tid.y >= gMvSize.y) return;

    const uint base = gLayerOffsets[gBaseLayer + 1u];
    const uint wStart = base + 4u;
    const int2 sz = int2(gMvSize);
    const int2 p = int2(tid.xy);

    [unroll]
    for (uint sl = 0u; sl < 4u; ++sl) {
        float4 acc = float4(gWeights[base + sl]);
        uint wBase = wStart + sl * 9u;
        [unroll]
        for (int ky = -1; ky <= 1; ++ky) {
            [unroll]
            for (int kx = -1; kx <= 1; ++kx) {
                uint k = (uint)((ky + 1) * 3 + (kx + 1));
                float4 v = float4(LoadZeroPad(gFeatIn, p + int2(kx, ky), sl, sz));
                acc += v * float4(gWeights[wBase + k]);
            }
        }
        gArrOut[uint3(tid.xy, sl)] = float16_t4(acc);
    }
}

// ---------------------------------------------------------------------------
// Pass 3: Layer gBaseLayer+2 (inspector.enc.3: DW3x3 16ch, pad=2, dil=2, linear)
//       + Layer gBaseLayer+3 (inspector.enc.4: PW1x1 16->16 + LeakyReLU 0.1)
// Inputs:  t0=weights, t1=offsets, t6=mvTmp1 (4 slices)
// Outputs: u0=mvEmbLo or mvEmbHi (4 slices)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_MotionVerify_Dw2Pw(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gMvSize.x || tid.y >= gMvSize.y) return;

    const uint dwBase = gLayerOffsets[gBaseLayer + 2u];
    const uint dwWStart = dwBase + 4u;
    const int2 sz = int2(gMvSize);
    const int2 p = int2(tid.xy);

    float4 h[4];
    [unroll]
    for (uint sl = 0u; sl < 4u; ++sl) {
        float4 acc = float4(gWeights[dwBase + sl]);
        uint wBase = dwWStart + sl * 9u;
        [unroll]
        for (int ky = -1; ky <= 1; ++ky) {
            [unroll]
            for (int kx = -1; kx <= 1; ++kx) {
                uint k = (uint)((ky + 1) * 3 + (kx + 1));
                float4 v = float4(LoadZeroPad(gFeatIn, p + int2(kx * 2, ky * 2), sl, sz));
                acc += v * float4(gWeights[wBase + k]);
            }
        }
        h[sl] = acc; // No activation after enc.3
    }

    const uint pwBase = gLayerOffsets[gBaseLayer + 3u];
    const uint pwWStart = pwBase + 4u;
    [unroll]
    for (uint os = 0u; os < 4u; ++os) {
        float4 acc = float4(gWeights[pwBase + os]);
        uint ocBase = os * 4u;
        [unroll]
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row = pwWStart + (ocBase + lane) * 4u;
            float sum = dot(h[0], float4(gWeights[row + 0u]))
                      + dot(h[1], float4(gWeights[row + 1u]))
                      + dot(h[2], float4(gWeights[row + 2u]))
                      + dot(h[3], float4(gWeights[row + 3u]));
            acc[lane] += sum;
        }
        gArrOut[uint3(tid.xy, os)] = float16_t4(LeakyRelu01F4(acc));
    }
}

// Helper: evaluate inspector.head (Layers gBaseLayer+4 and gBaseLayer+5) on [emb, emb - meanEmb]
float EvalInspectorHead(float4 emb[4], float4 meanEmb[4], uint baseLayer) {
    float4 rel[8];
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        rel[i]      = emb[i];
        rel[i + 4u] = emb[i] - meanEmb[i];
    }

    const uint h0Base = gLayerOffsets[baseLayer + 4u];
    const uint h0WStart = h0Base + 4u;
    float4 h0[4];
    [unroll]
    for (uint os = 0u; os < 4u; ++os) {
        float4 acc = float4(gWeights[h0Base + os]);
        uint ocBase = os * 4u;
        [unroll]
        for (uint lane = 0u; lane < 4u; ++lane) {
            uint row = h0WStart + (ocBase + lane) * 8u;
            float sum = 0.0f;
            [unroll]
            for (uint isl = 0u; isl < 8u; ++isl) {
                sum += dot(rel[isl], float4(gWeights[row + isl]));
            }
            acc[lane] += sum;
        }
        h0[os] = LeakyRelu01F4(acc);
    }

    const uint h2Base = gLayerOffsets[baseLayer + 5u];
    const uint h2WStart = h2Base + 1u; // 1 bias vec4 for 1 output channel
    float logit = float(gWeights[h2Base].x);
    logit += dot(h0[0], float4(gWeights[h2WStart + 0u]))
           + dot(h0[1], float4(gWeights[h2WStart + 1u]))
           + dot(h0[2], float4(gWeights[h2WStart + 2u]))
           + dot(h0[3], float4(gWeights[h2WStart + 3u]));
    return logit;
}

// ---------------------------------------------------------------------------
// Pass 4: Masked cross-candidate mean pooling + Head + Lo/Hi Argmax Selection
// Inputs:  t0=weights, t1=offsets, t4=DecLo, t5=DecHi, t6=mvEmbLo, t7=mvEmbHi
// Outputs: u0=mvSelOut (2 slices FP16: sl0=f_sel in full-res px, sl1.x=m_sel)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_MotionVerify_Select(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gMvSize.x || tid.y >= gMvSize.y) return;

    const int2 p = int2(tid.xy);
    const float4 fLo = SampleCandidateFlow(gDecLo, gLoScale, p, gMvSize);
    const float4 fHi = SampleCandidateFlow(gDecHi, gHiScale, p, gMvSize);
    const float2 fullPos = (float2(tid.xy) + 0.5f) * (float2(gOutSize) / float2(gMvSize)) - 0.5f;

    // Exact match to motion.py:262: in_bounds = va | vb
    const bool validLo = (CheckInBounds(fullPos, fLo.xy, gOutSize) > 0.5f) ||
                         (CheckInBounds(fullPos, fLo.zw, gOutSize) > 0.5f);
    const bool validHi = (CheckInBounds(fullPos, fHi.xy, gOutSize) > 0.5f) ||
                         (CheckInBounds(fullPos, fHi.zw, gOutSize) > 0.5f);
    const bool anyValid = validLo || validHi;
    const bool poolLo = anyValid ? validLo : true;
    const bool poolHi = anyValid ? validHi : true;

    float4 embLo[4], embHi[4], meanEmb[4];
    const float wLo = poolLo ? 1.0f : 0.0f;
    const float wHi = poolHi ? 1.0f : 0.0f;
    const float invW = 1.0f / max(wLo + wHi, 1.0f);

    [unroll]
    for (uint sl = 0u; sl < 4u; ++sl) {
        embLo[sl] = float4(gFeatIn.Load(int4(p, (int)sl, 0)));
        embHi[sl] = float4(gEmbHi.Load(int4(p, (int)sl, 0)));
        meanEmb[sl] = (embLo[sl] * wLo + embHi[sl] * wHi) * invW;
    }

    float sLo = EvalInspectorHead(embLo, meanEmb, gBaseLayer);
    float sHi = EvalInspectorHead(embHi, meanEmb, gBaseLayer);
    if (!poolLo) sLo = -1e4f;
    if (!poolHi) sHi = -1e4f;

    const bool pickHi = (sHi > sLo);
    const float4 fSel = pickHi ? fHi : fLo;
    const float  mSel = pickHi ? SampleCandidateMask(gDecHi, p, gMvSize)
                               : SampleCandidateMask(gDecLo, p, gMvSize);

    gArrOut[uint3(tid.xy, 0u)] = float16_t4(fSel);
    gArrOut[uint3(tid.xy, 1u)] = float16_t4((float16_t)mSel, (float16_t)(pickHi ? 1.0h : 0.0h), (float16_t)0.0h, (float16_t)0.0h);
}

// ---------------------------------------------------------------------------
// Pass 5: Exact MotionVerify Warp (blend_from_candidates, no synth residual)
// Inputs:  t2=RgbA, t3=RgbB, t6=mvSelOut (2 slices FP16)
// Outputs: u1=d12SharedOut (full-res RGBA)
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_MotionVerify_Warp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gOutSize.x || tid.y >= gOutSize.y) return;

    const float2 uv = (float2(tid.xy) + 0.5f) / float2(gOutSize);
    const float4 fSel = float4(gFeatIn.SampleLevel(gLinearClamp, float3(uv, 0.0f), 0));
    const float  mLogit = float(gFeatIn.SampleLevel(gLinearClamp, float3(uv, 1.0f), 0).x);

    // At t=0.5 (x2): s0 = 1.0, s1 = 1.0 -> exact match with MotionNet.blend_from_candidates.
    // At general t (x3/x4): linear time-scaling around midpoint t=0.5.
    const float s0 = 2.0f * gTParam;
    const float s1 = 2.0f * (1.0f - gTParam);
    const float2 f0 = fSel.xy * s0;
    const float2 f1 = fSel.zw * s1;

    const float2 fullPos = float2(tid.xy);
    const float va = CheckInBounds(fullPos, f0, gOutSize);
    const float vb = CheckInBounds(fullPos, f1, gOutSize);

    const float3 wa = SampleWarpedZeroPad(gRgbA, fullPos, f0, gOutSize);
    const float3 wb = SampleWarpedZeroPad(gRgbB, fullPos, f1, gOutSize);

    const float sigM = 1.0f / (1.0f + exp(-clamp(mLogit, -20.0f, 20.0f)));
    const float m = (va != vb) ? va : sigM;
    const float3 rgb = saturate(wa * m + wb * (1.0f - m));

    gRgbOut[tid.xy] = float4(rgb, 1.0f);
}
