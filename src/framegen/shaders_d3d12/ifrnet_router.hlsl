// OSFG / FlowIFRNet — FrameRouter + CondConv2d MoE weight blending (D3D12 cs_6_2 FP16).
// Runs ONCE per real frame pair (fa32, fb32):
//   Pass 1 (1 threadgroup): Global average pooling of [fa32, fb32, |fa32-fb32|] (144ch)
//                           -> Linear(144->32) + LeakyReLU(0.1) -> Linear(32->K) -> Softmax -> alpha[K].
//   Pass 2 (tiny 1D dispatch): Blends K experts for all 5 decoder pw_moe layers into gActiveMoe (13.2 KB).
#include "ifrnet_common.hlsli"

cbuffer RouterCb : register(b0) {
    uint2 gSize32;    // e.g. 48 x 27 at 864p
    uint  gExperts;   // 1..8 (default 4)
    uint  _pad0;
};

StructuredBuffer<float16_t4> gWeights      : register(t0);
StructuredBuffer<uint>       gLayerOffsets : register(t1);
Texture2DArray<float16_t4>   gFa32         : register(t2); // 48ch = 12 slices
Texture2DArray<float16_t4>   gFb32         : register(t3); // 48ch = 12 slices

RWStructuredBuffer<float>      gAlphaOut   : register(u0); // [8] floats
RWStructuredBuffer<float16_t4> gActiveMoe  : register(u1); // [1658] float16_t4

groupshared float4 gsSumA[12][64];
groupshared float4 gsSumB[12][64];
groupshared float4 gsSumD[12][64];

[numthreads(64, 1, 1)]
void CS_FrameRouter(uint gtid : SV_GroupIndex) {
    const uint totalPixels = max(1u, gSize32.x * gSize32.y);

    float4 accA[12], accB[12], accD[12];
    [unroll]
    for (uint s = 0; s < 12; ++s) {
        accA[s] = 0.0f;
        accB[s] = 0.0f;
        accD[s] = 0.0f;
    }

    for (uint idx = gtid; idx < totalPixels; idx += 64u) {
        uint py = idx / gSize32.x;
        uint px = idx - py * gSize32.x;
        [unroll]
        for (uint s = 0; s < 12; ++s) {
            float4 a = float4(gFa32.Load(int4(px, py, s, 0)));
            float4 b = float4(gFb32.Load(int4(px, py, s, 0)));
            accA[s] += a;
            accB[s] += b;
            accD[s] += abs(a - b);
        }
    }

    [unroll]
    for (uint s = 0; s < 12; ++s) {
        gsSumA[s][gtid] = accA[s];
        gsSumB[s][gtid] = accB[s];
        gsSumD[s][gtid] = accD[s];
    }
    GroupMemoryBarrierWithGroupSync();

    // Parallel reduction across 64 threads
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (gtid < stride) {
            [unroll]
            for (uint s = 0; s < 12; ++s) {
                gsSumA[s][gtid] += gsSumA[s][gtid + stride];
                gsSumB[s][gtid] += gsSumB[s][gtid + stride];
                gsSumD[s][gtid] += gsSumD[s][gtid + stride];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid != 0) return;

    if (gExperts <= 1u) {
        gAlphaOut[0] = 1.0f;
        for (uint k = 1; k < 8; ++k) gAlphaOut[k] = 0.0f;
        return;
    }

    const float invN = 1.0f / (float)totalPixels;
    float4 feat[36]; // 144ch = 36 vec4s: [fa_mean(12), fb_mean(12), diff_mean(12)]
    [unroll]
    for (uint s = 0; s < 12; ++s) {
        feat[s]      = gsSumA[s][0] * invN;
        feat[12 + s] = gsSumB[s][0] * invN;
        feat[24 + s] = gsSumD[s][0] * invN;
    }

    // Layer 1: Linear(144 -> 32) + LeakyReLU(0.1)
    const uint base0 = gLayerOffsets[L_ROUTER_0];
    float4 hid[8]; // 32ch = 8 vec4s
    [unroll]
    for (uint os = 0; os < 8; ++os) {
        float4 b0 = float4(gWeights[base0 + os]);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4 + lane;
            uint wBase = base0 + 8 + oc * 36;
            float sum = b0[lane];
            for (uint isl = 0; isl < 36; ++isl) {
                sum += dot(feat[isl], float4(gWeights[wBase + isl]));
            }
            hid[os][lane] = LeakyRelu01f(sum);
        }
    }

    // Layer 2: Linear(32 -> K) + Softmax
    const uint base2 = gLayerOffsets[L_ROUTER_2];
    const uint os2 = (gExperts + 3u) / 4u;
    float logits[8];
    float maxL = -1e30f;
    for (uint k = 0; k < gExperts; ++k) {
        float4 b2 = float4(gWeights[base2 + (k / 4u)]);
        uint wBase = base2 + os2 + k * 8;
        float sum = b2[k & 3u];
        [unroll]
        for (uint isl = 0; isl < 8; ++isl) {
            sum += dot(hid[isl], float4(gWeights[wBase + isl]));
        }
        logits[k] = sum;
        maxL = max(maxL, sum);
    }

    float denom = 0.0f;
    for (uint k = 0; k < gExperts; ++k) {
        logits[k] = exp(logits[k] - maxL);
        denom += logits[k];
    }
    float invDenom = 1.0f / max(denom, 1e-12f);
    for (uint k = 0; k < 8; ++k) {
        gAlphaOut[k] = (k < gExperts) ? (logits[k] * invDenom) : 0.0f;
    }
}

// Pass 2: Blend all 5 CondConv2d expert slabs into gActiveMoe[0..1657]
[numthreads(64, 1, 1)]
void CS_BlendCondConvWeights(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= MOE_TOTAL_VEC4) return;

    uint layerId;
    uint localIdx;
    uint slabSize;
    if (idx < MOE_OFF_D16) {
        layerId = L_D32_MOE; localIdx = idx - MOE_OFF_D32; slabSize = 588;
    } else if (idx < MOE_OFF_D8) {
        layerId = L_D16_MOE; localIdx = idx - MOE_OFF_D16; slabSize = 588;
    } else if (idx < MOE_OFF_D4) {
        layerId = L_D8_MOE;  localIdx = idx - MOE_OFF_D8;  slabSize = 264;
    } else if (idx < MOE_OFF_D2) {
        layerId = L_D4_MOE;  localIdx = idx - MOE_OFF_D4;  slabSize = 150;
    } else {
        layerId = L_D2_MOE;  localIdx = idx - MOE_OFF_D2;  slabSize = 68;
    }

    const uint base = gLayerOffsets[layerId];
    float4 acc = 0.0f;
    for (uint e = 0; e < gExperts; ++e) {
        float a = gAlphaOut[e];
        acc += a * float4(gWeights[base + e * slabSize + localIdx]);
    }
    gActiveMoe[idx] = float16_t4(acc);
}
