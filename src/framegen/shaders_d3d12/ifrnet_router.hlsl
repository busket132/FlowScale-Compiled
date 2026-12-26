// OSFG / FlowIFRNet & FlowIFRNetLite — FrameRouter + CondConv2d MoE weight blending (D3D12 cs_6_2 FP16).
// Supports both FSNW v7 (gArchId=7: 48ch=12 slices, 5 MoE slabs = 1658 vec4h)
// and FSNW v8 (gArchId=8: 40ch=10 slices, 4 MoE slabs = 929 vec4h).
#include "ifrnet_common.hlsli"

cbuffer RouterCb : register(b0) {
    uint2 gSize32;    // e.g. 48 x 27 at 864p, 40 x 23 at 50% 1440p
    uint  gExperts;   // 1..8 (default 4)
    uint  gArchId;    // 7 = FlowIFRNet, 8 = FlowIFRNetLite
};

StructuredBuffer<float16_t4> gWeights      : register(t0);
StructuredBuffer<uint>       gLayerOffsets : register(t1);
Texture2DArray<float16_t4>   gFa32         : register(t2); // 48ch (12 sl) for v7, 40ch (10 sl) for v8
Texture2DArray<float16_t4>   gFb32         : register(t3);

RWStructuredBuffer<float>      gAlphaOut   : register(u0); // [8] floats
RWStructuredBuffer<float16_t4> gActiveMoe  : register(u1); // [1658] float16_t4 (929 used for v8)

// Only 3,072 bytes of TGSM (well under the 32,768 B DXIL limit)
groupshared float4 gsSum[3][64];

[numthreads(64, 1, 1)]
void CS_FrameRouter(uint gtid : SV_GroupIndex) {
    const bool isV8 = (gArchId == 8u);
    const bool isV12 = (gArchId == 12u);
    const uint slices32 = (isV8 || isV12) ? 10u : 12u;
    const uint featVec4 = slices32 * 3u; // 30 (120ch) for v8, 36 (144ch) for v7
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
        for (uint s = 0; s < slices32; ++s) {
            float4 a = float4(gFa32.Load(int4((int)px, (int)py, (int)s, 0)));
            float4 b = float4(gFb32.Load(int4((int)px, (int)py, (int)s, 0)));
            accA[s] += a;
            accB[s] += b;
            accD[s] += abs(a - b);
        }
    }

    const float invN = 1.0f / (float)totalPixels;
    float4 feat[36]; // Up to 144ch = 36 vec4s: [fa_mean(slices32), fb_mean(slices32), diff_mean(slices32)]

    // Reduce one slice (A, B, |A-B|) at a time in 3 KB shared memory
    for (uint s = 0; s < slices32; ++s) {
        gsSum[0][gtid] = accA[s];
        gsSum[1][gtid] = accB[s];
        gsSum[2][gtid] = accD[s];
        GroupMemoryBarrierWithGroupSync();

        for (uint stride = 32; stride > 0; stride >>= 1) {
            if (gtid < stride) {
                gsSum[0][gtid] += gsSum[0][gtid + stride];
                gsSum[1][gtid] += gsSum[1][gtid + stride];
                gsSum[2][gtid] += gsSum[2][gtid + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (gtid == 0) {
            feat[s]                = gsSum[0][0] * invN;
            feat[slices32 + s]     = gsSum[1][0] * invN;
            feat[slices32 * 2 + s] = gsSum[2][0] * invN;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid != 0) return;

    if (gExperts <= 1u) {
        gAlphaOut[0] = 1.0f;
        for (uint k = 1; k < 8; ++k) gAlphaOut[k] = 0.0f;
        return;
    }

    // Layer 1: Linear(144->32 for v7, 120->32 for v8) + LeakyReLU(0.1)
    const uint base0 = gLayerOffsets[isV12 ? L12_ROUTER_0 : (isV8 ? L8_ROUTER_0 : L_ROUTER_0)];
    float4 hid[8]; // 32ch = 8 vec4s
    [unroll]
    for (uint os = 0; os < 8; ++os) {
        float4 b0 = float4(gWeights[base0 + os]);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4u + lane;
            uint wBase = base0 + 8u + oc * featVec4;
            float sum = b0[lane];
            for (uint isl = 0; isl < featVec4; ++isl) {
                sum += dot(feat[isl], float4(gWeights[wBase + isl]));
            }
            hid[os][lane] = LeakyRelu01f(sum);
        }
    }

    // Layer 2: Linear(32 -> K) + Softmax
    const uint base2 = gLayerOffsets[isV12 ? L12_ROUTER_2 : (isV8 ? L8_ROUTER_2 : L_ROUTER_2)];
    const uint os2 = (gExperts + 3u) / 4u;
    float logits[8];
    float maxL = -1e30f;
    for (uint k = 0; k < gExperts; ++k) {
        float4 b2 = float4(gWeights[base2 + (k / 4u)]);
        uint wBase = base2 + os2 + k * 8u;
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

// Pass 2: Blend all CondConv2d expert slabs into gActiveMoe
[numthreads(64, 1, 1)]
void CS_BlendCondConvWeights(uint3 tid : SV_DispatchThreadID) {
    const bool isV8 = (gArchId == 8u);
    const bool isV12 = (gArchId == 12u);
    const uint totalVec4 = isV12 ? MOE12_TOTAL_VEC4 : (isV8 ? MOE8_TOTAL_VEC4 : MOE_TOTAL_VEC4);
    uint idx = tid.x;
    if (idx >= totalVec4) return;

    uint layerId;
    uint localIdx;
    uint slabSize;
    if (isV12) {
        if (idx < MOE12_OFF_D16) {
            layerId = L12_MOE_SRC_D32; localIdx = idx - MOE12_OFF_D32; slabSize = 264;
        } else if (idx < MOE12_OFF_D8) {
            layerId = L12_MOE_SRC_D16; localIdx = idx - MOE12_OFF_D16; slabSize = 264;
        } else if (idx < MOE12_OFF_D4) {
            layerId = L12_MOE_SRC_D8;  localIdx = idx - MOE12_OFF_D8;  slabSize = 264;
        } else {
            layerId = L12_MOE_SRC_D4;  localIdx = idx - MOE12_OFF_D4;  slabSize = 150;
        }
    } else if (isV8) {
        if (idx < MOE8_OFF_D16) {
            layerId = L8_D32_MOE; localIdx = idx - MOE8_OFF_D32; slabSize = 410;
        } else if (idx < MOE8_OFF_D8) {
            layerId = L8_D16_MOE; localIdx = idx - MOE8_OFF_D16; slabSize = 264;
        } else if (idx < MOE8_OFF_D4) {
            layerId = L8_D8_MOE;  localIdx = idx - MOE8_OFF_D8;  slabSize = 150;
        } else {
            layerId = L8_D4_MOE;  localIdx = idx - MOE8_OFF_D4;  slabSize = 105;
        }
    } else {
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
    }

    const uint base = gLayerOffsets[layerId];
    float4 acc = 0.0f;
    for (uint e = 0; e < gExperts; ++e) {
        float a = gAlphaOut[e];
        acc += a * float4(gWeights[base + e * slabSize + localIdx]);
    }
    gActiveMoe[idx] = float16_t4(acc);
}
