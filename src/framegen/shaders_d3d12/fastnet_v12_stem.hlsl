// FlowScale FSNW v12 (FlowFastNet v5) — SLM-tiled 6x6 stride=4 pad=1 RGB stem (cs_6_2 FP16).
// Dedicated file so gsStem6[34][34] (~9 KB SLM) does not increase SLM footprint of CS_EncConv3x3.
// Cuts RGB texture fetches in half (1,156 vs 2,304 per 8x8 workgroup) with exact zero-padding.
#include "ifrnet_common.hlsli"

cbuffer EncCb : register(b0) {
    uint2 gSrcSize;
    uint2 gDstSize;
    uint  gInSlices;
    uint  gOutSlices;
    uint  gOutCh;
    uint  gLayerId;
    uint  gLayerId2;
    uint  gStride;
    uint2 _pad;
};

StructuredBuffer<float16_t4>  gWeights      : register(t0);
StructuredBuffer<uint>        gLayerOffsets : register(t1);
Texture2D<float4>             gRgbIn        : register(t2);
RWTexture2DArray<float16_t4>  gFeatOut      : register(u0);
SamplerState                  gLinearClamp  : register(s0);

// 8x8 output tile * stride 4 + 2-pixel overlap = 34x34 input RGB tile (1,156 texels, 9,248 B SLM)
groupshared float16_t4 gsStem6[34][34];

[numthreads(8, 8, 1)]
void CS_FastEnc_Conv6x6S4(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 srcSz = int2(gSrcSize);
    const float2 invSrc = 1.0f / float2(gSrcSize);
    const int2 groupOrigin = int2(gid.xy) * 32 - int2(1, 1);
    const uint lid = gtid.y * 8u + gtid.x;

    // Cooperatively load 34x34 RGB tile into SLM with exact zero-padding outside [0, gSrcSize-1]
    for (uint idx = lid; idx < 1156u; idx += 64u) {
        uint ty = idx / 34u;
        uint tx = idx - ty * 34u;
        int2 sp = groupOrigin + int2((int)tx, (int)ty);
        if (sp.x < 0 || sp.y < 0 || sp.x >= srcSz.x || sp.y >= srcSz.y) {
            gsStem6[ty][tx] = (float16_t4)0.0h;
        } else {
            float2 uv = (float2(sp) + 0.5f) * invSrc;
            float3 c = gRgbIn.SampleLevel(gLinearClamp, uv, 0).rgb;
            gsStem6[ty][tx] = float16_t4((float16_t)c.r, (float16_t)c.g, (float16_t)c.b, (float16_t)0.0h);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;

    const uint base = gLayerOffsets[gLayerId];
    const uint wStart = base + 6u; // 6 bias vec4s for 24ch
    const uint ty0 = gtid.y * 4u;
    const uint tx0 = gtid.x * 4u;

    float16_t4 acc[6];
    [unroll]
    for (uint os0 = 0u; os0 < 6u; ++os0) {
        acc[os0] = gWeights[base + os0];
    }

    for (uint ky = 0u; ky < 6u; ++ky) {
        [unroll]
        for (uint kx = 0u; kx < 6u; ++kx) {
            uint k = ky * 6u + kx;
            float16_t4 xv = gsStem6[ty0 + ky][tx0 + kx];

            [unroll]
            for (uint os = 0u; os < 6u; ++os) {
                uint ocBase = os * 4u;
                acc[os].x += dot(xv, gWeights[wStart + (ocBase + 0u) * 36u + k]);
                acc[os].y += dot(xv, gWeights[wStart + (ocBase + 1u) * 36u + k]);
                acc[os].z += dot(xv, gWeights[wStart + (ocBase + 2u) * 36u + k]);
                acc[os].w += dot(xv, gWeights[wStart + (ocBase + 3u) * 36u + k]);
            }
        }
    }

    [unroll]
    for (uint os2 = 0u; os2 < 6u; ++os2) {
        gFeatOut[uint3(tid.xy, os2)] = LeakyRelu01(acc[os2]);
    }
}
