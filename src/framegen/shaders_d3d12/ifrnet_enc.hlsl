// OSFG / FlowIFRNet — PyramidEncoder (5 levels: 1/2 .. 1/32) in D3D12 cs_6_2 FP16.
// Runs ONCE per newly captured real frame; outputs are cached in A/B ring buffers.
#include "ifrnet_common.hlsli"

cbuffer EncCb : register(b0) {
    uint2 gSrcSize;
    uint2 gDstSize;
    uint  gInSlices;
    uint  gOutSlices;
    uint  gOutCh;
    uint  gLayerId;
    uint  gLayerId2;   // Used by fused s1 DW3x3+PW1x1 pass
    uint  gStride;     // 1 or 2
    uint2 _pad;
};

StructuredBuffer<float16_t4>  gWeights      : register(t0);
StructuredBuffer<uint>        gLayerOffsets : register(t1);
Texture2D<float4>             gRgbIn        : register(t2);
Texture2DArray<float16_t4>    gFeatIn       : register(t3);
RWTexture2DArray<float16_t4>  gFeatOut      : register(u0);
SamplerState                  gLinearClamp  : register(s0);

// Entry 1: s1.0 — Conv3x3 stride=2 from full-res RGB (or scaled flow-res) -> 16ch (4 slices) + LeakyReLU(0.1)
[numthreads(8, 8, 1)]
void CS_EncS1_Conv3x3S2(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;

    const uint base = gLayerOffsets[gLayerId];
    const uint oslices = gOutSlices; // 4 (16 ch)
    const int2 srcSz = (int2)gSrcSize;
    const float2 invSrc = 1.0f / float2(srcSz);

    // Preload 3x3 RGB neighborhood (input coords in flow-scale grid, mapped via bilinear if src != 2*dst)
    float16_t4 rgb[9];
    [unroll]
    for (int ky = 0; ky < 3; ++ky) {
        [unroll]
        for (int kx = 0; kx < 3; ++kx) {
            int2 p = int2(tid.xy) * 2 + int2(kx - 1, ky - 1);
            if (p.x < 0 || p.y < 0 || p.x >= srcSz.x || p.y >= srcSz.y) {
                rgb[ky * 3 + kx] = (float16_t4)0.0h;
            } else {
                float2 uv = (float2(p) + 0.5f) * invSrc;
                float3 c = gRgbIn.SampleLevel(gLinearClamp, uv, 0).rgb;
                rgb[ky * 3 + kx] = float16_t4((float16_t)c.r, (float16_t)c.g, (float16_t)c.b, (float16_t)0.0h);
            }
        }
    }

    for (uint os = 0; os < oslices; ++os) {
        float16_t4 bias = gWeights[base + os];
        float4 acc = float4(bias);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4 + lane;
            uint wBase = base + oslices + oc * 9; // in_slices == 1 for 3-ch RGB
            float sum = 0.0f;
            [unroll]
            for (uint k = 0; k < 9; ++k) {
                sum += (float)dot(rgb[k], gWeights[wBase + k]);
            }
            acc[lane] += sum;
        }
        gFeatOut[uint3(tid.xy, os)] = LeakyRelu01(float16_t4(acc));
    }
}

// Entry 2: s1.2 + s1.3 — Fused DW3x3 (16ch) + PW1x1 (16->16ch) + LeakyReLU(0.1)
// Note: in PyTorch s1 has NO activation between DW3x3 (s1.2) and PW1x1 (s1.3), activation is after PW1x1.
[numthreads(8, 8, 1)]
void CS_EncS1_DwPw(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;

    const int2 sz = (int2)gDstSize;
    const uint dwBase = gLayerOffsets[gLayerId];
    const uint pwBase = gLayerOffsets[gLayerId2];

    float16_t4 dwOut[4];
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        float4 acc = float4(gWeights[dwBase + s]);
        uint wBase = dwBase + 4 + s * 9;
        [unroll]
        for (int ky = 0; ky < 3; ++ky) {
            [unroll]
            for (int kx = 0; kx < 3; ++kx) {
                float16_t4 x = LoadZeroPad(gFeatIn, int2(tid.xy) + int2(kx - 1, ky - 1), s, sz);
                acc += float4(x * gWeights[wBase + (uint)(ky * 3 + kx)]);
            }
        }
        dwOut[s] = float16_t4(acc);
    }

    [unroll]
    for (uint os = 0; os < 4; ++os) {
        float4 acc = float4(gWeights[pwBase + os]);
        [unroll]
        for (uint lane = 0; lane < 4; ++lane) {
            uint oc = os * 4 + lane;
            uint wBase = pwBase + 4 + oc * 4;
            float sum = 0.0f;
            [unroll]
            for (uint isl = 0; isl < 4; ++isl) {
                sum += (float)dot(dwOut[isl], gWeights[wBase + isl]);
            }
            acc[lane] += sum;
        }
        gFeatOut[uint3(tid.xy, os)] = LeakyRelu01(float16_t4(acc));
    }
}

// Entry 3: Generic Conv3x3 (stride=1 or stride=2) + LeakyReLU(0.1) for s2..s5 (cin/cout in 16..48)
[numthreads(8, 8, 1)]
void CS_EncConv3x3(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;

    const uint base = gLayerOffsets[gLayerId];
    const uint islices = gInSlices;
    const uint oslices = gOutSlices;
    const int2 srcSz = (int2)gSrcSize;
    const int2 origin = int2(tid.xy) * (int)gStride;

    for (uint os = 0; os < oslices; ++os) {
        float4 acc = float4(gWeights[base + os]);
        for (uint isl = 0; isl < islices; ++isl) {
            float16_t4 patch[9];
            [unroll]
            for (int ky = 0; ky < 3; ++ky) {
                [unroll]
                for (int kx = 0; kx < 3; ++kx) {
                    patch[ky * 3 + kx] = LoadZeroPad(gFeatIn, origin + int2(kx - 1, ky - 1), isl, srcSz);
                }
            }
            [unroll]
            for (uint lane = 0; lane < 4; ++lane) {
                uint oc = os * 4 + lane;
                if (oc < gOutCh) {
                    uint wBase = base + oslices + (oc * islices + isl) * 9;
                    float sum = 0.0f;
                    [unroll]
                    for (uint k = 0; k < 9; ++k) {
                        sum += (float)dot(patch[k], gWeights[wBase + k]);
                    }
                    acc[lane] += sum;
                }
            }
        }
        gFeatOut[uint3(tid.xy, os)] = LeakyRelu01(float16_t4(acc));
    }
}
