// OSFG / FlowIFRNet & FlowIFRNetLite — PyramidEncoder in D3D12 cs_6_2 FP16.
// Optimized for Intel Iris Xe (Gen12):
//   - Groupshared tiling (10x10 for stride=1, 18x18 for stride=2) eliminates redundant texture reads
//   - Inverted loop (isl outer, os inner) loads each input slice ONCE instead of oslices times (6-10x less bandwidth)
//   - Native float16_t4 accumulators keep register count low (zero GRF spilling, 2x FP16 ALU rate)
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

// 18x18 covers 8x8 output with stride=2 + 1-pixel halo (2*8 + 2 = 18); 10x10 covers stride=1.
// Size: 324 * 8 bytes = 2.59 KB SLM per workgroup.
groupshared float16_t4 gsEncTile[18][18];

// Entry 1: s1.0 — Conv3x3 stride=2 from RGB -> 16ch (4 slices) + LeakyReLU(0.1)
[numthreads(8, 8, 1)]
void CS_EncS1_Conv3x3S2(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 srcSz = (int2)gSrcSize;
    const float2 invSrc = 1.0f / float2(srcSz);
    const int2 groupOrigin = int2(gid.xy) * 16 - int2(1, 1);
    const uint lid = gtid.y * 8u + gtid.x;

    // Cooperatively load 18x18 RGB tile into SLM (5.06 samples/thread instead of 9)
    for (uint idx = lid; idx < 324u; idx += 64u) {
        uint ty = idx / 18u;
        uint tx = idx - ty * 18u;
        int2 p = groupOrigin + int2((int)tx, (int)ty);
        if (p.x < 0 || p.y < 0 || p.x >= srcSz.x || p.y >= srcSz.y) {
            gsEncTile[ty][tx] = (float16_t4)0.0h;
        } else {
            float2 uv = (float2(p) + 0.5f) * invSrc;
            float3 c = gRgbIn.SampleLevel(gLinearClamp, uv, 0).rgb;
            gsEncTile[ty][tx] = float16_t4((float16_t)c.r, (float16_t)c.g, (float16_t)c.b, (float16_t)0.0h);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;

    const uint base = gLayerOffsets[gLayerId];
    const uint oslices = gOutSlices; // 4 (16 ch)
    const uint ty0 = gtid.y * 2u;
    const uint tx0 = gtid.x * 2u;

    float16_t4 rgb[9];
    [unroll]
    for (uint ky = 0; ky < 3u; ++ky) {
        [unroll]
        for (uint kx = 0; kx < 3u; ++kx) {
            rgb[ky * 3u + kx] = gsEncTile[ty0 + ky][tx0 + kx];
        }
    }

    for (uint os = 0; os < oslices; ++os) {
        float16_t4 acc = gWeights[base + os];
        [unroll]
        for (uint lane = 0; lane < 4u; ++lane) {
            uint oc = os * 4u + lane;
            uint wBase = base + oslices + oc * 9u;
            float16_t sum = 0.0h;
            [unroll]
            for (uint k = 0; k < 9u; ++k) {
                sum += dot(rgb[k], gWeights[wBase + k]);
            }
            acc[lane] += sum;
        }
        gFeatOut[uint3(tid.xy, os)] = LeakyRelu01(acc);
    }
}

// Entry 2: s1.2 + s1.3 (v7 only) — Fused DW3x3 (16ch) + PW1x1 (16->16ch) + LeakyReLU(0.1)
[numthreads(8, 8, 1)]
void CS_EncS1_DwPw(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 sz = (int2)gDstSize;
    const uint dwBase = gLayerOffsets[gLayerId];
    const uint pwBase = gLayerOffsets[gLayerId2];
    const int2 groupOrigin = int2(gid.xy) * 8 - int2(1, 1);
    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = (tid.x < gDstSize.x && tid.y < gDstSize.y);

    float16_t4 dwOut[4];
    [unroll]
    for (uint s = 0; s < 4u; ++s) {
        for (uint idx = lid; idx < 100u; idx += 64u) {
            uint ty = idx / 10u;
            uint tx = idx - ty * 10u;
            gsEncTile[ty][tx] = LoadZeroPad(gFeatIn, groupOrigin + int2((int)tx, (int)ty), s, sz);
        }
        GroupMemoryBarrierWithGroupSync();

        if (inBounds) {
            float16_t4 acc = gWeights[dwBase + s];
            uint wBase = dwBase + 4u + s * 9u;
            [unroll]
            for (uint ky = 0; ky < 3u; ++ky) {
                [unroll]
                for (uint kx = 0; kx < 3u; ++kx) {
                    acc += gsEncTile[gtid.y + ky][gtid.x + kx] * gWeights[wBase + ky * 3u + kx];
                }
            }
            dwOut[s] = acc;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds) return;

    [unroll]
    for (uint os = 0; os < 4u; ++os) {
        float16_t4 acc = gWeights[pwBase + os];
        [unroll]
        for (uint lane = 0; lane < 4u; ++lane) {
            uint oc = os * 4u + lane;
            uint wBase = pwBase + 4u + oc * 4u;
            float16_t sum = 0.0h;
            [unroll]
            for (uint isl = 0; isl < 4u; ++isl) {
                sum += dot(dwOut[isl], gWeights[wBase + isl]);
            }
            acc[lane] += sum;
        }
        gFeatOut[uint3(tid.xy, os)] = LeakyRelu01(acc);
    }
}

// Entry 3: Tiled + Inverted-Loop Conv3x3 (stride=1 or stride=2) + LeakyReLU(0.1)
// Loads each input slice ONCE into SLM instead of oslices*9 times from texture memory.
[numthreads(8, 8, 1)]
void CS_EncConv3x3(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint base = gLayerOffsets[gLayerId];
    const uint islices = gInSlices;
    const uint oslices = gOutSlices; // max 12 (48ch)
    const int2 srcSz = (int2)gSrcSize;
    const uint stride = gStride;     // 1 or 2
    const uint tileW = (stride == 2u) ? 18u : 10u;
    const uint totalTexels = tileW * tileW;
    const int2 groupOrigin = int2(gid.xy) * (int)(8u * stride) - int2(1, 1);
    const uint lid = gtid.y * 8u + gtid.x;
    const bool inBounds = (tid.x < gDstSize.x && tid.y < gDstSize.y);

    float16_t4 acc[12];
    if (inBounds) {
        for (uint os = 0; os < oslices; ++os) {
            acc[os] = gWeights[base + os];
        }
    }

    const uint ty0 = gtid.y * stride;
    const uint tx0 = gtid.x * stride;
    const uint wStart = base + oslices;

    for (uint isl = 0; isl < islices; ++isl) {
        for (uint idx = lid; idx < totalTexels; idx += 64u) {
            uint ty = idx / tileW;
            uint tx = idx - ty * tileW;
            gsEncTile[ty][tx] = LoadZeroPad(gFeatIn, groupOrigin + int2((int)tx, (int)ty), isl, srcSz);
        }
        GroupMemoryBarrierWithGroupSync();

        if (inBounds) {
            float16_t4 p0 = gsEncTile[ty0 + 0u][tx0 + 0u];
            float16_t4 p1 = gsEncTile[ty0 + 0u][tx0 + 1u];
            float16_t4 p2 = gsEncTile[ty0 + 0u][tx0 + 2u];
            float16_t4 p3 = gsEncTile[ty0 + 1u][tx0 + 0u];
            float16_t4 p4 = gsEncTile[ty0 + 1u][tx0 + 1u];
            float16_t4 p5 = gsEncTile[ty0 + 1u][tx0 + 2u];
            float16_t4 p6 = gsEncTile[ty0 + 2u][tx0 + 0u];
            float16_t4 p7 = gsEncTile[ty0 + 2u][tx0 + 1u];
            float16_t4 p8 = gsEncTile[ty0 + 2u][tx0 + 2u];

            if (oslices == 8u) {
                [unroll]
                for (uint os = 0; os < 8u; ++os) {
                    uint ocBase = os * 4u;
                    uint wb0 = wStart + ((ocBase + 0u) * islices + isl) * 9u;
                    uint wb1 = wStart + ((ocBase + 1u) * islices + isl) * 9u;
                    uint wb2 = wStart + ((ocBase + 2u) * islices + isl) * 9u;
                    uint wb3 = wStart + ((ocBase + 3u) * islices + isl) * 9u;
                    acc[os].x += dot(p0, gWeights[wb0 + 0u]) + dot(p1, gWeights[wb0 + 1u]) + dot(p2, gWeights[wb0 + 2u])
                               + dot(p3, gWeights[wb0 + 3u]) + dot(p4, gWeights[wb0 + 4u]) + dot(p5, gWeights[wb0 + 5u])
                               + dot(p6, gWeights[wb0 + 6u]) + dot(p7, gWeights[wb0 + 7u]) + dot(p8, gWeights[wb0 + 8u]);
                    acc[os].y += dot(p0, gWeights[wb1 + 0u]) + dot(p1, gWeights[wb1 + 1u]) + dot(p2, gWeights[wb1 + 2u])
                               + dot(p3, gWeights[wb1 + 3u]) + dot(p4, gWeights[wb1 + 4u]) + dot(p5, gWeights[wb1 + 5u])
                               + dot(p6, gWeights[wb1 + 6u]) + dot(p7, gWeights[wb1 + 7u]) + dot(p8, gWeights[wb1 + 8u]);
                    acc[os].z += dot(p0, gWeights[wb2 + 0u]) + dot(p1, gWeights[wb2 + 1u]) + dot(p2, gWeights[wb2 + 2u])
                               + dot(p3, gWeights[wb2 + 3u]) + dot(p4, gWeights[wb2 + 4u]) + dot(p5, gWeights[wb2 + 5u])
                               + dot(p6, gWeights[wb2 + 6u]) + dot(p7, gWeights[wb2 + 7u]) + dot(p8, gWeights[wb2 + 8u]);
                    acc[os].w += dot(p0, gWeights[wb3 + 0u]) + dot(p1, gWeights[wb3 + 1u]) + dot(p2, gWeights[wb3 + 2u])
                               + dot(p3, gWeights[wb3 + 3u]) + dot(p4, gWeights[wb3 + 4u]) + dot(p5, gWeights[wb3 + 5u])
                               + dot(p6, gWeights[wb3 + 6u]) + dot(p7, gWeights[wb3 + 7u]) + dot(p8, gWeights[wb3 + 8u]);
                }
            } else if (oslices == 10u) {
                [unroll]
                for (uint os = 0; os < 10u; ++os) {
                    uint ocBase = os * 4u;
                    uint wb0 = wStart + ((ocBase + 0u) * islices + isl) * 9u;
                    uint wb1 = wStart + ((ocBase + 1u) * islices + isl) * 9u;
                    uint wb2 = wStart + ((ocBase + 2u) * islices + isl) * 9u;
                    uint wb3 = wStart + ((ocBase + 3u) * islices + isl) * 9u;
                    acc[os].x += dot(p0, gWeights[wb0 + 0u]) + dot(p1, gWeights[wb0 + 1u]) + dot(p2, gWeights[wb0 + 2u])
                               + dot(p3, gWeights[wb0 + 3u]) + dot(p4, gWeights[wb0 + 4u]) + dot(p5, gWeights[wb0 + 5u])
                               + dot(p6, gWeights[wb0 + 6u]) + dot(p7, gWeights[wb0 + 7u]) + dot(p8, gWeights[wb0 + 8u]);
                    acc[os].y += dot(p0, gWeights[wb1 + 0u]) + dot(p1, gWeights[wb1 + 1u]) + dot(p2, gWeights[wb1 + 2u])
                               + dot(p3, gWeights[wb1 + 3u]) + dot(p4, gWeights[wb1 + 4u]) + dot(p5, gWeights[wb1 + 5u])
                               + dot(p6, gWeights[wb1 + 6u]) + dot(p7, gWeights[wb1 + 7u]) + dot(p8, gWeights[wb1 + 8u]);
                    acc[os].z += dot(p0, gWeights[wb2 + 0u]) + dot(p1, gWeights[wb2 + 1u]) + dot(p2, gWeights[wb2 + 2u])
                               + dot(p3, gWeights[wb2 + 3u]) + dot(p4, gWeights[wb2 + 4u]) + dot(p5, gWeights[wb2 + 5u])
                               + dot(p6, gWeights[wb2 + 6u]) + dot(p7, gWeights[wb2 + 7u]) + dot(p8, gWeights[wb2 + 8u]);
                    acc[os].w += dot(p0, gWeights[wb3 + 0u]) + dot(p1, gWeights[wb3 + 1u]) + dot(p2, gWeights[wb3 + 2u])
                               + dot(p3, gWeights[wb3 + 3u]) + dot(p4, gWeights[wb3 + 4u]) + dot(p5, gWeights[wb3 + 5u])
                               + dot(p6, gWeights[wb3 + 6u]) + dot(p7, gWeights[wb3 + 7u]) + dot(p8, gWeights[wb3 + 8u]);
                }
            } else {
                for (uint os = 0; os < oslices; ++os) {
                    uint ocBase = os * 4u;
                    [unroll]
                    for (uint lane = 0; lane < 4u; ++lane) {
                        uint wBase = wStart + ((ocBase + lane) * islices + isl) * 9u;
                        float16_t sum = dot(p0, gWeights[wBase + 0u])
                                      + dot(p1, gWeights[wBase + 1u])
                                      + dot(p2, gWeights[wBase + 2u])
                                      + dot(p3, gWeights[wBase + 3u])
                                      + dot(p4, gWeights[wBase + 4u])
                                      + dot(p5, gWeights[wBase + 5u])
                                      + dot(p6, gWeights[wBase + 6u])
                                      + dot(p7, gWeights[wBase + 7u])
                                      + dot(p8, gWeights[wBase + 8u]);
                        acc[os][lane] += sum;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds) return;

    for (uint os2 = 0; os2 < oslices; ++os2) {
        gFeatOut[uint3(tid.xy, os2)] = LeakyRelu01(acc[os2]);
    }
}

// Entry 4 (FSNW v9 / FlowFastNet): s4 — Conv4x4 stride=4 pad=0 from RGB -> 24ch (6 slices) + LeakyReLU(0.1)
// Non-overlapping 4x4 input blocks: zero SLM needed, inverted loop -> ~20 VGPRs.
[numthreads(8, 8, 1)]
void CS_FastEnc_Conv4x4S4(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gDstSize.x || tid.y >= gDstSize.y) return;

    const uint base = gLayerOffsets[gLayerId];
    const uint wStart = base + 6u; // 6 bias vec4s for 24ch
    const int2 maxSrc = int2(gSrcSize) - int2(1, 1);
    const int2 srcBase = int2(tid.xy) * 4;

    float16_t4 acc[6];
    [unroll]
    for (uint os0 = 0; os0 < 6u; ++os0) {
        acc[os0] = gWeights[base + os0];
    }

    [unroll]
    for (uint ky = 0; ky < 4u; ++ky) {
        [unroll]
        for (uint kx = 0; kx < 4u; ++kx) {
            uint k = ky * 4u + kx;
            int2 sp = min(srcBase + int2((int)kx, (int)ky), maxSrc);
            float3 c = gRgbIn.Load(int3(sp, 0)).rgb;
            float16_t4 xv = float16_t4((float16_t)c.r, (float16_t)c.g, (float16_t)c.b, (float16_t)0.0h);

            [unroll]
            for (uint os = 0; os < 6u; ++os) {
                uint ocBase = os * 4u;
                acc[os].x += dot(xv, gWeights[wStart + (ocBase + 0u) * 16u + k]);
                acc[os].y += dot(xv, gWeights[wStart + (ocBase + 1u) * 16u + k]);
                acc[os].z += dot(xv, gWeights[wStart + (ocBase + 2u) * 16u + k]);
                acc[os].w += dot(xv, gWeights[wStart + (ocBase + 3u) * 16u + k]);
            }
        }
    }

    [unroll]
    for (uint os2 = 0; os2 < 6u; ++os2) {
        gFeatOut[uint3(tid.xy, os2)] = LeakyRelu01(acc[os2]);
    }
}
