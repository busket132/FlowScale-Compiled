// OSFG / FlowIFRNetLite (FSNW v8) — Fused PostWarpSynthHead at 1/4 flow resolution (D3D12 cs_6_2 FP16).
// Runs ONCE per real frame pair in a SINGLE compute dispatch via a 10x10 groupshared tile (3.2 KB TGSM):
//   1. Builds 30-ch input [wa4(3), wb4(3), err4(3), f01_4*0.1(2), f10_4*0.1(2), mask_4(1), z4(16)]
//   2. in_proj: PW1x1 (30 -> 16) + LeakyReLU(0.1) -> stored into gsSynthH[10][10][4]
//   3. dw:      DW3x3 (16, pad=1) + LeakyReLU(0.1) + residual (+ h)
//   4. out_conv: PW1x1 (16 -> 4) -> [delta_mask, 0.25*tanh(res_rgb)]
//   5. Outputs 3-slice packed_4:
//        slice 0: [f01_4.x, f01_4.y, f10_4.x, f10_4.y]
//        slice 1: [mask_4 + delta_mask, res_rgb.r, res_rgb.g, res_rgb.b]
//        slice 2: [guide_lr, flow_spread, 0, 0]  (luma guide + 3x3 max motion-boundary spread)
#include "ifrnet_common.hlsli"

cbuffer SynthCb : register(b0) {
    uint2 gSize4;       // 1/4 flow resolution (w4, h4)
    uint  gBaseLayer;   // L8_SYNTH_IN = 26 (26=in_proj, 27=dw, 28=out_conv)
    uint  _pad;
};

StructuredBuffer<float16_t4> gWeights      : register(t0);
StructuredBuffer<uint>       gLayerOffsets : register(t1);
Texture2D<float4>            gPrevRgb      : register(t2);
Texture2D<float4>            gCurRgb       : register(t3);
Texture2DArray<float16_t4>   gDec4Out      : register(t4); // 6 slices: [f01(2), f10(2), mask(1), z4(16)]

#ifdef XE_R16
RWTexture2D<float> gSpreadOut : register(u1);
#endif
RWTexture2DArray<float16_t4> gPacked4Out   : register(u0); // 3 slices output
SamplerState                 gLinearClamp  : register(s0);

// 10x10x4 * 8 bytes (3,200 B) + 10x10 * 8 bytes (800 B) = 4,000 bytes TGSM
groupshared float16_t4 gsSynthH[10][10][4];
groupshared float16_t4 gsFlow[10][10];

[numthreads(8, 8, 1)]
void CS_PostWarpSynthLite(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const int2 sz4 = (int2)gSize4;
    const float2 invSz4 = 1.0f / float2(gSize4);
    const uint lid = gtid.y * 8u + gtid.x;
    const int2 groupOrigin = int2(gid.xy) * 8 - int2(1, 1);

    const uint inProjBase = gLayerOffsets[gBaseLayer + 0u]; // 30 -> 16 (islices=8, mslices=4)
    const uint dwBase     = gLayerOffsets[gBaseLayer + 1u]; // DW3x3 (16)
    const uint outBase    = gLayerOffsets[gBaseLayer + 2u]; // 16 -> 4 (islices=4, oslices=1)

    // Step 1: Cooperatively compute in_proj(30 -> 16) on 10x10 tile (exact zero-pad outside bounds)
    for (uint idx = lid; idx < 100u; idx += 64u) {
        uint ty = idx / 10u;
        uint tx = idx - ty * 10u;
        int2 p = groupOrigin + int2((int)tx, (int)ty);
        if (p.x < 0 || p.y < 0 || p.x >= sz4.x || p.y >= sz4.y) {
            int2 pc = clamp(p, int2(0, 0), sz4 - int2(1, 1));
            gsFlow[ty][tx] = gDec4Out.Load(int4(pc.x, pc.y, 0, 0));
            [unroll]
            for (uint os = 0; os < 4; ++os) {
                gsSynthH[ty][tx][os] = (float16_t4)0.0h;
            }
        } else {
            float16_t4 s0 = gDec4Out.Load(int4(p.x, p.y, 0, 0));
            gsFlow[ty][tx] = s0;
            float16_t4 s1 = gDec4Out.Load(int4(p.x, p.y, 1, 0));
            float16_t4 s2 = gDec4Out.Load(int4(p.x, p.y, 2, 0));
            float16_t4 s3 = gDec4Out.Load(int4(p.x, p.y, 3, 0));
            float16_t4 s4 = gDec4Out.Load(int4(p.x, p.y, 4, 0));
            float16_t4 s5 = gDec4Out.Load(int4(p.x, p.y, 5, 0));

            float2 f01 = float2(s0.xy);
            float2 f10 = float2(s0.zw);
            float  msk = (float)s1.x;

            float2 uvA = (float2(p) + 0.5f + f01) * invSz4;
            float2 uvB = (float2(p) + 0.5f + f10) * invSz4;
            float3 wa4  = gPrevRgb.SampleLevel(gLinearClamp, uvA, 0).rgb;
            float3 wb4  = gCurRgb.SampleLevel(gLinearClamp, uvB, 0).rgb;
            float3 err4 = abs(wa4 - wb4);

            // Pack 30-channel input [wa4(3), wb4(3), err4(3), f01*0.1(2), f10*0.1(2), mask(1), z4(16)] -> 8 vec4h
            float16_t4 x[8];
            x[0] = float16_t4((float16_t)wa4.r, (float16_t)wa4.g, (float16_t)wa4.b, (float16_t)wb4.r);
            x[1] = float16_t4((float16_t)wb4.g, (float16_t)wb4.b, (float16_t)err4.r, (float16_t)err4.g);
            x[2] = float16_t4((float16_t)err4.b, (float16_t)(f01.x * 0.1f), (float16_t)(f01.y * 0.1f), (float16_t)(f10.x * 0.1f));
            x[3] = float16_t4((float16_t)(f10.y * 0.1f), (float16_t)msk, s1.y, s1.z);
            x[4] = float16_t4(s1.w, s2.x, s2.y, s2.z);
            x[5] = float16_t4(s2.w, s3.x, s3.y, s3.z);
            x[6] = float16_t4(s3.w, s4.x, s4.y, s4.z);
            x[7] = float16_t4(s4.w, s5.x, (float16_t)0.0h, (float16_t)0.0h);

            float4 acc[4];
            [unroll]
            for (uint os = 0; os < 4; ++os) {
                acc[os] = float4(gWeights[inProjBase + os]);
            }
            const uint wStart = inProjBase + 4u;
            [unroll]
            for (uint isl = 0; isl < 8; ++isl) {
                float16_t4 xv = x[isl];
                [unroll]
                for (uint os = 0; os < 4; ++os) {
                    uint ocBase = os * 4u;
                    acc[os].x += (float)dot(xv, gWeights[wStart + (ocBase + 0u) * 8u + isl]);
                    acc[os].y += (float)dot(xv, gWeights[wStart + (ocBase + 1u) * 8u + isl]);
                    acc[os].z += (float)dot(xv, gWeights[wStart + (ocBase + 2u) * 8u + isl]);
                    acc[os].w += (float)dot(xv, gWeights[wStart + (ocBase + 3u) * 8u + isl]);
                }
            }
            [unroll]
            for (uint os = 0; os < 4; ++os) {
                gsSynthH[ty][tx][os] = LeakyRelu01(float16_t4(acc[os]));
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= gSize4.x || tid.y >= gSize4.y) return;

    // Step 2: DW3x3 (16ch) + LeakyReLU(0.1) + residual (+ h)
    float16_t4 hOut[4];
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        float4 acc = float4(gWeights[dwBase + s]);
        uint wBase = dwBase + 4u + s * 9u;
        [unroll]
        for (int ky = 0; ky < 3; ++ky) {
            [unroll]
            for (int kx = 0; kx < 3; ++kx) {
                acc += float4(gsSynthH[gtid.y + (uint)ky][gtid.x + (uint)kx][s] * gWeights[wBase + (uint)(ky * 3 + kx)]);
            }
        }
        hOut[s] = gsSynthH[gtid.y + 1u][gtid.x + 1u][s] + LeakyRelu01(float16_t4(acc));
    }

    // Step 3: out_conv PW1x1 (16 -> 4)
    float4 synOut = float4(gWeights[outBase + 0u]);
    [unroll]
    for (uint lane = 0; lane < 4; ++lane) {
        uint wBase = outBase + 1u + lane * 4u;
        float sum = 0.0f;
        [unroll]
        for (uint isl = 0; isl < 4; ++isl) {
            sum += (float)dot(hOut[isl], gWeights[wBase + isl]);
        }
        synOut[lane] += sum;
    }

    // Step 4: Pack final [f01_4, f10_4], [mask_final, res_final], [guide_lr, flow_spread]
    float16_t4 s0Center = gsFlow[gtid.y + 1u][gtid.x + 1u];
    float mskCenter = (float)gDec4Out.Load(int4(tid.xy, 1, 0)).x;
    float maskFinal = mskCenter + synOut.x;
    float3 resFinal = 0.25f * tanh(synOut.yzw);

    // 3x3 local motion-boundary spread in 1/4-res flow pixels (SLM-only, zero extra DRAM reads)
    float4 fc = float4(s0Center);
    float flowSpread = 0.0f;
    [unroll]
    for (int ky = 0; ky < 3; ++ky) {
        [unroll]
        for (int kx = 0; kx < 3; ++kx) {
            float4 fn = float4(gsFlow[gtid.y + (uint)ky][gtid.x + (uint)kx]);
#ifdef XE_SYNTH
            float2 da = fn.xy - fc.xy;
            float2 db = fn.zw - fc.zw;
            flowSpread = max(flowSpread, max(dot(da,da), dot(db,db)));
#else
            float d01 = length(fn.xy - fc.xy);
            float d10 = length(fn.zw - fc.zw);
            flowSpread = max(flowSpread, max(d01, d10));
#endif
        }
    }

#ifdef XE_SYNTH
    // sqrt is monotone. v10 warp consumes only slice 2.y, never the luma guide.
    flowSpread = sqrt(flowSpread);
    const float guideLr = 0.0f;
#else
    float2 uv0 = (float2(tid.xy) + 0.5f) * invSz4;
    float3 p4 = gPrevRgb.SampleLevel(gLinearClamp, uv0, 0).rgb;
    float3 c4 = gCurRgb.SampleLevel(gLinearClamp, uv0, 0).rgb;
    float guideLr = 0.5f * (dot(p4, float3(0.299f, 0.587f, 0.114f)) + dot(c4, float3(0.299f, 0.587f, 0.114f)));

#endif
    gPacked4Out[uint3(tid.xy, 0)] = s0Center;
    gPacked4Out[uint3(tid.xy, 1)] = float16_t4((float16_t)maskFinal, (float16_t)resFinal.r, (float16_t)resFinal.g, (float16_t)resFinal.b);
#ifdef XE_R16
    gSpreadOut[tid.xy] = (float)(float16_t)min(flowSpread, 64.0f);
#else
    gPacked4Out[uint3(tid.xy, 2)] = float16_t4((float16_t)guideLr, (float16_t)min(flowSpread, 64.0f), (float16_t)0.0h, (float16_t)0.0h);
#endif
}
