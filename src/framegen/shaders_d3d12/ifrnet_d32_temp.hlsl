// OSFG / FlowFastNet v4.6 Temporal (FSNW v11) — Temporal d32 Input Builder (cs_6_2 FP16).
// Assembles [fa32(40), fb32(40), corr_d1,2,4,8(36), t(1), prev_flow(4), has_prev(1)] = 122ch (31 vec4 slices).
// Compile: dxc.exe -T cs_6_2 -E CS_BuildInputD32Temp -enable-16bit-types -Fo CS_BuildInputD32Temp.cso ifrnet_d32_temp.hlsl
#include "ifrnet_common.hlsli"

cbuffer DecCb : register(b0) {
    uint2 gSize;
    uint2 gPrevSize;
    uint  gInCh;
    uint  gMidCh;
    uint  gOutCh;
    uint  gFeatCh;
    uint  gCtxInCh;
    uint  gDwDilation;
    uint  gOutKernel;
    uint  gBaseLayer;
    uint  gMoeOffset;
    float gTParam;
    uint  gLevelFlags;  // bit4 (16): hasPrevFlow valid
    uint  _pad;
};

Texture2DArray<float16_t4>   gFa      : register(t3); // 10 slices (40ch)
Texture2DArray<float16_t4>   gFb      : register(t4); // 10 slices (40ch)
Texture2DArray<float16_t4>   gPrevOut : register(t5); // 1 slice: [prev_f01.xy, prev_f10.xy] at 1/32
RWTexture2DArray<float16_t4> gOut0    : register(u0); // 31 slices (122ch padded to 124)

[numthreads(8, 8, 1)]
void CS_BuildInputD32Temp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gSize.x || tid.y >= gSize.y) return;

    const int2 p = int2(tid.xy);
    const int2 sz = (int2)gSize;

    float4 fa[10];
    float4 fbCenter[10];
    float sqA = 0.0f;
    float sqB0 = 0.0f;
    [unroll]
    for (uint s = 0; s < 10; ++s) {
        float16_t4 a = gFa.Load(int4(p.x, p.y, s, 0));
        float16_t4 b = gFb.Load(int4(p.x, p.y, s, 0));
        gOut0[uint3(tid.xy, s)]      = a;
        gOut0[uint3(tid.xy, 10 + s)] = b;
        fa[s] = float4(a);
        fbCenter[s] = float4(b);
        sqA  += dot(fa[s], fa[s]);
        sqB0 += dot(fbCenter[s], fbCenter[s]);
    }
    const float invA = rsqrt(sqA + 1e-4f);
    float dotCenter = 0.0f;
    [unroll]
    for (uint s = 0; s < 10; ++s) {
        fa[s] *= invA;
        dotCenter += dot(fa[s], fbCenter[s]);
    }
    const float corrCenter = dotCenter * rsqrt(sqB0 + 1e-4f);

    // 36 corr + 1 t + 4 prev_flow + 1 has_prev = 42ch -> 11 slices (slices 20..30)
    float tailBuf[44];
    [unroll]
    for (uint i = 0; i < 44; ++i) tailBuf[i] = 0.0f;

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
                    tailBuf[cIdx++] = corrCenter;
                } else {
                    int2 q = clamp(p + int2(dx * dil, dy * dil), int2(0, 0), sz - 1);
                    float sqB = 0.0f;
                    float dotAB = 0.0f;
                    [unroll]
                    for (uint s = 0; s < 10; ++s) {
                        float4 bv = float4(gFb.Load(int4(q.x, q.y, s, 0)));
                        sqB += dot(bv, bv);
                        dotAB += dot(fa[s], bv);
                    }
                    tailBuf[cIdx++] = dotAB * rsqrt(sqB + 1e-4f);
                }
            }
        }
    }

    tailBuf[36] = gTParam;
    if ((gLevelFlags & 16u) != 0u) {
        float4 pf = clamp(float4(gPrevOut.Load(int4(p.x, p.y, 0, 0))), -8.0f, 8.0f);
        tailBuf[37] = pf.x;
        tailBuf[38] = pf.y;
        tailBuf[39] = pf.z;
        tailBuf[40] = pf.w;
        tailBuf[41] = 1.0f;
    }

    [unroll]
    for (uint cs = 0; cs < 11; ++cs) {
        gOut0[uint3(tid.xy, 20 + cs)] = float16_t4(
            (float16_t)tailBuf[cs * 4 + 0],
            (float16_t)tailBuf[cs * 4 + 1],
            (float16_t)tailBuf[cs * 4 + 2],
            (float16_t)tailBuf[cs * 4 + 3]
        );
    }
}
