// v27 Split-Shader FlowCorrSynth (cs_5_0):
// Split into 7 tiny specialized entry points to eliminate FXC uber-shader register spilling
// and avoid reserving groupshared SLM on passes that don't use it (5-6x speedup on Iris Xe & dGPU).

Texture2D<float4> prevTex        : register(t0);
Texture2D<float4> curTex         : register(t1);
Texture2DArray<float4> srcArr    : register(t2);
Texture2DArray<float4> auxArr    : register(t3);
StructuredBuffer<float4> weights : register(t4);
Texture2DArray<float4> auxArr2   : register(t5);

SamplerState samLinear           : register(s1);

RWTexture2DArray<float4> dstArr  : register(u0);
RWTexture2D<float4> dstFlow      : register(u1);
RWTexture2D<float4> dstMask      : register(u2);

cbuffer NeuralCb : register(b0)
{
    uint2 dstSize;
    uint2 srcSize;
    uint2 fullSize;
    uint2 arrSize;
    uint  mode;
    uint  inCh;
    uint  outCh;
    uint  act;        // 0:linear, 1:leaky0.1, 2:leaky0.1+tileSkip, 3:linear+tileSkip
    uint  wOff;
    uint  bOff;
    uint  wOff2;
    uint  bOff2;
    float tParam;
    uint  dilation;
    uint2 priorSize;
};

groupshared min16float4 sTile[100]; // Used ONLY by mainConv3x3, mainDwPw, mainEnc1Norm
groupshared uint sAnyOcc;

float4 ReadCh4(Texture2DArray<float4> arr, int2 p, int2 maxP, uint slice)
{
    int2 cp = clamp(p, int2(0, 0), maxP);
    return arr.Load(int4(cp, slice, 0));
}

float2 ScaleUv(float2 uv, uint2 sz)
{
    float2 invArr = 1.0 / float2(arrSize);
    float2 scale = float2(sz) * invArr;
    float2 minUv = 0.5 * invArr;
    float2 maxUv = (float2(sz) - 0.5) * invArr;
    return clamp(uv * scale, minUv, max(minUv, maxUv));
}

float2 ScaleSrcUv(float2 uv)
{
    return ScaleUv(uv, srcSize);
}

// Fast anti-aliased downsample: 1 tap for ratio <= 8.5, 2x2 (4 taps) above (never 4x4=16 taps!)
float3 SampleFastBox(Texture2D<float4> tex, float2 uv, float2 dstTexel)
{
    const float ratio = float(fullSize.x) / float(max(1u, dstSize.x));
    if (ratio <= 8.5)
    {
        return tex.SampleLevel(samLinear, uv, 0).rgb;
    }
    const float2 o = dstTexel * 0.25;
    return 0.25 * (
        tex.SampleLevel(samLinear, uv + float2(-o.x, -o.y), 0).rgb +
        tex.SampleLevel(samLinear, uv + float2( o.x, -o.y), 0).rgb +
        tex.SampleLevel(samLinear, uv + float2(-o.x,  o.y), 0).rgb +
        tex.SampleLevel(samLinear, uv + float2( o.x,  o.y), 0).rgb
    );
}


// Anti-aliased 4x4 box ONLY for coarse b32/b16 (ratio > 16.0, tiny grids -> <0.02 ms, prevents wall/ledge aliasing)
float3 SampleBoxCoarse(Texture2D<float4> tex, float2 uv, float2 dstTexel)
{
    const float ratio = float(fullSize.x) / float(max(1u, dstSize.x));
    if (ratio <= 16.0)
    {
        return SampleFastBox(tex, uv, dstTexel);
    }
    float3 acc = 0.0;
    [unroll] for (int iy = 0; iy < 4; ++iy)
    {
        float oy = (float(iy) - 1.5) * 0.25 * dstTexel.y;
        [unroll] for (int ix = 0; ix < 4; ++ix)
        {
            float ox = (float(ix) - 1.5) * 0.25 * dstTexel.x;
            acc += tex.SampleLevel(samLinear, uv + float2(ox, oy), 0).rgb;
        }
    }
    return acc * 0.0625;
}

// ============================================================================
// 1) mainConv3x3 (mode 1): 3x3 Conv + groupshared 10x10 sTile + tile early-out
// ============================================================================
[numthreads(8, 8, 1)]
void mainConv3x3(uint3 dt : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    const uint os = gid.z;
    const uint outSlices = (outCh + 3) / 4;
    const uint oc0 = os * 4;
    const uint inSlices = (inCh + 3) / 4;
    const int2 tileOrigin = int2(gid.xy) * 8 - 1;
    const int2 srcMaxP = int2(srcSize) - 1;

    if (act == 2 || act == 3)
    {
        if (gidx == 0) sAnyOcc = 0;
        GroupMemoryBarrierWithGroupSync();
        uint localOcc = 0;
        [unroll] for (uint idx = gidx; idx < 100; idx += 64)
        {
            int2 tp = tileOrigin + int2(idx % 10, idx / 10);
            if (act == 3)
            {
                if (ReadCh4(srcArr, tp, srcMaxP, 7).x > 0.5) localOcc = 1;
            }
            else if (inCh == 24)
            {
                if (ReadCh4(srcArr, tp, srcMaxP, 5).w > 0.001) localOcc = 1;
            }
            else
            {
                if (ReadCh4(srcArr, tp, srcMaxP, 4).z > 0.5) localOcc = 1;
            }
        }
        if (localOcc != 0) InterlockedOr(sAnyOcc, 1);
        GroupMemoryBarrierWithGroupSync();
        if (sAnyOcc == 0)
        {
            if (dt.x < dstSize.x && dt.y < dstSize.y)
            {
                if (os < outSlices) dstArr[uint3(dt.xy, os)] = float4(0.0, 0.0, 0.0, 0.0);
                if (act == 2 && os == 0) dstArr[uint3(dt.xy, 7)] = float4(0.0, 0.0, 0.0, 0.0);
            }
            return;
        }
    }

    min16float4 acc = (os < outSlices) ? min16float4(weights[bOff + os]) : min16float4(0, 0, 0, 0);

    for (uint is = 0; is < inSlices; ++is)
    {
        if (gidx < 64)
        {
            int2 lp = int2(gidx % 10, gidx / 10);
            sTile[gidx] = min16float4(ReadCh4(srcArr, tileOrigin + lp, srcMaxP, is));
        }
        if (gidx < 36)
        {
            uint idx2 = gidx + 64;
            int2 lp2 = int2(idx2 % 10, idx2 / 10);
            sTile[idx2] = min16float4(ReadCh4(srcArr, tileOrigin + lp2, srcMaxP, is));
        }
        GroupMemoryBarrierWithGroupSync();

        const uint row0 = wOff + ((oc0 + 0) * inSlices + is) * 9;
        const uint row1 = wOff + ((oc0 + 1) * inSlices + is) * 9;
        const uint row2 = wOff + ((oc0 + 2) * inSlices + is) * 9;
        const uint row3 = wOff + ((oc0 + 3) * inSlices + is) * 9;

        [unroll] for (uint ky = 0; ky < 3; ++ky)
        {
            [unroll] for (uint kx = 0; kx < 3; ++kx)
            {
                const uint kIdx = ky * 3 + kx;
                min16float4 v = sTile[(gt.y + ky) * 10 + (gt.x + kx)];
                if (oc0 + 0 < outCh) acc.x += dot(v, min16float4(weights[row0 + kIdx]));
                if (oc0 + 1 < outCh) acc.y += dot(v, min16float4(weights[row1 + kIdx]));
                if (oc0 + 2 < outCh) acc.z += dot(v, min16float4(weights[row2 + kIdx]));
                if (oc0 + 3 < outCh) acc.w += dot(v, min16float4(weights[row3 + kIdx]));
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (dt.x < dstSize.x && dt.y < dstSize.y && os < outSlices)
    {
        if (act == 1 || act == 2) acc = max(acc, acc * min16float(0.1));
        dstArr[uint3(dt.xy, os)] = float4(acc);
        if (act == 2 && os == 0) dstArr[uint3(dt.xy, 7)] = float4(1.0, 0.0, 0.0, 0.0);
    }
}

// ============================================================================
// 2) mainDwPw (mode 2): Fused DWConv3x3 + PWConv1x1 + groupshared sTile
// ============================================================================
[numthreads(8, 8, 1)]
void mainDwPw(uint3 dt : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    const int2 p = int2(dt.xy);
    const int2 maxP = int2(dstSize) - 1;
    const uint os = gid.z;
    const uint slices = (outCh + 3) / 4;
    const uint oc0 = os * 4;
    const int dil = max(1, int(dilation));

    if (act == 2)
    {
        if (gidx == 0) sAnyOcc = 0;
        GroupMemoryBarrierWithGroupSync();
        const int2 tileOrigin0 = int2(gid.xy) * 8 - dil;
        uint localAct = 0;
        [unroll] for (uint idx = gidx; idx < 100; idx += 64)
        {
            int2 tp = tileOrigin0 + int2(idx % 10, idx / 10) * dil;
            if (ReadCh4(srcArr, tp, maxP, 7).x > 0.5) localAct = 1;
        }
        if (localAct != 0) InterlockedOr(sAnyOcc, 1);
        GroupMemoryBarrierWithGroupSync();
        if (sAnyOcc == 0)
        {
            if (dt.x < dstSize.x && dt.y < dstSize.y && os < slices)
            {
                dstArr[uint3(dt.xy, os)] = float4(0.0, 0.0, 0.0, 0.0);
                if (os == 0) dstArr[uint3(dt.xy, 7)] = float4(0.0, 0.0, 0.0, 0.0);
            }
            return;
        }
    }

    min16float4 acc = (os < slices) ? min16float4(weights[bOff2 + os]) : min16float4(0, 0, 0, 0);

    if (dil == 1)
    {
        const int2 tileOrigin = int2(gid.xy) * 8 - 1;
        for (uint is = 0; is < slices; ++is)
        {
            if (gidx < 64)
            {
                int2 lp = int2(gidx % 10, gidx / 10);
                sTile[gidx] = min16float4(ReadCh4(srcArr, tileOrigin + lp, maxP, is));
            }
            if (gidx < 36)
            {
                uint idx2 = gidx + 64;
                int2 lp2 = int2(idx2 % 10, idx2 / 10);
                sTile[idx2] = min16float4(ReadCh4(srcArr, tileOrigin + lp2, maxP, is));
            }
            GroupMemoryBarrierWithGroupSync();

            min16float4 dw = min16float4(weights[bOff + is]);
            const uint dwBase = wOff + is * 9;
            [unroll] for (uint ky = 0; ky < 3; ++ky)
            {
                [unroll] for (uint kx = 0; kx < 3; ++kx)
                {
                    const uint kIdx = ky * 3 + kx;
                    dw += sTile[(gt.y + ky) * 10 + (gt.x + kx)] * min16float4(weights[dwBase + kIdx]);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (oc0 + 0 < outCh) acc.x += dot(dw, min16float4(weights[wOff2 + (oc0 + 0) * slices + is]));
            if (oc0 + 1 < outCh) acc.y += dot(dw, min16float4(weights[wOff2 + (oc0 + 1) * slices + is]));
            if (oc0 + 2 < outCh) acc.z += dot(dw, min16float4(weights[wOff2 + (oc0 + 2) * slices + is]));
            if (oc0 + 3 < outCh) acc.w += dot(dw, min16float4(weights[wOff2 + (oc0 + 3) * slices + is]));
        }
    }
    else if (dt.x < dstSize.x && dt.y < dstSize.y && os < slices)
    {
        for (uint is = 0; is < slices; ++is)
        {
            min16float4 dw = min16float4(weights[bOff + is]);
            const uint dwBase = wOff + is * 9;
            [unroll] for (int ky = -1; ky <= 1; ++ky)
            {
                [unroll] for (int kx = -1; kx <= 1; ++kx)
                {
                    const uint kIdx = uint((ky + 1) * 3 + (kx + 1));
                    min16float4 v = min16float4(ReadCh4(srcArr, p + int2(kx, ky) * dil, maxP, is));
                    dw += v * min16float4(weights[dwBase + kIdx]);
                }
            }
            if (oc0 + 0 < outCh) acc.x += dot(dw, min16float4(weights[wOff2 + (oc0 + 0) * slices + is]));
            if (oc0 + 1 < outCh) acc.y += dot(dw, min16float4(weights[wOff2 + (oc0 + 1) * slices + is]));
            if (oc0 + 2 < outCh) acc.z += dot(dw, min16float4(weights[wOff2 + (oc0 + 2) * slices + is]));
            if (oc0 + 3 < outCh) acc.w += dot(dw, min16float4(weights[wOff2 + (oc0 + 3) * slices + is]));
        }
    }

    if (dt.x < dstSize.x && dt.y < dstSize.y && os < slices)
    {
        if (act == 2 && srcArr.Load(int4(p, 7, 0)).x < 0.5)
        {
            dstArr[uint3(dt.xy, os)] = float4(0.0, 0.0, 0.0, 0.0);
            if (os == 0) dstArr[uint3(dt.xy, 7)] = float4(0.0, 0.0, 0.0, 0.0);
        }
        else
        {
            if (act == 1 || act == 2) acc = max(acc, acc * min16float(0.1));
            dstArr[uint3(dt.xy, os)] = float4(acc);
            if (act == 2 && os == 0) dstArr[uint3(dt.xy, 7)] = float4(1.0, 0.0, 0.0, 0.0);
        }
    }
}

// ============================================================================
// 3) mainEnc0 (mode 8): 3->8 Conv3x3 + LeakyReLU (NO groupshared -> max occupancy)
// ============================================================================
[numthreads(8, 8, 1)]
void mainEnc0(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;
    const float2 texel = 1.0 / float2(dstSize);
    const float2 uv0 = (float2(dt.xy) + 0.5) * texel;
    min16float4 acc0 = min16float4(weights[bOff + 0]);
    min16float4 acc1 = min16float4(weights[bOff + 1]);
    [unroll] for (int ky = -1; ky <= 1; ++ky)
    {
        [unroll] for (int kx = -1; kx <= 1; ++kx)
        {
            float2 suv = clamp(uv0 + float2(kx, ky) * texel, 0.5 * texel, 1.0 - 0.5 * texel);
            float3 rgb = (tParam < 0.5) ? SampleFastBox(prevTex, suv, texel) : SampleFastBox(curTex, suv, texel);
            min16float4 v = min16float4(rgb, 0.0);
            const uint kIdx = uint((ky + 1) * 3 + (kx + 1));
            acc0.x += dot(v, min16float4(weights[wOff + 0 * 9 + kIdx]));
            acc0.y += dot(v, min16float4(weights[wOff + 1 * 9 + kIdx]));
            acc0.z += dot(v, min16float4(weights[wOff + 2 * 9 + kIdx]));
            acc0.w += dot(v, min16float4(weights[wOff + 3 * 9 + kIdx]));
            acc1.x += dot(v, min16float4(weights[wOff + 4 * 9 + kIdx]));
            acc1.y += dot(v, min16float4(weights[wOff + 5 * 9 + kIdx]));
            acc1.z += dot(v, min16float4(weights[wOff + 6 * 9 + kIdx]));
            acc1.w += dot(v, min16float4(weights[wOff + 7 * 9 + kIdx]));
        }
    }
    acc0 = max(acc0, acc0 * min16float(0.1));
    acc1 = max(acc1, acc1 * min16float(0.1));
    dstArr[uint3(dt.xy, 0)] = float4(acc0);
    dstArr[uint3(dt.xy, 1)] = float4(acc1);
}

// ============================================================================
// 4) mainEnc1Norm (mode 14): Fused 8->8 Conv3x3 + LeakyReLU + L2-normalize
// ============================================================================
[numthreads(8, 8, 1)]
void mainEnc1Norm(uint3 dt : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    min16float4 acc0 = min16float4(weights[bOff + 0]);
    min16float4 acc1 = min16float4(weights[bOff + 1]);
    const int2 tileOrigin = int2(gid.xy) * 8 - 1;
    const int2 srcMaxP = int2(srcSize) - 1;

    [unroll] for (uint is = 0; is < 2; ++is)
    {
        if (gidx < 64)
        {
            int2 lp = int2(gidx % 10, gidx / 10);
            sTile[gidx] = min16float4(ReadCh4(srcArr, tileOrigin + lp, srcMaxP, is));
        }
        if (gidx < 36)
        {
            uint idx2 = gidx + 64;
            int2 lp2 = int2(idx2 % 10, idx2 / 10);
            sTile[idx2] = min16float4(ReadCh4(srcArr, tileOrigin + lp2, srcMaxP, is));
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint ky = 0; ky < 3; ++ky)
        {
            [unroll] for (uint kx = 0; kx < 3; ++kx)
            {
                const uint kIdx = ky * 3 + kx;
                min16float4 v = sTile[(gt.y + ky) * 10 + (gt.x + kx)];
                acc0.x += dot(v, min16float4(weights[wOff + (0 * 2 + is) * 9 + kIdx]));
                acc0.y += dot(v, min16float4(weights[wOff + (1 * 2 + is) * 9 + kIdx]));
                acc0.z += dot(v, min16float4(weights[wOff + (2 * 2 + is) * 9 + kIdx]));
                acc0.w += dot(v, min16float4(weights[wOff + (3 * 2 + is) * 9 + kIdx]));
                acc1.x += dot(v, min16float4(weights[wOff + (4 * 2 + is) * 9 + kIdx]));
                acc1.y += dot(v, min16float4(weights[wOff + (5 * 2 + is) * 9 + kIdx]));
                acc1.z += dot(v, min16float4(weights[wOff + (6 * 2 + is) * 9 + kIdx]));
                acc1.w += dot(v, min16float4(weights[wOff + (7 * 2 + is) * 9 + kIdx]));
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (dt.x < dstSize.x && dt.y < dstSize.y)
    {
        acc0 = max(acc0, acc0 * min16float(0.1));
        acc1 = max(acc1, acc1 * min16float(0.1));
        float4 f0 = float4(acc0);
        float4 f1 = float4(acc1);
        float invN = rsqrt(dot(f0, f0) + dot(f1, f1) + 1e-4);
        dstArr[uint3(dt.xy, 0)] = f0 * invN;
        dstArr[uint3(dt.xy, 1)] = f1 * invN;
    }
}

// ============================================================================
// 5) mainCorr (modes 9 & 10): Local correlation prep (NO groupshared!)
// ============================================================================
[numthreads(8, 8, 1)]
void mainCorr(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;
    const int2 p = int2(dt.xy);
    const int2 maxP = int2(dstSize) - 1;
    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 dstTexel = 1.0 / float2(dstSize);

    if (mode == 9)
    {
        float3 a = SampleBoxCoarse(prevTex, uv, dstTexel);
        float3 b = SampleBoxCoarse(curTex, uv, dstTexel);
        float3 d = abs(a - b);
        float4 fa0 = auxArr.Load(int4(p, 0, 0));
        float4 fa1 = auxArr.Load(int4(p, 1, 0));
        float c1[9];
        float c2[9];
        [unroll] for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll] for (int dx = -1; dx <= 1; ++dx)
            {
                int idx = (dy + 1) * 3 + (dx + 1);
                float4 fb0_1 = ReadCh4(auxArr2, p + int2(dx, dy), maxP, 0);
                float4 fb1_1 = ReadCh4(auxArr2, p + int2(dx, dy), maxP, 1);
                c1[idx] = dot(fa0, fb0_1) + dot(fa1, fb1_1);
                float4 fb0_2 = ReadCh4(auxArr2, p + int2(dx * 2, dy * 2), maxP, 0);
                float4 fb1_2 = ReadCh4(auxArr2, p + int2(dx * 2, dy * 2), maxP, 1);
                c2[idx] = dot(fa0, fb0_2) + dot(fa1, fb1_2);
            }
        }
        dstArr[uint3(dt.xy, 0)] = float4(a, b.r);
        dstArr[uint3(dt.xy, 1)] = float4(b.gb, d.rg);
        dstArr[uint3(dt.xy, 2)] = float4(d.b, tParam, c1[0], c1[1]);
        dstArr[uint3(dt.xy, 3)] = float4(c1[2], c1[3], c1[4], c1[5]);
        dstArr[uint3(dt.xy, 4)] = float4(c1[6], c1[7], c1[8], c2[0]);
        dstArr[uint3(dt.xy, 5)] = float4(c2[1], c2[2], c2[3], c2[4]);
        dstArr[uint3(dt.xy, 6)] = float4(c2[5], c2[6], c2[7], c2[8]);
        if (dilation >= 4)
        {
            float c4[9];
            [unroll] for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll] for (int dx = -1; dx <= 1; ++dx)
                {
                    int idx = (dy + 1) * 3 + (dx + 1);
                    float4 fb0_4 = ReadCh4(auxArr2, p + int2(dx * 4, dy * 4), maxP, 0);
                    float4 fb1_4 = ReadCh4(auxArr2, p + int2(dx * 4, dy * 4), maxP, 1);
                    c4[idx] = dot(fa0, fb0_4) + dot(fa1, fb1_4);
                }
            }
            dstArr[uint3(dt.xy, 7)] = float4(c4[0], c4[1], c4[2], c4[3]);
            dstArr[uint3(dt.xy, 8)] = float4(c4[4], c4[5], c4[6], c4[7]);
            dstArr[uint3(dt.xy, 9)] = float4(c4[8], 0.0, 0.0, 0.0);
        }
        return;
    }

    // mode 10: prep_corr_prior
    float2 suv = ScaleSrcUv(uv);
    float3 a = SampleBoxCoarse(prevTex, uv, dstTexel);
    float3 b = SampleBoxCoarse(curTex, uv, dstTexel);
    float4 p0 = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
    float4 p1 = srcArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
    float2 f01 = p0.xy * 2.0;
    float2 f10 = p0.zw * 2.0;
    float mask = p1.x;
    float3 wa = SampleBoxCoarse(prevTex, uv + f01 * dstTexel, dstTexel);
    float3 wb = SampleBoxCoarse(curTex, uv + f10 * dstTexel, dstTexel);

    float2 uvFa = clamp(uv + f01 * dstTexel, 0.5 * dstTexel, 1.0 - 0.5 * dstTexel);
    float4 wfa0 = auxArr.SampleLevel(samLinear, float3(uvFa, 0.0), 0);
    float4 wfa1 = auxArr.SampleLevel(samLinear, float3(uvFa, 1.0), 0);
    float c1[9];
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll] for (int dx = -1; dx <= 1; ++dx)
        {
            int idx = (dy + 1) * 3 + (dx + 1);
            float2 uvFb = clamp(uv + (f10 + float2(dx, dy)) * dstTexel, 0.5 * dstTexel, 1.0 - 0.5 * dstTexel);
            float4 wfb0 = auxArr2.SampleLevel(samLinear, float3(uvFb, 0.0), 0);
            float4 wfb1 = auxArr2.SampleLevel(samLinear, float3(uvFb, 1.0), 0);
            c1[idx] = dot(wfa0, wfb0) + dot(wfa1, wfb1);
        }
    }
    dstArr[uint3(dt.xy, 0)] = float4(a, b.r);
    dstArr[uint3(dt.xy, 1)] = float4(b.gb, wa.rg);
    dstArr[uint3(dt.xy, 2)] = float4(wa.b, wb);
    dstArr[uint3(dt.xy, 3)] = float4(f01, f10);
    dstArr[uint3(dt.xy, 4)] = float4(mask, tParam, c1[0], c1[1]);
    dstArr[uint3(dt.xy, 5)] = float4(c1[2], c1[3], c1[4], c1[5]);
    dstArr[uint3(dt.xy, 6)] = float4(c1[6], c1[7], c1[8], 0.0);
}

// ============================================================================
// 6) mainSynth (modes 12 & 13): SynthesisHead prep & pack (NO groupshared!)
// ============================================================================
[numthreads(8, 8, 1)]
void mainSynth(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;
    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 dstTexel = 1.0 / float2(dstSize);
    const float2 fullTexel = 1.0 / float2(fullSize);

    if (mode == 12)
    {
        float2 puv = ScaleUv(uv, priorSize);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(puv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(puv, 1.0), 0);
        float2 flowScale = float2(fullSize) / float2(priorSize);
        float2 f01Full = p0.xy * flowScale * (2.0 * tParam);
        float2 f10Full = p0.zw * flowScale * (2.0 * (1.0 - tParam));
        float2 uvA = clamp(uv + f01Full * fullTexel, 0.5 * fullTexel, 1.0 - 0.5 * fullTexel);
        float2 uvB = clamp(uv + f10Full * fullTexel, 0.5 * fullTexel, 1.0 - 0.5 * fullTexel);

        float3 wa = SampleFastBox(prevTex, uvA, dstTexel);
        float3 wb = SampleFastBox(curTex, uvB, dstTexel);

        float2 uvFa = clamp(uvA, 0.5 * dstTexel, 1.0 - 0.5 * dstTexel);
        float2 uvFb = clamp(uvB, 0.5 * dstTexel, 1.0 - 0.5 * dstTexel);
        float4 wfa0 = auxArr.SampleLevel(samLinear, float3(uvFa, 0.0), 0);
        float4 wfa1 = auxArr.SampleLevel(samLinear, float3(uvFa, 1.0), 0);
        float4 wfb0 = auxArr2.SampleLevel(samLinear, float3(uvFb, 0.0), 0);
        float4 wfb1 = auxArr2.SampleLevel(samLinear, float3(uvFb, 1.0), 0);

        float maskSig = 1.0 / (1.0 + exp(-p1.x));
        float err = dot(abs(wa - wb), float3(0.3333, 0.3333, 0.3333));
        float occ = smoothstep(0.03, 0.14, err);

        dstArr[uint3(dt.xy, 0)] = float4(wa, wb.r);
        dstArr[uint3(dt.xy, 1)] = float4(wb.gb, wfa0.xy);
        dstArr[uint3(dt.xy, 2)] = float4(wfa0.zw, wfa1.xy);
        dstArr[uint3(dt.xy, 3)] = float4(wfa1.zw, wfb0.xy);
        dstArr[uint3(dt.xy, 4)] = float4(wfb0.zw, wfb1.xy);
        dstArr[uint3(dt.xy, 5)] = float4(wfb1.zw, maskSig, occ);
        return;
    }

    // mode 13: pack_synth (upsamples syn from w4 x h4 to w2 x h2)
    float2 puv = ScaleUv(uv, priorSize);
    float4 p0 = auxArr.SampleLevel(samLinear, float3(puv, 0.0), 0);
    float4 p1 = auxArr.SampleLevel(samLinear, float3(puv, 1.0), 0);
    float4 syn = srcArr.SampleLevel(samLinear, float3(ScaleSrcUv(uv), 0.0), 0);
    float2 flowScale = float2(fullSize) / float2(priorSize);
    float2 f01 = p0.xy * flowScale * (2.0 * tParam);
    float2 f10 = p0.zw * flowScale * (2.0 * (1.0 - tParam));
    float mask = 1.0 / (1.0 + exp(-(p1.x + syn.x)));

    float2 uvA = clamp(uv + f01 * fullTexel, 0.5 * fullTexel, 1.0 - 0.5 * fullTexel);
    float2 uvB = clamp(uv + f10 * fullTexel, 0.5 * fullTexel, 1.0 - 0.5 * fullTexel);
    float3 wa = prevTex.SampleLevel(samLinear, uvA, 0).rgb;
    float3 wb = curTex.SampleLevel(samLinear, uvB, 0).rgb;
    float err = dot(abs(wa - wb), float3(0.3333, 0.3333, 0.3333));
    float occ = smoothstep(0.03, 0.14, err);
    float failFade = smoothstep(0.42, 0.22, err);
    float resScale = (act == 1) ? 0.25 : 0.14;
    float3 res = resScale * tanh(syn.yzw) * occ * failFade;

    dstFlow[dt.xy] = float4(f01, f10);
    dstMask[dt.xy] = float4(mask, res);
}

// ============================================================================
// 7) main (modes 0, 3, 4, 5, 6): Lightweight prep/add/pack (NO groupshared!)
// ============================================================================
[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;
    const int2 p = int2(dt.xy);
    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 dstTexel = 1.0 / float2(dstSize);
    const float2 fullTexel = 1.0 / float2(fullSize);

    if (mode == 3)
    {
        float2 suv = ScaleSrcUv(uv);
        float3 a = SampleFastBox(prevTex, uv, dstTexel);
        float3 b = SampleFastBox(curTex, uv, dstTexel);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
        float2 f01 = p0.xy * 2.0;
        float2 f10 = p0.zw * 2.0;
        float mask = p1.x;
        float3 wa = SampleFastBox(prevTex, uv + f01 * dstTexel, dstTexel);
        float3 wb = SampleFastBox(curTex, uv + f10 * dstTexel, dstTexel);
        float diff = dot(abs(a - b), float3(0.3333, 0.3333, 0.3333));
        float flowMag = abs(f01.x) + abs(f01.y) + abs(f10.x) + abs(f10.y);
        float active = (diff > 0.003 || flowMag > 0.05) ? 1.0 : 0.0;
        dstArr[uint3(dt.xy, 0)] = float4(a, b.r);
        dstArr[uint3(dt.xy, 1)] = float4(b.gb, wa.rg);
        dstArr[uint3(dt.xy, 2)] = float4(wa.b, wb);
        dstArr[uint3(dt.xy, 3)] = float4(f01, f10);
        dstArr[uint3(dt.xy, 4)] = float4(mask, tParam, active, 0.0);
        return;
    }

    if (mode == 4)
    {
        float2 suv = ScaleSrcUv(uv);
        float4 p0 = auxArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float4 p1 = auxArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
        float4 d0 = srcArr.Load(int4(p, 0, 0));
        float4 d1 = srcArr.Load(int4(p, 1, 0));
        dstArr[uint3(dt.xy, 0)] = float4(p0.xy * 2.0 + d0.xy, p0.zw * 2.0 + d0.zw);
        dstArr[uint3(dt.xy, 1)] = float4(p1.x + d1.x, 0.0, 0.0, 0.0);
        return;
    }

    if (mode == 0)
    {
        float3 a = SampleFastBox(prevTex, uv, dstTexel);
        float3 b = SampleFastBox(curTex, uv, dstTexel);
        float3 d = abs(a - b);
        dstArr[uint3(dt.xy, 0)] = float4(a, b.r);
        dstArr[uint3(dt.xy, 1)] = float4(b.gb, d.rg);
        dstArr[uint3(dt.xy, 2)] = float4(d.b, tParam, 0.0, 0.0);
        return;
    }

    if (mode == 5)
    {
        float2 suv = ScaleUv(uv, priorSize);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
        float2 flowScale = float2(fullSize) / float2(priorSize);
        float2 f01Prior = p0.xy * (2.0 * tParam);
        float2 f10Prior = p0.zw * (2.0 * (1.0 - tParam));
        float2 f01Full = f01Prior * flowScale;
        float2 f10Full = f10Prior * flowScale;
        float mask = 1.0 / (1.0 + exp(-p1.x));
        float3 wa = SampleFastBox(prevTex, uv + f01Full * fullTexel, dstTexel);
        float3 wb = SampleFastBox(curTex, uv + f10Full * fullTexel, dstTexel);
        dstArr[uint3(dt.xy, 0)] = float4(wa, wb.r);
        dstArr[uint3(dt.xy, 1)] = float4(wb.gb, f01Prior);
        dstArr[uint3(dt.xy, 2)] = float4(f10Prior, mask, tParam);
        return;
    }

    if (mode == 6)
    {
        float2 puv = ScaleUv(uv, priorSize);
        float2 suv = ScaleSrcUv(uv);
        float4 p0 = auxArr.SampleLevel(samLinear, float3(puv, 0.0), 0);
        float4 p1 = auxArr.SampleLevel(samLinear, float3(puv, 1.0), 0);
        float4 ref = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float2 flowScale = float2(fullSize) / float2(priorSize);
        float2 f01 = p0.xy * flowScale * (2.0 * tParam);
        float2 f10 = p0.zw * flowScale * (2.0 * (1.0 - tParam));
        float mask = 1.0 / (1.0 + exp(-(p1.x + ref.x)));
        dstFlow[dt.xy] = float4(f01, f10);
        dstMask[dt.xy] = float4(mask, 0.0, 0.0, 0.0);
        return;
    }
}
