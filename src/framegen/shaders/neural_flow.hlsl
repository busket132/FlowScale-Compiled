// Vectorized min16float4 + StructuredBuffer<float4> HLSL compute implementation of FlowMaskLite (cs_5_0).
// Uses groupshared min16float4 10x10 tile caching, Z-slice output parallelism, hardware dot(),
// and 1/2-grid refine sampling for high iGPU & dGPU throughput.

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
    uint2 dstSize;    // target dispatch size (e.g. w8, w4, w2)
    uint2 srcSize;    // source level size in srcArr (for sub-region UV scaling)
    uint2 fullSize;   // full frame resolution (w_, h_)
    uint2 arrSize;    // allocated Texture2DArray size (w2, h2)
    uint  mode;       // 0:prep_coarse, 1:conv3x3, 2:dw3x3, 3:prep_prior, 4:add_prior, 5:prep_ref, 6:pack_out, 7:pw1x1
    uint  inCh;
    uint  outCh;
    uint  act;        // 0:none, 1:leaky0.1
    uint  wOff;       // offset in float4s
    uint  bOff;       // offset in float4s
    uint  wOff2;
    uint  bOff2;
    float tParam;
    uint  dilation;   // 1 or 2 for mode 2 (dw3x3)
    uint2 priorSize;  // size of neuralPrior in auxArr/srcArr
};

groupshared min16float4 sTile[100]; // 10x10 tile (800 bytes)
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

// Anti-aliased box downsample matching PyTorch F.avg_pool2d when sampling mip-0 fullSize textures at coarse dstSize.
float3 SampleBoxEnc(Texture2D<float4> tex, float2 uv, float2 dstTexel)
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

float3 SampleBox(Texture2D<float4> tex, float2 uv, float2 dstTexel)
{
    const float ratio = float(fullSize.x) / float(max(1u, dstSize.x));
    if (ratio <= 2.5)
    {
        return tex.SampleLevel(samLinear, uv, 0).rgb;
    }
    if (ratio <= 24.0)
    {
        const float2 o = dstTexel * 0.25;
        return 0.25 * (
            tex.SampleLevel(samLinear, uv + float2(-o.x, -o.y), 0).rgb +
            tex.SampleLevel(samLinear, uv + float2( o.x, -o.y), 0).rgb +
            tex.SampleLevel(samLinear, uv + float2(-o.x,  o.y), 0).rgb +
            tex.SampleLevel(samLinear, uv + float2( o.x,  o.y), 0).rgb
        );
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

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    const int2 p = int2(dt.xy);
    const int2 maxP = int2(dstSize) - 1;

    // mode 1: 3x3 convolution using min16float4 dot() + groupshared 10x10 tile.
    if (mode == 1)
    {
        const uint os = gid.z;
        const uint outSlices = (outCh + 3) / 4;
        const uint oc0 = os * 4;
        min16float4 acc = (os < outSlices) ? min16float4(weights[bOff + os]) : min16float4(0, 0, 0, 0);

        const uint inSlices = (inCh + 3) / 4;
        const int2 tileOrigin = int2(gid.xy) * 8 - 1;
        const int2 srcMaxP = int2(srcSize) - 1;

        // v26b 3-layer tile early-out for b2 (inCh==18, slice 4.z) & SynthesisHead (inCh==24, slice 5.w),
        // plus c3 (act==3, slice 7.x). 100% uniform control flow (groupshared sAnyOcc).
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
        return;
    }

    // mode 14: fused enc.1 (8->8 Conv3x3 + LeakyReLU + L2-normalize, z=1 -> eliminates mode 11 dispatch!)
    // Placed immediately after mode 1 so GroupMemoryBarrierWithGroupSync stays in uniform (non-varying) control flow.
    if (mode == 14)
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
        return;
    }

    // mode 8: fused 8-channel enc.0 (3->8 Conv3x3 + LeakyReLU, z=1 -> 2x fewer texture reads)
    if (mode == 8)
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
                float3 rgb = (tParam < 0.5) ? SampleBoxEnc(prevTex, suv, texel) : SampleBoxEnc(curTex, suv, texel);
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
        return;
    }

    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 dstTexel = 1.0 / float2(dstSize);
    const float2 fullTexel = 1.0 / float2(fullSize);

    if (mode == 0)
    {
        float3 a = SampleBox(prevTex, uv, dstTexel);
        float3 b = SampleBox(curTex, uv, dstTexel);
        float3 d = abs(a - b);
        dstArr[uint3(dt.xy, 0)] = float4(a, b.r);
        dstArr[uint3(dt.xy, 1)] = float4(b.gb, d.rg);
        dstArr[uint3(dt.xy, 2)] = float4(d.b, tParam, 0.0, 0.0);
        return;
    }

    if (mode == 2)
    {
        // Fused DWConv3x3 + PWConv1x1 (+ optional LeakyReLU) in registers, saving 5 VRAM roundtrips/dispatches.
        const uint os = dt.z;
        const uint slices = (outCh + 3) / 4;
        if (os >= slices) return;
        if (act == 2 && srcArr.Load(int4(p, 7, 0)).x < 0.5)
        {
            dstArr[uint3(dt.xy, os)] = float4(0.0, 0.0, 0.0, 0.0);
            if (os == 0) dstArr[uint3(dt.xy, 7)] = float4(0.0, 0.0, 0.0, 0.0);
            return;
        }
        const uint oc0 = os * 4;
        const int dil = max(1, int(dilation));
        min16float4 acc = min16float4(weights[bOff2 + os]);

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

        if (act == 1 || act == 2) acc = max(acc, acc * min16float(0.1));
        dstArr[uint3(dt.xy, os)] = float4(acc);
        if (act == 2 && os == 0) dstArr[uint3(dt.xy, 7)] = float4(1.0, 0.0, 0.0, 0.0);
        return;
    }

    if (mode == 7)
    {
        const uint os = dt.z;
        if (os >= (outCh + 3) / 4) return;
        const uint oc0 = os * 4;
        const uint inSlices = (inCh + 3) / 4;
        min16float4 acc = min16float4(weights[bOff + os]);

        for (uint is = 0; is < inSlices; ++is)
        {
            min16float4 v = min16float4(srcArr.Load(int4(p, is, 0)));
            if (oc0 + 0 < outCh) acc.x += dot(v, min16float4(weights[wOff + (oc0 + 0) * inSlices + is]));
            if (oc0 + 1 < outCh) acc.y += dot(v, min16float4(weights[wOff + (oc0 + 1) * inSlices + is]));
            if (oc0 + 2 < outCh) acc.z += dot(v, min16float4(weights[wOff + (oc0 + 2) * inSlices + is]));
            if (oc0 + 3 < outCh) acc.w += dot(v, min16float4(weights[wOff + (oc0 + 3) * inSlices + is]));
        }
        if (act == 1) acc = max(acc, acc * min16float(0.1));
        dstArr[uint3(dt.xy, os)] = float4(acc);
        return;
    }

    if (mode == 3)
    {
        float2 suv = ScaleSrcUv(uv);
        float3 a = SampleBoxEnc(prevTex, uv, dstTexel);
        float3 b = SampleBoxEnc(curTex, uv, dstTexel);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
        float2 f01 = p0.xy * 2.0;
        float2 f10 = p0.zw * 2.0;
        float mask = p1.x;
        float3 wa = SampleBoxEnc(prevTex, uv + f01 * dstTexel, dstTexel);
        float3 wb = SampleBoxEnc(curTex, uv + f10 * dstTexel, dstTexel);
        float diff = dot(abs(a - b), float3(0.3333, 0.3333, 0.3333));
        float flowMag = abs(f01.x) + abs(f01.y) + abs(f10.x) + abs(f10.y);
        float active = (diff > 0.008 || flowMag > 0.25) ? 1.0 : 0.0;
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

    if (mode == 11)
    {
        // L2-normalize 8ch (2 slices) feature map from srcArr[0..1] into dstArr[0..1] (tParam<0.5) or [2..3] (tParam>=0.5)
        float4 f0 = srcArr.Load(int4(p, 0, 0));
        float4 f1 = srcArr.Load(int4(p, 1, 0));
        float invN = rsqrt(dot(f0, f0) + dot(f1, f1) + 1e-4);
        uint baseSlice = (tParam < 0.5) ? 0u : 2u;
        dstArr[uint3(dt.xy, baseSlice + 0)] = f0 * invN;
        dstArr[uint3(dt.xy, baseSlice + 1)] = f1 * invN;
        return;
    }

    if (mode == 9)
    {
        // prep_corr_coarse: RGB + |a-b| + t (10ch) + local_corr(fa,fb,1) (9ch) + local_corr(fa,fb,2) (9ch) = 28ch (7 slices)
        float3 a = SampleBox(prevTex, uv, dstTexel);
        float3 b = SampleBox(curTex, uv, dstTexel);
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
        return;
    }

    if (mode == 10)
    {
        // prep_corr_prior: [a, b, w_a, w_b, f01, f10, mask, t] (18ch) + corr(w_fa, w_fb, 1) (9ch) = 27ch (7 slices)
        // srcArr = prior (w_prev), auxArr = enc features (0..1 = fa, 2..3 = fb) at dstSize
        float2 suv = ScaleSrcUv(uv);
        float3 a = SampleBox(prevTex, uv, dstTexel);
        float3 b = SampleBox(curTex, uv, dstTexel);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
        float2 f01 = p0.xy * 2.0;
        float2 f10 = p0.zw * 2.0;
        float mask = p1.x;
        float3 wa = SampleBox(prevTex, uv + f01 * dstTexel, dstTexel);
        float3 wb = SampleBox(curTex, uv + f10 * dstTexel, dstTexel);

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
        return;
    }

    if (mode == 5)
    {
        // Advect t=0.5 prior flow/mask to exact time tParam for x3/x4 (eliminates boundary shift at t=0.25/0.75)
        float2 advUv = uv;
        if (abs(tParam - 0.5) > 0.01)
        {
            const float2 dtScale = (0.5 - tParam) / float2(priorSize);
            [unroll] for (int iter = 0; iter < 2; ++iter)
            {
                float4 pTmp = srcArr.SampleLevel(samLinear, float3(ScaleUv(advUv, priorSize), 0.0), 0);
                advUv = saturate(uv + (pTmp.zw - pTmp.xy) * dtScale);
            }
        }
        float2 suv = ScaleUv(advUv, priorSize);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(suv, 1.0), 0);
        float2 flowScale = float2(fullSize) / float2(priorSize);
        // Feed refine in priorSize (training) coordinates so 1440p/4K never blows up refine inputs;
        // warp prev/cur in fullSize coordinates.
        float2 f01Prior = p0.xy * (2.0 * tParam);
        float2 f10Prior = p0.zw * (2.0 * (1.0 - tParam));
        float2 f01Full = f01Prior * flowScale;
        float2 f10Full = f10Prior * flowScale;
        float mask = 1.0 / (1.0 + exp(-p1.x));
        float3 wa = SampleBox(prevTex, uv + f01Full * fullTexel, dstTexel);
        float3 wb = SampleBox(curTex, uv + f10Full * fullTexel, dstTexel);
        dstArr[uint3(dt.xy, 0)] = float4(wa, wb.r);
        dstArr[uint3(dt.xy, 1)] = float4(wb.gb, f01Prior);
        dstArr[uint3(dt.xy, 2)] = float4(f10Prior, mask, tParam);
        return;
    }

    if (mode == 6)
    {
        float2 advUv = uv;
        if (abs(tParam - 0.5) > 0.01)
        {
            const float2 dtScale = (0.5 - tParam) / float2(priorSize);
            [unroll] for (int iter = 0; iter < 2; ++iter)
            {
                float4 pTmp = auxArr.SampleLevel(samLinear, float3(ScaleUv(advUv, priorSize), 0.0), 0);
                advUv = saturate(uv + (pTmp.zw - pTmp.xy) * dtScale);
            }
        }
        float2 puv = ScaleUv(advUv, priorSize);
        float2 suv = ScaleSrcUv(uv);
        float4 p0 = auxArr.SampleLevel(samLinear, float3(puv, 0.0), 0);
        float4 p1 = auxArr.SampleLevel(samLinear, float3(puv, 1.0), 0);
        float4 ref = srcArr.SampleLevel(samLinear, float3(suv, 0.0), 0);
        float2 flowScale = float2(fullSize) / float2(priorSize);
        float2 f01 = p0.xy * flowScale * (2.0 * tParam);
        float2 f10 = p0.zw * flowScale * (2.0 * (1.0 - tParam));
        float mask = 1.0 / (1.0 + exp(-(p1.x + ref.x)));
        // Pure flow+mask blend (zero RGB residual hallucination -> no brightness mess at x2/x3/x4)
        dstFlow[dt.xy] = float4(f01, f10);
        dstMask[dt.xy] = float4(mask, 0.0, 0.0, 0.0);
    }

    if (mode == 12)
    {
        // prep_synth at w2 x h2: [w_a2(3), w_b2(3), w_fa2(8), w_fb2(8), mask_sig(1), occ(1)] = 24ch (6 slices)
        // srcArr = neuralPrior (p0, p1), auxArr = neuralEnc (0..1 = fa2, 2..3 = fb2 at w2 x h2)
        float2 advUv = uv;
        if (abs(tParam - 0.5) > 0.01)
        {
            const float2 dtScale = (0.5 - tParam) / float2(priorSize);
            [unroll] for (int iter = 0; iter < 2; ++iter)
            {
                float4 pTmp = srcArr.SampleLevel(samLinear, float3(ScaleUv(advUv, priorSize), 0.0), 0);
                advUv = saturate(uv + (pTmp.zw - pTmp.xy) * dtScale);
            }
        }
        float2 puv = ScaleUv(advUv, priorSize);
        float4 p0 = srcArr.SampleLevel(samLinear, float3(puv, 0.0), 0);
        float4 p1 = srcArr.SampleLevel(samLinear, float3(puv, 1.0), 0);
        float2 flowScale = float2(fullSize) / float2(priorSize);
        float2 f01Full = p0.xy * flowScale * (2.0 * tParam);
        float2 f10Full = p0.zw * flowScale * (2.0 * (1.0 - tParam));
        float2 uvA = clamp(uv + f01Full * fullTexel, 0.5 * fullTexel, 1.0 - 0.5 * fullTexel);
        float2 uvB = clamp(uv + f10Full * fullTexel, 0.5 * fullTexel, 1.0 - 0.5 * fullTexel);

        float3 wa = SampleBoxEnc(prevTex, uvA, dstTexel);
        float3 wb = SampleBoxEnc(curTex, uvB, dstTexel);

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

    if (mode == 13)
    {
        // pack_synth at w2 x h2: srcArr = synth out (dmask, dr, dg, db), auxArr = neuralPrior (p0, p1)
        float2 advUv = uv;
        if (abs(tParam - 0.5) > 0.01)
        {
            const float2 dtScale = (0.5 - tParam) / float2(priorSize);
            [unroll] for (int iter = 0; iter < 2; ++iter)
            {
                float4 pTmp = auxArr.SampleLevel(samLinear, float3(ScaleUv(advUv, priorSize), 0.0), 0);
                advUv = saturate(uv + (pTmp.zw - pTmp.xy) * dtScale);
            }
        }
        float2 puv = ScaleUv(advUv, priorSize);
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
        float3 res = 0.25 * tanh(syn.yzw) * occ;

        dstFlow[dt.xy] = float4(f01, f10);
        dstMask[dt.xy] = float4(mask, res);
        return;
    }
}
