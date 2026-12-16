// v29: Temporal-advection-first static check, crisp visibility selection + edge-aware flow snap,
// and center 256x256 temporal reticle lock (stops reticle wobble AND prevents background ghost pulls).

Texture2D<float4> prevTex   : register(t0);
Texture2D<float4> curTex    : register(t1);
Texture2D<float4> flowTex   : register(t2); // xy = f01_mid (full-res px at t=0.5), zw = f10_mid
Texture2D<float4> maskTex   : register(t3); // x = mask_mid, yzw = residual_mid
Texture2D<float>  reticleTex: register(t4); // 256x256 temporal center reticle confidence

SamplerState samPoint       : register(s0);
SamplerState samLinear      : register(s1);
RWTexture2D<float4> dstOut  : register(u0);

cbuffer NeuralWarpCb : register(b0)
{
    uint2 dstSize;
    float tParam;
    uint  pad;
};

float SampleReticle(int2 px, uint2 fullSz)
{
    const int2 origin = int2(fullSz - uint2(256, 256)) / 2;
    const int2 rp = px - origin;
    if (rp.x < 0 || rp.y < 0 || rp.x >= 256 || rp.y >= 256) return 0.0;
    return reticleTex.Load(int3(rp, 0));
}

float SampleReticleUv(float2 uv, uint2 fullSz)
{
    const float2 px = uv * float2(fullSz) - 0.5;
    const int2 p0 = int2(floor(px));
    const int2 origin = int2(fullSz - uint2(256, 256)) / 2;
    const int2 rp = p0 - origin;
    if (rp.x < -1 || rp.y < -1 || rp.x >= 256 || rp.y >= 256) return 0.0;
    // Check 2x2 bilinear footprint so background never grabs a ghost copy of the crosshair
    float r = 0.0;
    [unroll] for (int dy = 0; dy <= 1; ++dy)
    {
        [unroll] for (int dx = 0; dx <= 1; ++dx)
        {
            int2 q = rp + int2(dx, dy);
            if (q.x >= 0 && q.y >= 0 && q.x < 256 && q.y < 256)
                r = max(r, reticleTex.Load(int3(q, 0)));
        }
    }
    return r;
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    if (tParam <= 0.001)
    {
        dstOut[dt.xy] = prevTex.Load(int3(dt.xy, 0));
        return;
    }
    if (tParam >= 0.999)
    {
        dstOut[dt.xy] = curTex.Load(int3(dt.xy, 0));
        return;
    }

    const int2 ip = int2(dt.xy);
    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 texel = 1.0 / float2(dstSize);

    float4 flMid = flowTex.SampleLevel(samLinear, uv, 0);

    // 1-step temporal advection BEFORE static-pixel fast-path (keeps x3/x4/Adaptive moving objects intact)
    float2 advUv = uv;
    if (abs(tParam - 0.5) > 0.01)
    {
        advUv = saturate(uv + (flMid.zw - flMid.xy) * ((0.5 - tParam) * texel));
        flMid = flowTex.SampleLevel(samLinear, advUv, 0);
    }

    const float3 a0 = prevTex.Load(int3(ip, 0)).rgb;
    const float3 b0 = curTex.Load(int3(ip, 0)).rgb;

    // Temporal center reticle lock (keeps thin 1-2px crosshair nailed to screen)
    const float retCenter = SampleReticle(ip, dstSize);
    if (retCenter > 0.55)
    {
        dstOut[dt.xy] = float4((tParam < 0.5) ? a0 : b0, 1.0);
        return;
    }

    if (abs(flMid.x) + abs(flMid.y) + abs(flMid.z) + abs(flMid.w) < 0.25)
    {
        dstOut[dt.xy] = float4(lerp(a0, b0, tParam), 1.0);
        return;
    }

    float4 mr = maskTex.SampleLevel(samLinear, advUv, 0);
    float2 f01 = flMid.xy * (2.0 * tParam);
    float2 f10 = flMid.zw * (2.0 * (1.0 - tParam));
    float2 uvA = uv + f01 * texel;
    float2 uvB = uv + f10 * texel;
    float3 wa = prevTex.SampleLevel(samLinear, uvA, 0).rgb;
    float3 wb = curTex.SampleLevel(samLinear, uvB, 0).rgb;
    float err = dot(abs(wa - wb), float3(0.3333, 0.3333, 0.3333));

    // Edge-aware flow snap: test unblended samPoint flow texel on object edges
    const float4 flPt = flowTex.SampleLevel(samPoint, advUv, 0);
    const float flDisagree = abs(flMid.x - flPt.x) + abs(flMid.y - flPt.y) +
                             abs(flMid.z - flPt.z) + abs(flMid.w - flPt.w);
    if (flDisagree > 0.75)
    {
        const float2 f01Pt = flPt.xy * (2.0 * tParam);
        const float2 f10Pt = flPt.zw * (2.0 * (1.0 - tParam));
        const float2 uvAPt = uv + f01Pt * texel;
        const float2 uvBPt = uv + f10Pt * texel;
        const float3 waPt = prevTex.SampleLevel(samLinear, uvAPt, 0).rgb;
        const float3 wbPt = curTex.SampleLevel(samLinear, uvBPt, 0).rgb;
        const float errPt = dot(abs(waPt - wbPt), float3(0.3333, 0.3333, 0.3333));
        if (errPt + 0.004 < err)
        {
            f01 = f01Pt; f10 = f10Pt;
            uvA = uvAPt; uvB = uvBPt;
            wa = waPt; wb = wbPt;
            err = errPt;
            mr = maskTex.SampleLevel(samPoint, advUv, 0);
        }
    }

    float mask = saturate(mr.x);
    const float halfTexel = 0.5 * min(texel.x, texel.y);
    const bool validA = all(uvA >= halfTexel) && all(uvA <= 1.0 - halfTexel);
    const bool validB = all(uvB >= halfTexel) && all(uvB <= 1.0 - halfTexel);
    if (validA != validB)
    {
        mask = validA ? 1.0 : 0.0;
    }
    else
    {
        // Prevent background pixels near crosshair from pulling ghost copies of the reticle
        const float retA = SampleReticleUv(uvA, dstSize);
        const float retB = SampleReticleUv(uvB, dstSize);
        if (retA > 0.45 && retB <= 0.45) mask = 0.0;
        else if (retB > 0.45 && retA <= 0.45) mask = 1.0;
        else
        {
            const float mismatch = smoothstep(0.012, 0.06, err);
            mask = saturate((mask - 0.5) * lerp(2.5, 8.0, mismatch) + 0.5);
        }
    }

    // Color-stable peripheral static HUD lock
    const float3 d0v = abs(a0 - b0);
    const float diff0 = max(d0v.r, max(d0v.g, d0v.b));
    const float3 ea = abs(wa - a0);
    const float3 eb = abs(wb - b0);
    const float warpErr = max(max(ea.r, max(ea.g, ea.b)), max(eb.r, max(eb.g, eb.b)));
    float staticUi = smoothstep(0.11, 0.03, diff0) * smoothstep(max(0.03, diff0 * 1.5), max(0.07, diff0 * 2.4), warpErr);
    staticUi = max(staticUi, smoothstep(0.35, 0.55, retCenter));

    const float edgeSoftness = 4.0 * mask * (1.0 - mask);
    const float resScale = saturate(min(tParam, 1.0 - tParam) * 4.0) * lerp(0.25, 1.0, edgeSoftness);
    const float3 neuralCol = saturate(wa * mask + wb * (1.0 - mask) + mr.yzw * resScale);
    const float3 col = lerp(neuralCol, lerp(a0, b0, tParam), staticUi);
    dstOut[dt.xy] = float4(col, 1.0);
}
