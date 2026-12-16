// v27: Full-res hardware SampleLevel warp with temporal advection, static-pixel fast-path,
// semi-transparent HUD lock, and source-side static HUD ghost killer (prevents background pixels
// near HUD from pulling ghost copies of static text/icons).

Texture2D<float4> prevTex   : register(t0);
Texture2D<float4> curTex    : register(t1);
Texture2D<float4> flowTex   : register(t2); // xy = f01_mid (full-res px at t=0.5), zw = f10_mid
Texture2D<float4> maskTex   : register(t3); // x = mask_mid, yzw = residual_mid

SamplerState samLinear      : register(s1);
RWTexture2D<float4> dstOut  : register(u0);

cbuffer NeuralWarpCb : register(b0)
{
    uint2 dstSize;
    float tParam;
    uint  pad;
};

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

    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 texel = 1.0 / float2(dstSize);

    float4 flMid = flowTex.SampleLevel(samLinear, uv, 0);

    // Static-pixel fast-path: skips advection & bilinear wa/wb fetches
    if (abs(flMid.x) + abs(flMid.y) + abs(flMid.z) + abs(flMid.w) < 0.25)
    {
        const float3 a0 = prevTex.Load(int3(dt.xy, 0)).rgb;
        const float3 b0 = curTex.Load(int3(dt.xy, 0)).rgb;
        dstOut[dt.xy] = float4(lerp(a0, b0, tParam), 1.0);
        return;
    }

    // 1-step temporal advection (2-step not needed on smooth w2 flow, saves 2 full-res reads)
    float2 advUv = uv;
    if (abs(tParam - 0.5) > 0.01)
    {
        advUv = saturate(uv + (flMid.zw - flMid.xy) * ((0.5 - tParam) * texel));
        flMid = flowTex.SampleLevel(samLinear, advUv, 0);
    }

    const float4 mr = maskTex.SampleLevel(samLinear, advUv, 0);
    const float2 f01 = flMid.xy * (2.0 * tParam);
    const float2 f10 = flMid.zw * (2.0 * (1.0 - tParam));
    const float2 uvA = uv + f01 * texel;
    const float2 uvB = uv + f10 * texel;

    const float3 wa = prevTex.SampleLevel(samLinear, uvA, 0).rgb;
    const float3 wb = curTex.SampleLevel(samLinear, uvB, 0).rgb;
    const float3 a0 = prevTex.Load(int3(dt.xy, 0)).rgb;
    const float3 b0 = curTex.Load(int3(dt.xy, 0)).rgb;
    float mask = saturate(mr.x);

    const float lenA = length(f01);
    const float lenB = length(f10);
    const float lenSum = lenA + lenB;
    const float err = dot(abs(wa - wb), float3(0.3333, 0.3333, 0.3333));

    if (lenSum > 0.5)
    {
        const float nearA = lenB / lenSum;
        const float tBias = smoothstep(0.015, 0.08, err) * 0.35;
        mask = lerp(mask, nearA, tBias);
    }

    // Gentle occlusion mask sharpening
    const float mismatch = smoothstep(0.05, 0.18, err);
    mask = saturate((mask - 0.5) * lerp(1.0, 3.0, mismatch) + 0.5);

    // Source-side static HUD ghost killer (runs ONLY on the ~2% mismatch pixels where err > 0.04):
    // If uvA landed on a static HUD pixel (prev==cur at uvA), discard wa and take wb (and vice versa).
    float resSuppress = 1.0;
    if (err > 0.04)
    {
        const float3 waCur  = curTex.SampleLevel(samLinear, uvA, 0).rgb;
        const float3 wbPrev = prevTex.SampleLevel(samLinear, uvB, 0).rgb;
        const float aIsStatic = smoothstep(0.035, 0.008, dot(abs(wa - waCur), float3(0.3333, 0.3333, 0.3333)));
        const float bIsStatic = smoothstep(0.035, 0.008, dot(abs(wb - wbPrev), float3(0.3333, 0.3333, 0.3333)));
        const float onlyA = aIsStatic * (1.0 - bIsStatic);
        const float onlyB = bIsStatic * (1.0 - aIsStatic);
        mask = lerp(mask, 0.0, onlyA);
        mask = lerp(mask, 1.0, onlyB);
        resSuppress = 1.0 - max(onlyA, onlyB);
    }

    // On-pixel static & semi-transparent HUD lock
    const float diff0 = dot(abs(a0 - b0), float3(0.3333, 0.3333, 0.3333));
    const float warpErr = min(
        dot(abs(wa - a0), float3(0.3333, 0.3333, 0.3333)),
        dot(abs(wb - b0), float3(0.3333, 0.3333, 0.3333))
    );
    const float staticUi = smoothstep(0.095, 0.025, diff0) * smoothstep(max(0.025, diff0 * 1.6), max(0.055, diff0 * 2.4), warpErr);

    const float resScale = saturate(min(tParam, 1.0 - tParam) * 4.0) * resSuppress;
    const float3 neuralCol = saturate(wa * mask + wb * (1.0 - mask) + mr.yzw * resScale);
    const float3 col = lerp(neuralCol, lerp(a0, b0, tParam), staticUi);
    dstOut[dt.xy] = float4(col, 1.0);
}
