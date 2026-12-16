// v26 iGPU Turbo: Full-resolution hardware SampleLevel warp with in-shader temporal advection,
// static-pixel fast-path (skips 2 of 4 full-res reads), temporal proximity bias,
// gentle occlusion sharpening, and endpoint-faded SynthesisHead residual.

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

    // Exact endpoint fast-path (zero extra bandwidth)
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

    // Static-pixel fast-path: skip advection & bilinear wa/wb fetches (saves ~40-50% 1440p bandwidth!)
    if (abs(flMid.x) + abs(flMid.y) + abs(flMid.z) + abs(flMid.w) < 0.25)
    {
        const float3 a0 = prevTex.Load(int3(dt.xy, 0)).rgb;
        const float3 b0 = curTex.Load(int3(dt.xy, 0)).rgb;
        dstOut[dt.xy] = float4(lerp(a0, b0, tParam), 1.0);
        return;
    }

    // 2-step temporal advection from t=0.5 cached flow/mask/residual to exact tParam
    float2 advUv = uv;
    if (abs(tParam - 0.5) > 0.01)
    {
        const float2 dtScale = (0.5 - tParam) * texel;
        advUv = saturate(uv + (flMid.zw - flMid.xy) * dtScale);
        float4 fTmp = flowTex.SampleLevel(samLinear, advUv, 0);
        advUv = saturate(uv + (fTmp.zw - fTmp.xy) * dtScale);
        flMid = flowTex.SampleLevel(samLinear, advUv, 0);
    }

    const float4 mr = maskTex.SampleLevel(samLinear, advUv, 0);
    const float2 f01 = flMid.xy * (2.0 * tParam);
    const float2 f10 = flMid.zw * (2.0 * (1.0 - tParam));

    const float3 wa = prevTex.SampleLevel(samLinear, uv + f01 * texel, 0).rgb;
    const float3 wb = curTex.SampleLevel(samLinear, uv + f10 * texel, 0).rgb;
    const float3 a0 = prevTex.Load(int3(dt.xy, 0)).rgb;
    const float3 b0 = curTex.Load(int3(dt.xy, 0)).rgb;
    float mask = saturate(mr.x);

    // Temporal proximity bias for x3/x4/Adaptive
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

    // Gentle occlusion mask sharpening on strong wa/wb mismatch
    const float mismatch = smoothstep(0.05, 0.18, err);
    mask = saturate((mask - 0.5) * lerp(1.0, 3.0, mismatch) + 0.5);

    // Static HUD/UI lock
    const float diff0 = dot(abs(a0 - b0), float3(0.3333, 0.3333, 0.3333));
    const float warpErr = min(
        dot(abs(wa - a0), float3(0.3333, 0.3333, 0.3333)),
        dot(abs(wb - b0), float3(0.3333, 0.3333, 0.3333))
    );
    const float staticUi = smoothstep(0.020, 0.004, diff0) * smoothstep(0.015, 0.045, warpErr);

    // Smoothly fade SynthesisHead residual near t=0 and t=1 endpoints
    const float resScale = saturate(min(tParam, 1.0 - tParam) * 4.0);
    const float3 neuralCol = saturate(wa * mask + wb * (1.0 - mask) + mr.yzw * resScale);
    const float3 col = lerp(neuralCol, lerp(b0, a0, mask), staticUi);
    dstOut[dt.xy] = float4(col, 1.0);
}
