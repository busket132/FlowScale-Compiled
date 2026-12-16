// Full-resolution hardware SampleLevel warp with temporal-distance mask bias
// and gentle occlusion mask sharpening (preserves thin lines & smooth curves, ~2.1 ms on iGPU).

Texture2D<float4> prevTex   : register(t0);
Texture2D<float4> curTex    : register(t1);
Texture2D<float4> flowTex   : register(t2); // xy = f01 (px), zw = f10 (px)
Texture2D<float4> maskTex   : register(t3); // x = mask, yzw = residual

SamplerState samLinear      : register(s1);
RWTexture2D<float4> dstOut  : register(u0);

cbuffer NeuralWarpCb : register(b0)
{
    uint2 dstSize;
    uint2 pad;
};

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 texel = 1.0 / float2(dstSize);

    const float4 fl = flowTex.SampleLevel(samLinear, uv, 0);
    const float4 mr = maskTex.SampleLevel(samLinear, uv, 0);

    const float3 a0 = prevTex.SampleLevel(samLinear, uv, 0).rgb;
    const float3 b0 = curTex.SampleLevel(samLinear, uv, 0).rgb;
    const float3 wa = prevTex.SampleLevel(samLinear, uv + fl.xy * texel, 0).rgb;
    const float3 wb = curTex.SampleLevel(samLinear, uv + fl.zw * texel, 0).rgb;
    float mask = saturate(mr.x);

    // Temporal proximity bias for x3/x4: when one flow vector is much shorter (e.g. t=0.25 or 0.75),
    // mildly favor the closer, sharper warped frame where wa and wb slightly disagree.
    const float lenA = length(fl.xy);
    const float lenB = length(fl.zw);
    const float lenSum = lenA + lenB;
    const float err = dot(abs(wa - wb), float3(0.3333, 0.3333, 0.3333));
    if (lenSum > 0.5)
    {
        const float nearA = lenB / lenSum; // ~0.75 at t=0.25, ~0.50 at t=0.50, ~0.25 at t=0.75
        const float tBias = smoothstep(0.015, 0.08, err) * 0.35;
        mask = lerp(mask, nearA, tBias);
    }

    // Gentle occlusion mask sharpening on strong wa/wb mismatch (reduces translucent halos without tearing lines)
    const float mismatch = smoothstep(0.05, 0.18, err);
    mask = saturate((mask - 0.5) * lerp(1.0, 3.0, mismatch) + 0.5);

    // Static HUD/UI lock: if prev==cur at this pixel but warped samples differ, keep UI pixel stationary
    const float diff0 = dot(abs(a0 - b0), float3(0.3333, 0.3333, 0.3333));
    const float warpErr = min(
        dot(abs(wa - a0), float3(0.3333, 0.3333, 0.3333)),
        dot(abs(wb - b0), float3(0.3333, 0.3333, 0.3333))
    );
    const float staticUi = smoothstep(0.020, 0.004, diff0) * smoothstep(0.015, 0.045, warpErr);
    const float3 neuralCol = saturate(wa * mask + wb * (1.0 - mask) + mr.yzw);
    const float3 col = lerp(neuralCol, lerp(b0, a0, mask), staticUi);
    dstOut[dt.xy] = float4(col, 1.0);
}
