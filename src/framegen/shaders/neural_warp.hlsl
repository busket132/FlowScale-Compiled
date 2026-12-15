// Full-resolution hardware SampleLevel warp using FlowMaskLite 1/4-res flow & mask.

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

    const float3 wa = prevTex.SampleLevel(samLinear, uv + fl.xy * texel, 0).rgb;
    const float3 wb = curTex.SampleLevel(samLinear, uv + fl.zw * texel, 0).rgb;
    const float mask = saturate(mr.x);
    const float3 col = saturate(wa * mask + wb * (1.0 - mask) + mr.yzw);
    dstOut[dt.xy] = float4(col, 1.0);
}
