// Confidence-aware bidirectional warp. Low-confidence areas fall back to a
// simple temporal blend at the original pixel position instead of applying an
// unreliable vector that can tear large parts of the image.
Texture2D<float4> texPrev : register(t0);
Texture2D<float4> texCur  : register(t1);
Texture2D<float>  prevY   : register(t2);
Texture2D<float>  curY    : register(t3);
Texture2D<float4> flowTex : register(t4); // xy=flow, z=confidence, w=matching SAD
SamplerState samPoint     : register(s0);
SamplerState samLinear    : register(s1);
RWTexture2D<float4> dst   : register(u0);

cbuffer FgParams : register(b0)
{
    uint2 srcSize;
    uint2 dstSize;
    float tParam;
    float tau;
    float kOcc;
    float flowClamp;
    int searchR;
    int refineR;
    int gridStep;
    float sharpen;
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const float2 uv = (float2(dt.xy) + 0.5) / float2(srcSize);
    const float2 texel = 1.0 / float2(srcSize);
    const float t = clamp(tParam, 0.0, 1.04);

    // Bilinear sampling of the coarse flow grid is less blocky than selecting
    // one hard cell, while confidence prevents uncertain vectors being trusted.
    const float4 flowData = flowTex.SampleLevel(samLinear, uv, 0);
    const float2 F = clamp(flowData.xy, -flowClamp, flowClamp);
    const float flowConfidence = saturate(flowData.z);

    const float2 uvPrev = uv + F * t * texel;
    const float2 uvCur  = uv - F * (1.0 - t) * texel;

    const float3 cPrev = texPrev.SampleLevel(samLinear, uvPrev, 0).rgb;
    const float3 cCur  = texCur.SampleLevel(samLinear, uvCur, 0).rgb;
    const float  yPrev = prevY.SampleLevel(samLinear, uvPrev, 0);
    const float  yCur  = curY.SampleLevel(samLinear, uvCur, 0);

    const float3 prevHere = texPrev.SampleLevel(samLinear, uv, 0).rgb;
    const float3 curHere  = texCur.SampleLevel(samLinear, uv, 0).rgb;

    const float photoScale = max(tau * 2.0, 0.045);
    const float occScale = lerp(0.85, 1.35, saturate((kOcc - 8.0) / 12.0));
    const float photoConfidence = exp(-abs(yPrev - yCur) / photoScale * occScale);
    const float confidence = flowConfidence * photoConfidence;

    float3 outC;
    if (t <= 1.0)
    {
        // Safe fallback is a temporal cross-fade at the original pixel location.
        // It may ghost on ambiguous motion, but cannot fling the pixel elsewhere.
        const float3 safeBlend = lerp(prevHere, curHere, t);
        const float3 motionBlend = lerp(cPrev, cCur, t);
        const float confidenceWeight = smoothstep(0.10, 0.78, confidence);
        outC = lerp(safeBlend, motionBlend, confidenceWeight);
    }
    else
    {
        // At t>1 the previous-frame sample is outside the A->B interval, so a
        // cross-frame photometric check is no longer meaningful. Trust only the
        // correspondence confidence and decay it with extrapolation distance.
        const float horizon = saturate((t - 1.0) / 0.04);
        const float predictionConfidence = flowConfidence * (1.0 - 0.45 * horizon);
        const float predictionWeight = smoothstep(0.35, 0.80, predictionConfidence);
        outC = lerp(curHere, cCur, predictionWeight);
    }

    dst[dt.xy] = float4(max(outC, 0.0), 1.0);
}
