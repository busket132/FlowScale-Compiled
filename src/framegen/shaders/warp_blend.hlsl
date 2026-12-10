// Confidence-aware bidirectional warp with a cheap fallback path.
// Hot/high-confidence pixels use only two warped colour samples. Low-confidence
// pixels fall back to exact integer loads at the original positions, avoiding
// the previous 6-7 bilinear texture samples per output pixel.
Texture2D<float4> texPrev : register(t0);
Texture2D<float4> texCur  : register(t1);
Texture2D<float4> flowTex : register(t2); // current -> previous
Texture2D<float4> reverseFlowTex : register(t3); // previous -> current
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
    int useBidirectionalFlow;
    int refineR;
    int gridStep;
    float artifactSuppression;
}

float Luma(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 TemporalFallback(uint2 pixel, float t)
{
    const float3 a = texPrev.Load(int3(pixel, 0)).rgb;
    const float3 b = texCur.Load(int3(pixel, 0)).rgb;
    const float3 crossfade = lerp(a, b, saturate(t));
    const float3 nearest = t < 0.5 ? a : b;
    const float sharpFallback = smoothstep(0.0, 1.0, saturate(artifactSuppression));
    return lerp(crossfade, nearest, sharpFallback);
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const uint2 pixel = dt.xy;
    const float2 uv = (float2(pixel) + 0.5) / float2(srcSize);
    const float2 texel = 1.0 / float2(srcSize);
    const float t = clamp(tParam, 0.0, 1.04);

    const float4 flowData = flowTex.SampleLevel(samLinear, uv, 0);
    const float flowConfidence = saturate(flowData.z);

    // Flat/ambiguous blocks do not need warped samples at all.
    if (flowConfidence < 0.12)
    {
        dst[pixel] = float4(max(TemporalFallback(pixel, t), 0.0), 1.0);
        return;
    }

    const float2 rawFlow = flowData.xy;
    const float2 F = clamp(rawFlow, -flowClamp, flowClamp);
    const float2 uvCur  = uv - F * (1.0 - t) * texel;
    const float2 uvPrev = uv + F * t * texel;

    if (t > 1.0)
    {
        // Extrapolation only samples the current frame; avoid an unused read
        // from the previous frame on every extrapolated output pixel.
        const float horizon = saturate((t - 1.0) / 0.04);
        const float predictionWeight = smoothstep(
            0.35, 0.80, flowConfidence * (1.0 - 0.45 * horizon));
        const float3 currentHere = texCur.Load(int3(pixel, 0)).rgb;
        if (predictionWeight <= 0.001)
        {
            dst[pixel] = float4(max(currentHere, 0.0), 1.0);
            return;
        }
        const float3 cCur = texCur.SampleLevel(samLinear, uvCur, 0).rgb;
        dst[pixel] = float4(max(lerp(currentHere, cCur, predictionWeight), 0.0), 1.0);
        return;
    }

    float motionConfidence = flowConfidence;
    if (useBidirectionalFlow != 0)
    {
        const float2 rawUvPrev = uv + rawFlow * t * texel;
        const float4 reverseData = reverseFlowTex.SampleLevel(samLinear, rawUvPrev, 0);
        const float consistencyError = length(rawFlow + reverseData.xy);
        const float consistencyTolerance = max(2.5, length(rawFlow) * 0.20);
        const float consistencyConfidence = 1.0 - smoothstep(
            consistencyTolerance * 0.5, consistencyTolerance * 1.5, consistencyError);
        const float reverseMatchConfidence = sqrt(flowConfidence * saturate(reverseData.z));
        motionConfidence = reverseMatchConfidence * consistencyConfidence;

        if (motionConfidence < 0.12)
        {
            dst[pixel] = float4(max(TemporalFallback(pixel, t), 0.0), 1.0);
            return;
        }
    }

    const float3 cPrev = texPrev.SampleLevel(samLinear, uvPrev, 0).rgb;
    const float3 cCur = texCur.SampleLevel(samLinear, uvCur, 0).rgb;

    // Derive the photometric check from the already-sampled warped colours;
    // this removes two full-resolution luma texture reads per output pixel.
    const float photoScale = max(tau * 2.0, 0.045);
    // Higher artifact suppression rejects photometrically inconsistent warps
    // more aggressively. Keep the multiplier explicit to make the direction clear.
    const float occScale = lerp(0.85, 1.35, saturate((kOcc - 8.0) / 12.0));
    const float photoConfidence = exp(-abs(Luma(cPrev) - Luma(cCur)) * occScale /
                                      photoScale);
    const float predictionConfidence = motionConfidence * photoConfidence;

    if (predictionConfidence < 0.20)
    {
        dst[pixel] = float4(max(TemporalFallback(pixel, t), 0.0), 1.0);
        return;
    }

    dst[pixel] = float4(max(lerp(cPrev, cCur, t), 0.0), 1.0);
}
