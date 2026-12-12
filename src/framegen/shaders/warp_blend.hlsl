// Confidence-aware bidirectional warp with a cheap fallback path.
// Diagnostic UAVs are written only for the one-shot frame diagnostic capture;
// the normal generation path performs no diagnostic surface writes.
Texture2D<float4> texPrev : register(t0);
Texture2D<float4> texCur  : register(t1);
Texture2D<float4> flowTex : register(t2); // current -> previous
Texture2D<float4> reverseFlowTex : register(t3); // previous -> current
SamplerState samPoint     : register(s0);
SamplerState samLinear    : register(s1);
RWTexture2D<float4> dst   : register(u0);
RWTexture2D<float4> diagnosticMasks : register(u1);  // R:flow, G:FB, B:photo gate, A:fallback reason
RWTexture2D<float4> diagnosticMetrics : register(u2); // R:flow conf, G:FB conf, B:photo conf, A:combined conf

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
    uint diagnosticEnabled;
    uint3 diagnosticPadding;
}

static const float kFlowConfidenceThreshold = 0.12;
static const float kBidirectionalConfidenceThreshold = 0.12;
static const float kPredictionConfidenceThreshold = 0.20;

// Reason codes: 0=warp used, 1=flow confidence, 2=bidirectional gate,
// 3=photometric/combined prediction gate, 4=extrapolation prediction rejected.
void StoreDiagnostic(uint2 pixel, float flowConfidence, float consistencyConfidence,
                     float photoConfidence, float predictionConfidence,
                     bool flowValid, bool consistencyValid, bool photoValid,
                     uint fallbackReason)
{
    if (diagnosticEnabled == 0) return;
    diagnosticMasks[pixel] = float4(flowValid ? 1.0 : 0.0,
                                    consistencyValid ? 1.0 : 0.0,
                                    photoValid ? 1.0 : 0.0,
                                    float(fallbackReason) * (1.0 / 255.0));
    diagnosticMetrics[pixel] = float4(saturate(flowConfidence),
                                      saturate(consistencyConfidence),
                                      saturate(photoConfidence),
                                      saturate(predictionConfidence));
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

    // The forward field is defined on the current/source-B image, not on the
    // interpolated output plane. Start with a field sample at uv, estimate the
    // current-frame source coordinate, then resample once at that coordinate.
    // This fixed-point refinement removes the half-motion positional bias that
    // appears when a spatially varying field is sampled only at output uv.
    const float4 initialFlowData = flowTex.SampleLevel(samLinear, uv, 0);
    const float2 initialFlow = clamp(initialFlowData.xy, -flowClamp, flowClamp);
    const float2 initialUvCur = saturate(uv - initialFlow * (1.0 - t) * texel);
    const float4 flowData = flowTex.SampleLevel(samLinear, initialUvCur, 0);
    const float flowConfidence = saturate(flowData.z);
    const bool flowValid = flowConfidence >= kFlowConfidenceThreshold;
    bool consistencyValid = (useBidirectionalFlow == 0);
    bool photoValid = false;
    float consistencyConfidence = (useBidirectionalFlow == 0) ? 1.0 : 0.0;
    float photoConfidence = 0.0;
    float predictionConfidence = 0.0;

    // Flat/ambiguous blocks do not need warped samples at all.
    if (!flowValid)
    {
        StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, photoConfidence,
                        predictionConfidence, false, false, false, 1);
        dst[pixel] = float4(max(TemporalFallback(pixel, t), 0.0), 1.0);
        return;
    }

    const float2 rawFlow = flowData.xy;
    const float2 F = clamp(rawFlow, -flowClamp, flowClamp);
    const float2 uvCur  = saturate(uv - F * (1.0 - t) * texel);
    const float2 uvPrev = saturate(uv + F * t * texel);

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
            StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, 0.0,
                            predictionWeight, true, consistencyValid, false, 4);
            dst[pixel] = float4(max(currentHere, 0.0), 1.0);
            return;
        }
        const float3 cCur = texCur.SampleLevel(samLinear, uvCur, 0).rgb;
        StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, 0.0,
                        predictionWeight, true, consistencyValid, false, 0);
        dst[pixel] = float4(max(lerp(currentHere, cCur, predictionWeight), 0.0), 1.0);
        return;
    }

    float motionConfidence = flowConfidence;
    if (useBidirectionalFlow != 0)
    {
        // Reverse flow is anchored in previous image A, so test it at the
        // previous-frame source coordinate corresponding to this output pixel.
        const float4 reverseData = reverseFlowTex.SampleLevel(samLinear, uvPrev, 0);
        const float consistencyError = length(rawFlow + reverseData.xy);
        const float consistencyTolerance = max(2.5, length(rawFlow) * 0.20);
        consistencyConfidence = 1.0 - smoothstep(
            consistencyTolerance * 0.5, consistencyTolerance * 1.5, consistencyError);
        const float reverseMatchConfidence = sqrt(flowConfidence * saturate(reverseData.z));
        motionConfidence = reverseMatchConfidence * consistencyConfidence;
        consistencyValid = reverseData.z >= kFlowConfidenceThreshold &&
                           consistencyConfidence >= kBidirectionalConfidenceThreshold &&
                           motionConfidence >= kBidirectionalConfidenceThreshold;

        if (!consistencyValid)
        {
            StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, 0.0,
                            motionConfidence, true, false, false, 2);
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
    photoConfidence = exp(-abs(Luma(cPrev) - Luma(cCur)) * occScale / photoScale);
    predictionConfidence = motionConfidence * photoConfidence;
    photoValid = predictionConfidence >= kPredictionConfidenceThreshold;

    if (!photoValid)
    {
        StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, photoConfidence,
                        predictionConfidence, true, consistencyValid, false, 3);
        dst[pixel] = float4(max(TemporalFallback(pixel, t), 0.0), 1.0);
        return;
    }

    StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, photoConfidence,
                    predictionConfidence, true, consistencyValid, true, 0);
    dst[pixel] = float4(max(lerp(cPrev, cCur, t), 0.0), 1.0);
}
