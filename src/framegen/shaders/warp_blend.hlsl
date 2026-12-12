// Confidence-aware bidirectional warp with a cheap fallback path.
// Diagnostic UAVs are written only for the one-shot frame diagnostic capture;
// the normal generation path performs no diagnostic surface writes.
Texture2D<float4> texPrev : register(t0);
Texture2D<float4> texCur  : register(t1);
Texture2D<float4> flowTex : register(t2); // current -> previous
Texture2D<float4> reverseFlowTex : register(t3); // previous -> current
Texture2D<float4> globalMotionForward : register(t4); // affine current -> previous
Texture2D<float4> globalMotionReverse : register(t5); // affine previous -> current
Texture2D<float4> flowConfidenceDetails : register(t6); // uniqueness, texture, match, edge
Texture2D<float> flowProvenanceTex : register(t7); // 0=local estimate, 1=propagated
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
    uint globalMotionEnabled;
    uint flowProvenanceEnabled;
    uint diagnosticPadding;
}

static const float kFlowConfidenceThreshold = 0.12;
static const float kBidirectionalConfidenceThreshold = 0.12;
static const float kPredictionConfidenceThreshold = 0.20;

// Reason codes: 0=local warp, 1=flow confidence, 2=bidirectional gate,
// 3=photometric gate, 4=extrapolation rejected, 5=global-prior warp,
// 6=legacy/unspecified global rejection, 7=neighbour-flow-propagated warp,
// 8=model quality, 9=texture/edge protected, 10=out of bounds,
// 11=forward/backward disagreement, 12=photometric mismatch,
// 13=combined per-pixel confidence, 14=partial local, 15=partial symmetric prior.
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

float3 TemporalFallback(float3 a, float3 b, float t)
{
    // Continuous, symmetric weights even when all motion estimates fail.
    const float u = saturate(t);
    return lerp(a, b, lerp(u, smoothstep(0.0, 1.0, u), saturate(artifactSuppression)));
}

// Normalize displacement by reliable support, keeping confidence bilinear.
// A bad vector with z=0 cannot drag its neighbours into a different layer.
float4 SampleSupportedFlow(Texture2D<float4> field, float2 uv)
{
    uint w, h;
    field.GetDimensions(w, h);
    const int2 hi = int2(w, h) - 1;
    const float2 pos = saturate(uv) * float2(w, h) - 0.5;
    const int2 base = int2(floor(pos));
    const float2 f = frac(pos);
    float3 accum = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        const int2 d = int2(i & 1, i >> 1);
        const float2 weights = lerp(1.0 - f, f, float2(d));
        const float3 v = field.Load(int3(clamp(base + d, int2(0,0), hi), 0)).xyz;
        if (all(isfinite(v)))
            accum += float3(v.xy, 1.0) * (weights.x * weights.y * saturate(v.z));
    }
    return float4(accum.xy / max(accum.z, 1e-6), accum.z, 0.0);
}

float2 EvaluateGlobalModel(Texture2D<float4> modelTexture, float2 uv)
{
    const float4 xCoefficients = modelTexture.Load(int3(0, 0, 0));
    const float4 yCoefficients = modelTexture.Load(int3(1, 0, 0));
    const float2 normalized = uv * 2.0 - 1.0;
    return float2(xCoefficients.x + xCoefficients.y * normalized.x +
                  xCoefficients.z * normalized.y,
                  xCoefficients.w + yCoefficients.x * normalized.x +
                  yCoefficients.y * normalized.y);
}

// The global prior is intentionally conservative: it may fill low-texture
// regions only. Textured/ambiguous objects keep their local flow/fallback path.
// Aggregate model confidence is a model-level validity score (support, inlier
// consensus, residual and coverage). It is NOT a per-pixel probability and must
// not be multiplied into the per-pixel consistency/photo product. Each pixel
// independently passes geometry and photometry before a prior warp is accepted.
bool TryGlobalMotionPrior(float2 uv, float2 texel, float t,
                          out float globalConfidence,
                          out float consistencyConfidence,
                          out float photoConfidence,
                          out float predictionConfidence,
                          out float2 uvPrev, out float2 uvCur,
                          out float3 colorPrev, out float3 colorCur,
                          out bool attempted, out uint rejectionReason, out float symmetricWeight)
{
    globalConfidence = 0.0;
    consistencyConfidence = 0.0;
    photoConfidence = 0.0;
    predictionConfidence = 0.0;
    uvPrev = uv;
    uvCur = uv;
    colorPrev = 0.0;
    colorCur = 0.0;
    symmetricWeight = 0.0;
    attempted = false;
    rejectionReason = 6u;

    if (globalMotionEnabled == 0 || useBidirectionalFlow == 0 || t < 0.0 || t > 1.0)
        return false;

    attempted = true;
    const float4 forwardSummary = globalMotionForward.Load(int3(2, 0, 0));
    const float4 reverseSummary = globalMotionReverse.Load(int3(2, 0, 0));
    const float4 forwardCoefficients = globalMotionForward.Load(int3(1, 0, 0));
    const float4 reverseCoefficients = globalMotionReverse.Load(int3(1, 0, 0));
    const float minModelConfidence = min(forwardCoefficients.z, reverseCoefficients.z);
    if (forwardSummary.z < 0.5 || reverseSummary.z < 0.5 ||
        forwardSummary.w < 0.75 || reverseSummary.w < 0.75 ||
        !isfinite(minModelConfidence) || minModelConfidence < 0.10 ||
        forwardCoefficients.w < 16.0 || reverseCoefficients.w < 16.0)
    {
        rejectionReason = 8u; // model invalid / aggregate model quality too low
        return false;
    }

    globalConfidence = minModelConfidence;
    // The affine field is anchored in source-B/current coordinates. Derive
    // that coordinate from the global model itself before classifying texture.
    // A weak/invalid local vector must not steer the prior's texture lookup.
    float2 globalFlow = clamp(EvaluateGlobalModel(globalMotionForward, uv),
                              -flowClamp, flowClamp);
    float2 currentUv = uv - globalFlow * (1.0 - t) * texel;
    globalFlow = clamp(EvaluateGlobalModel(globalMotionForward, currentUv),
                       -flowClamp, flowClamp);
    currentUv = uv - globalFlow * (1.0 - t) * texel;

    // The confidence texture is anchored in the current/source-B image. Use
    // the model-derived source coordinate, not an uncertain local flow sample.
    const float4 localConfidenceDetails =
        flowConfidenceDetails.SampleLevel(samLinear, currentUv, 0);
    const float localTextureConfidence = saturate(localConfidenceDetails.y);
    const float localEdgeConfidence = saturate(localConfidenceDetails.a);
    // A strong 1-D edge has a low minimum structure-tensor eigenvalue but a
    // high maximum one; do not smear object boundaries with a global prior.
    if (localTextureConfidence >= 0.25 || localEdgeConfidence >= 0.35)
    {
        rejectionReason = 9u; // textured target / edge protection
        return false;
    }

    const float2 previousUv = uv + globalFlow * t * texel;
    if (any(previousUv < 0.0) || any(previousUv > 1.0) ||
        any(currentUv < 0.0) || any(currentUv > 1.0))
    {
        rejectionReason = 10u; // source coordinate outside the image
        return false;
    }

    const float2 reverseFlow = EvaluateGlobalModel(globalMotionReverse, previousUv);
    // Expose a bounded alternative only for a failed round trip. The
    // caller still requires improved colour agreement and both bounds.
    const float consistencyError = length(globalFlow + reverseFlow);
    const float consistencyTolerance = max(2.5, length(globalFlow) * 0.20);
    consistencyConfidence = 1.0 - smoothstep(
        consistencyTolerance * 0.5, consistencyTolerance * 1.5, consistencyError);
    if (consistencyConfidence < 0.25)
    {
        rejectionReason = 11u;
        const float2 symmetric = 0.5 * (globalFlow - reverseFlow);
        if (consistencyError < 6.0 && dot(globalFlow, reverseFlow) < 0.0 &&
            length(symmetric) > 0.5 && length(symmetric) <= flowClamp)
        {
            uvPrev = uv + symmetric * t * texel;
            uvCur = uv - symmetric * (1.0 - t) * texel;
            // Keep the strict prior rejected. Return the optional geometric
            // weight separately from the failed consistency metric.
            symmetricWeight = 0.75 * (1.0 - smoothstep(3.0, 6.0, consistencyError));
        }
        return false;
    }

    colorPrev = texPrev.SampleLevel(samLinear, previousUv, 0).rgb;
    colorCur = texCur.SampleLevel(samLinear, currentUv, 0).rgb;
    const float photoScale = max(tau * 2.0, 0.045);
    const float occScale = lerp(0.85, 1.35, saturate((kOcc - 8.0) / 12.0));
    photoConfidence = exp(-abs(Luma(colorPrev) - Luma(colorCur)) * occScale / photoScale);
    if (photoConfidence < 0.20)
    {
        rejectionReason = 12u; // photometric mismatch / likely occlusion
        return false;
    }

    // Do not multiply minModelConfidence here. It describes the quality and
    // dominance of the aggregate affine fit, not the correctness of this
    // pixel's correspondence. Model quality was already gated above; this
    // product is exclusively per-pixel forward/backward and photometric data.
    predictionConfidence = consistencyConfidence * photoConfidence;
    if (predictionConfidence < 0.18)
    {
        rejectionReason = 13u; // both per-pixel checks passed, product too weak
        return false;
    }

    uvPrev = previousUv;
    uvCur = currentUv;
    rejectionReason = 5u;
    return true;
}

float MaxChannel(float3 v)
{
    return max(v.r, max(v.g, v.b));
}

// Screen-locked text may share a flow cell with the moving scene.
// Require a matching contrast edge in both source images.
bool StableEdge(uint2 pixel, float3 a, float3 b)
{
    const int2 offsets[4] = { int2(-2,0), int2(2,0), int2(0,-2), int2(0,2) };
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        int2 q = clamp(int2(pixel) + offsets[i], int2(0,0), int2(srcSize)-1);
        float3 da = a - texPrev.Load(int3(q,0)).rgb;
        float3 db = b - texCur.Load(int3(q,0)).rgb;
        if (min(MaxChannel(abs(da)), MaxChannel(abs(db))) > 0.12 &&
            MaxChannel(abs(da-db)) < 0.075)
            return true;
    }
    return false;
}

// A mixed vector on a silhouette may fail the round trip. Compare the
// four discrete cells around the output point using a small colour patch.
float RecoverEdge(float2 uv, float2 texel, float t, float change, out float3 colour)
{
    uint w, h;
    flowTex.GetDimensions(w,h);
    int2 base = int2(floor(uv * float2(w,h) - 0.5));
    float best = min(0.055, 0.45 * change);
    colour = 0.0;
    float weight = 0.0;
    [loop] for (int i = 0; i < 4; ++i)
    {
        int2 cell = base + int2(i & 1, i >> 1);
        if (any(cell < 0) || any(cell >= int2(w,h))) continue;
        float3 f = flowTex.Load(int3(cell,0)).xyz;
        if (!all(isfinite(f)) || f.z < 0.12 || length(f.xy) < 0.75 ||
            length(f.xy) > 2.0 * gridStep) continue;
        float2 pa = uv + t * f.xy * texel;
        float2 pb = uv - (1.0-t) * f.xy * texel;
        if (any(min(pa,pb) < 2.0*texel) || any(max(pa,pb) > 1.0-2.0*texel)) continue;
        float3 ca = texPrev.SampleLevel(samLinear,pa,0).rgb;
        float3 cb = texCur.SampleLevel(samLinear,pb,0).rgb;
        float error = Luma(abs(ca-cb));
        if (error >= best) continue;
        float4 back = reverseFlowTex.SampleLevel(samLinear,pa,0);
        if (!all(isfinite(back)) || back.z < 0.05 ||
            length(f.xy+back.xy) > max(2.5, 0.25*length(f.xy))) continue;
        float2 dx = float2(texel.x,0);
        float2 dy = float2(0,texel.y);
        float around = Luma(abs(texPrev.SampleLevel(samLinear,pa+dx,0).rgb -
                                texCur.SampleLevel(samLinear,pb+dx,0).rgb)) +
                       Luma(abs(texPrev.SampleLevel(samLinear,pa+dy,0).rgb -
                                texCur.SampleLevel(samLinear,pb+dy,0).rgb));
        float score = 0.5*error + 0.25*around;
        if (score >= best) continue;
        best = score;
        colour = lerp(ca,cb,t);
        weight = smoothstep(0.06,0.15,change) * (1.0-smoothstep(0.025,0.055,score));
    }
    return weight;
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const uint2 pixel = dt.xy;
    const float2 uv = (float2(pixel) + 0.5) / float2(srcSize);
    const float2 texel = 1.0 / float2(srcSize);
    const float t = clamp(tParam, 0.0, 1.04);

    if (t == 1.0 || t == 0.0)
    {
        dst[pixel] = float4(t == 1.0 ? texCur.Load(int3(pixel, 0)).rgb :
                                       texPrev.Load(int3(pixel, 0)).rgb, 1.0);
        return;
    }

    // The forward field is defined on the current/source-B image, not on the
    // interpolated output plane. Start with a field sample at uv, estimate the
    // current-frame source coordinate, then resample once at that coordinate.
    // This fixed-point refinement removes the half-motion positional bias that
    // appears when a spatially varying field is sampled only at output uv.
    const float4 initialFlowData = SampleSupportedFlow(flowTex, uv);
    const float2 initialFlow = clamp(initialFlowData.xy, -flowClamp, flowClamp);
    const float2 initialUvCur = saturate(uv - initialFlow * (1.0 - t) * texel);
    const float4 flowData = SampleSupportedFlow(flowTex, initialUvCur);
    const float flowConfidence = saturate(flowData.z);
    const float2 displacementUv = clamp(flowData.xy, -flowClamp, flowClamp) * texel;
    const float2 prevPos = uv + displacementUv * t;
    const float2 curPos = uv - displacementUv * (1.0 - t);
    const bool inBounds = all(prevPos >= 0.0) && all(prevPos <= 1.0) &&
                          all(curPos >= 0.0) && all(curPos <= 1.0);
    const bool flowValid = flowConfidence >= kFlowConfidenceThreshold &&
                           (t > 1.0 || inBounds);
    bool consistencyValid = (useBidirectionalFlow == 0);
    bool photoValid = false;
    float consistencyConfidence = (useBidirectionalFlow == 0) ? 1.0 : 0.0;
    float photoConfidence = 0.0;
    float predictionConfidence = 0.0;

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

    const float3 a = texPrev.Load(int3(pixel, 0)).rgb;
    const float3 b = texCur.Load(int3(pixel, 0)).rgb;
    [branch] if (MaxChannel(abs(a-b)) <= 0.05)
    {
        if (StableEdge(pixel, a, b))
        {
            StoreDiagnostic(pixel, flowConfidence, 0.0, 0.0, 0.0,
                            flowValid, false, false, 18u);
            dst[pixel] = float4(lerp(a,b,t), 1.0);
            return;
        }
    }

    float motionConfidence = flowConfidence;
    bool weakCandidate = false;
    if (useBidirectionalFlow != 0 && inBounds && flowConfidence >= 0.05)
    {
        const float4 reverseData = SampleSupportedFlow(reverseFlowTex, uvPrev);
        const float error = length(rawFlow + reverseData.xy);
        const float tolerance = max(2.5, length(rawFlow) * 0.20);
        consistencyConfidence = 1.0 - smoothstep(0.5 * tolerance, 1.5 * tolerance, error);
        motionConfidence = sqrt(flowConfidence * saturate(reverseData.z)) * consistencyConfidence;
        consistencyValid = reverseData.z >= kFlowConfidenceThreshold &&
                           consistencyConfidence >= kBidirectionalConfidenceThreshold &&
                           motionConfidence >= kBidirectionalConfidenceThreshold;
        weakCandidate = reverseData.z >= 0.05 && consistencyConfidence >= 0.70 &&
                        motionConfidence > 0.08 && length(F) >= 0.5;
    }

    float3 cPrev = 0.0, cCur = 0.0;
    if ((flowValid && consistencyValid) || weakCandidate)
    {
        cPrev = texPrev.SampleLevel(samLinear, uvPrev, 0).rgb;
        cCur = texCur.SampleLevel(samLinear, uvCur, 0).rgb;
        const float photoScale = max(tau * 2.0, 0.045);
        const float occScale = lerp(0.85, 1.35, saturate((kOcc - 8.0) / 12.0));
        photoConfidence = exp(-abs(Luma(cPrev) - Luma(cCur)) * occScale / photoScale);
        predictionConfidence = motionConfidence * photoConfidence;
        photoValid = predictionConfidence >= kPredictionConfidenceThreshold;
        if (flowValid && consistencyValid && photoValid)
        {
            const bool propagated = flowProvenanceEnabled != 0 &&
                flowProvenanceTex.SampleLevel(samPoint, initialUvCur, 0) > 0.5;
            StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, photoConfidence,
                            predictionConfidence, true, true, true, propagated ? 7u : 0u);
            dst[pixel] = float4(max(lerp(cPrev, cCur, t), 0.0), 1.0);
            return;
        }
    }

    // One shared global pass for all strict local failures.
    float model, fb, photo, prediction, symmetricWeight;
    float2 gPrev, gCur;
    float3 aWarp, bWarp;
    bool attempted;
    uint reason;
    if (TryGlobalMotionPrior(uv, texel, t, model, fb, photo, prediction,
                             gPrev, gCur, aWarp, bWarp, attempted, reason, symmetricWeight))
    {
        StoreDiagnostic(pixel, model, fb, photo, prediction, false, true, true, 5u);
        dst[pixel] = float4(max(lerp(aWarp, bWarp, t), 0.0), 1.0);
        return;
    }

    const float3 fallback = TemporalFallback(a, b, t);
    const float unwarpedError = Luma(abs(a - b));
    if (weakCandidate && photoConfidence >= 0.55 && predictionConfidence > 0.08)
    {
        const float gain = unwarpedError - Luma(abs(cPrev - cCur));
        const float weight = smoothstep(0.08, 0.20, predictionConfidence) *
                             smoothstep(0.0, 0.035, gain);
        if (weight > 0.05)
        {
            StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, photoConfidence,
                            predictionConfidence, flowValid, consistencyValid, false, 14u);
            dst[pixel] = float4(lerp(fallback, lerp(cPrev, cCur, t), weight), 1.0);
            return;
        }
    }
    // Only low-texture, non-edge pixels from an eligible pair of models
    // reach this path. Never extrapolate, clamp or use opposing hypotheses.
    if (reason == 11u && symmetricWeight > 0.05 &&
        all(gPrev >= 0.0) && all(gPrev <= 1.0) && all(gCur >= 0.0) && all(gCur <= 1.0))
    {
        const float4 details = flowConfidenceDetails.SampleLevel(samLinear, gCur, 0);
        aWarp = texPrev.SampleLevel(samLinear, gPrev, 0).rgb;
        bWarp = texCur.SampleLevel(samLinear, gCur, 0).rgb;
        const float colourError = Luma(abs(aWarp - bWarp));
        const float weight = symmetricWeight * smoothstep(0.0, 0.035, unwarpedError - colourError);
        if (details.y < 0.25 && details.a < 0.35 && colourError < 0.06 && weight > 0.05)
        {
            StoreDiagnostic(pixel, model, fb, photo, prediction, flowValid, false, false, 15u);
            dst[pixel] = float4(lerp(fallback, lerp(aWarp, bWarp, t), weight), 1.0);
            return;
        }
    }
    [branch] if (useBidirectionalFlow != 0 && reason == 9u && unwarpedError > 0.06)
    {
        float3 recovered;
        float recovery = RecoverEdge(uv, texel, t, unwarpedError, recovered);
        if (recovery > 0.05)
        {
            StoreDiagnostic(pixel, flowConfidence, consistencyConfidence, photoConfidence,
                            recovery, flowValid, consistencyValid, photoValid, 19u);
            dst[pixel] = float4(lerp(fallback, recovered, recovery), 1.0);
            return;
        }
    }
    StoreDiagnostic(pixel, attempted ? model : flowConfidence, attempted ? fb : consistencyConfidence,
                    attempted ? photo : photoConfidence, attempted ? prediction : predictionConfidence,
                    flowValid, attempted ? reason >= 12u : consistencyValid, false,
                    attempted ? reason : (!flowValid ? 1u : (!consistencyValid ? 2u : 3u)));
    dst[pixel] = float4(fallback, 1.0);
}
