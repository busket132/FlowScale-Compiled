// FrameGen pass: occlusion-aware bidirectional warp + blend.
//
// For each output pixel:
//   F  = flow(uv)                       (cur -> prev, source px)
//   uvPrev = uv + F*t/srcSize           (sample prev where its content sits now)
//   uvCur  = uv - F*(1-t)/srcSize       (sample cur on the motion path)
//   wPrev/wCur = (1-t)/t, discredited by luma disagreement (occlusion proxy) and
//   by flow divergence (an occluded side pulls the field apart).
// Fully discredited blends fall back to the current frame — a crisp real frame
// always beats a smeared average ("almost no ghosting" priority order).
//
// warp_blend binds its own registers (the pyramid passes use different types):
Texture2D<float4> texPrev : register(t0);
Texture2D<float4> texCur  : register(t1);
Texture2D<float>  prevY   : register(t2);
Texture2D<float>  curY    : register(t3);
Texture2D<float2> flowTex : register(t4);
SamplerState samPoint     : register(s0);
SamplerState samLinear    : register(s1);
RWTexture2D<float4> dst   : register(u0);

cbuffer FgParams : register(b0)
{
    uint2 srcSize;      // frame size in px
    uint2 dstSize;      // output size in px (== srcSize for this pass)
    float tParam;       // sub-frame position 0..1(+)
    float tau;          // occlusion luma tolerance
    float kOcc;         // occlusion falloff
    float flowClamp;    // max |flow| in px
    int   searchR;      // coarse search radius (level px) - unused here
    int   refineR;      // refine search radius (level px) - unused here
    int   gridStep;     // flow grid step in source px - unused here
    float sharpen;      // reserved
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const float2 px  = float2(dt.x, dt.y) + 0.5;
    const float2 uv  = px / float2(srcSize);
    const float2 tex = 1.0 / float2(srcSize);

    // Flow is estimated on a coarse grid. A five-tap bilateral filter reduces
    // block-to-block vector flicker while preserving motion boundaries.
    const uint step = uint(max(gridStep, 1));
    const uint2 flowSize = max(uint2(1, 1), (srcSize + uint2(step - 1, step - 1)) / step);
    const int2 flowCell = clamp(int2(uv * float2(flowSize)), int2(0, 0), int2(flowSize) - 1);
    const float2 rawFlow = flowTex.Load(int3(flowCell, 0));
    float2 flowSum = rawFlow * 2.0;
    float flowWeight = 2.0;
    const float edgeScale = max(flowClamp * 0.10, 3.0);
    const int2 flowMax = int2(flowSize) - 1;
    const float2 flowL = flowTex.Load(int3(clamp(flowCell + int2(-1, 0), int2(0, 0), flowMax), 0));
    const float2 flowR = flowTex.Load(int3(clamp(flowCell + int2( 1, 0), int2(0, 0), flowMax), 0));
    const float2 flowU = flowTex.Load(int3(clamp(flowCell + int2(0, -1), int2(0, 0), flowMax), 0));
    const float2 flowD = flowTex.Load(int3(clamp(flowCell + int2(0,  1), int2(0, 0), flowMax), 0));
    const float wL = exp(-length(flowL - rawFlow) / edgeScale);
    const float wR = exp(-length(flowR - rawFlow) / edgeScale);
    const float wU = exp(-length(flowU - rawFlow) / edgeScale);
    const float wD = exp(-length(flowD - rawFlow) / edgeScale);
    flowSum += flowL * wL + flowR * wR + flowU * wU + flowD * wD;
    flowWeight += wL + wR + wU + wD;
    const float2 F = clamp(flowSum / max(flowWeight, 1e-4), -flowClamp, flowClamp);
    const float flowResidual = length(rawFlow - F);

    const float t = clamp(tParam, 0.0, 1.08);
    const float2 uvPrev = uv + F * t * tex;
    const float2 uvCur  = uv - F * (1.0 - t) * tex;

    const float3 cPrev = texPrev.SampleLevel(samLinear, uvPrev, 0).rgb;
    const float3 cCur  = texCur.SampleLevel(samLinear, uvCur, 0).rgb;
    const float  yPrev = prevY.SampleLevel(samLinear, uvPrev, 0);
    const float  yCur  = curY.SampleLevel(samLinear, uvCur, 0);

    float3 outC;
    const float3 curHere = texCur.SampleLevel(samLinear, uv, 0).rgb;
    // Keep confidence numerically useful for normal game motion. The old
    // kOcc*0.5 multiplier drove confidence almost to zero on ordinary edges,
    // causing most generated pixels to fall back to a full current-frame copy.
    const float occScale = lerp(0.75, 1.45, saturate((kOcc - 8.0) / 12.0));
    const float photoScale = max(tau * 2.5, 0.035);
    const float motionScale = max(flowClamp * 0.18, 4.0);
    const float photometricConfidence = exp(-abs(yPrev - yCur) / photoScale * occScale);
    const float motionConfidence = exp(-flowResidual / motionScale * occScale);
    const float confidence = saturate(photometricConfidence * motionConfidence);

    if (t <= 1.0)
    {
        // Blend only motion-compensated samples. The previous implementation
        // blended the result back toward the *unwarped* current pixel by
        // (1-prevSupport), which reintroduced a second copy of moving objects
        // and was a major source of ghosting/jitter.
        if (confidence < 0.02)
        {
            outC = curHere; // uncertain flow: prefer one crisp real sample
        }
        else
        {
            const float3 warpedBlend = lerp(cPrev, cCur, t);
            // Low-confidence pixels favour one crisp real sample; high-confidence
            // pixels use the motion-compensated interpolation.
            outC = lerp(curHere, warpedBlend, confidence);
        }
    }
    else
    {
        // Predict from the current endpoint only. At t>1, uvCur is the
        // backward sample position for the future output pixel. Extrapolating
        // a lerp between both endpoints amplified vector noise and caused
        // overshoot. Confidence also limits how much uncertain flow is trusted.
        const float horizon = saturate((t - 1.0) / 0.08);
        // Fade prediction trust toward the real current frame as the horizon
        // grows; this retains the low-latency feel without amplifying noisy flow.
        const float predictionWeight = confidence * exp(-2.2 * horizon);
        outC = lerp(curHere, cCur, predictionWeight);
    }

    dst[dt.xy] = float4(max(outC, 0.0), 1.0);
}
