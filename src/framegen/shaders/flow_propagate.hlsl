// Edge-aware, confidence-preserving propagation for low-texture flow cells.
// High-confidence local matches are immutable anchors. Only genuinely flat,
// low-confidence cells are filled from a coherent neighbourhood; 1-D edges
// and object boundaries are deliberately left to local flow or global prior.
Texture2D<float4> texRawFlow       : register(t0); // dx, dy, confidence, SAD
Texture2D<float4> texRawConfidence : register(t1); // uniqueness, texture, match, edge
Texture2D<float>  texCurrentLuma   : register(t2); // quarter-resolution luma
RWTexture2D<float4> dstFlow        : register(u0);
RWTexture2D<float4> dstConfidence  : register(u1);
RWTexture2D<float> dstProvenance   : register(u2); // 0=local estimate, 1=propagated

cbuffer FlowPropagateParams : register(b0)
{
    uint2 flowSize;
    uint2 lumaSize;
    float minAnchorConfidence;
    float minOutputConfidence;
    int radius;
    float maxFlowPx;
}

float SampleCellLuma(uint2 cell)
{
    const float2 centerF = (float2(cell) + 0.5) *
                           (float2(lumaSize) / float2(flowSize)) - 0.5;
    const int2 center = clamp(int2(round(centerF)), int2(0, 0), int2(lumaSize) - 1);
    return texCurrentLuma.Load(int3(center, 0));
}

// Maximum luma discontinuity along the grid path between a weak target and a
// candidate anchor. Endpoint-only color similarity can miss a boundary when
// both sides have similar brightness; this short path test blocks propagation
// across an intervening edge without a full-resolution edge detector.
float EdgePathWeight(uint2 from, uint2 to, float fromLuma, float toLuma)
{
    const int2 delta = int2(to) - int2(from);
    const int steps = max(abs(delta.x), abs(delta.y));
    if (steps <= 0) return 1.0;
    float previous = fromLuma;
    float maxJump = 0.0;
    [loop]
    for (int step = 1; step <= steps; ++step)
    {
        const float u = float(step) / float(steps);
        const int2 pathCell = (step == steps) ? int2(to) :
            int2(round(lerp(float2(from), float2(to), u)));
        const float current = (step == steps) ? toLuma : SampleCellLuma(uint2(pathCell));
        maxJump = max(maxJump, abs(current - previous));
        previous = current;
    }
    return exp(-maxJump / 0.10);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThread : SV_DispatchThreadID)
{
    if (dispatchThread.x >= flowSize.x || dispatchThread.y >= flowSize.y) return;

    const uint2 cell = dispatchThread.xy;
    const float4 rawFlow = texRawFlow.Load(int3(cell, 0));
    const float4 rawConfidence = texRawConfidence.Load(int3(cell, 0));
    const float textureConfidence = saturate(rawConfidence.y);
    const float edgeConfidence = saturate(rawConfidence.a);

    // Preserve trusted local flow verbatim. Propagation must never overwrite a
    // match already supported by the current/previous image pair.
    if (!all(isfinite(rawFlow)) || rawFlow.z >= minAnchorConfidence ||
        textureConfidence >= 0.25 || edgeConfidence >= 0.35)
    {
        dstFlow[cell] = rawFlow;
        dstConfidence[cell] = rawConfidence;
        dstProvenance[cell] = 0.0;
        return;
    }

    const float targetLuma = SampleCellLuma(cell);
    const int safeRadius = clamp(radius, 1, 4);
    const int2 gridMax = int2(flowSize) - 1;
    float totalWeight = 0.0;
    float2 weightedFlow = 0.0;
    float weightedConfidence = 0.0;
    float weightedUniqueness = 0.0;
    float weightedMatch = 0.0;
    float weightedSad = 0.0;
    float minDistance = 1e6;
    uint anchorCount = 0u;

    [loop]
    for (int dy = -safeRadius; dy <= safeRadius; ++dy)
    {
        [loop]
        for (int dx = -safeRadius; dx <= safeRadius; ++dx)
        {
            if (dx == 0 && dy == 0) continue;
            const int2 offset = int2(dx, dy);
            const int2 neighbourI = int2(cell) + offset;
            if (any(neighbourI < 0) || any(neighbourI > gridMax)) continue;
            const uint2 neighbour = uint2(neighbourI);
            const float4 flow = texRawFlow.Load(int3(neighbour, 0));
            const float4 confidence = texRawConfidence.Load(int3(neighbour, 0));
            if (!all(isfinite(flow)) || !all(isfinite(confidence)) ||
                flow.z < minAnchorConfidence || length(flow.xy) > maxFlowPx)
                continue;

            const float neighbourLuma = SampleCellLuma(neighbour);
            const float colourWeight = exp(-abs(targetLuma - neighbourLuma) / 0.075);
            const float edgeWeight = 1.0 - 0.5 * abs(edgeConfidence - saturate(confidence.a));
            const float distance2 = float(dx * dx + dy * dy);
            const float spatialWeight = exp(-distance2 / 8.0);
            const float pathWeight = EdgePathWeight(cell, neighbour, targetLuma, neighbourLuma);
            const float weight = saturate(flow.z) * colourWeight * edgeWeight *
                                 spatialWeight * pathWeight;
            if (weight <= 1e-4) continue;

            totalWeight += weight;
            weightedFlow += flow.xy * weight;
            weightedConfidence += saturate(flow.z) * weight;
            weightedUniqueness += saturate(confidence.x) * weight;
            weightedMatch += saturate(confidence.z) * weight;
            weightedSad += max(flow.w, 0.0) * weight;
            anchorCount++;
        }
    }

    if (anchorCount < 2u || totalWeight < 0.40)
    {
        dstFlow[cell] = rawFlow;
        dstConfidence[cell] = rawConfidence;
        dstProvenance[cell] = 0.0;
        return;
    }

    float2 meanFlow = weightedFlow / totalWeight;
    const float robustScale = clamp(2.5 + length(meanFlow) * 0.08, 3.0, 9.0);
    // Only count neighbours surviving the robust pass. A single textured
    // anchor must not be enough to fill a flat cell.
    uint inliers = 0u;
    float robustWeightSum = 0.0;
    float2 robustFlow = 0.0;
    float robustConfidence = 0.0;
    float robustUniqueness = 0.0;
    float robustMatch = 0.0;
    float robustSad = 0.0;
    float residualSum = 0.0;

    // Revisit the same edge-aware anchors and reject vectors that disagree
    // with the local consensus (Tukey biweight). This avoids averaging two
    // independently moving layers into a physically impossible middle vector.
    [loop]
    for (int dy = -safeRadius; dy <= safeRadius; ++dy)
    {
        [loop]
        for (int dx = -safeRadius; dx <= safeRadius; ++dx)
        {
            if (dx == 0 && dy == 0) continue;
            const int2 neighbourI = int2(cell) + int2(dx, dy);
            if (any(neighbourI < 0) || any(neighbourI > gridMax)) continue;
            const uint2 neighbour = uint2(neighbourI);
            const float4 flow = texRawFlow.Load(int3(neighbour, 0));
            const float4 confidence = texRawConfidence.Load(int3(neighbour, 0));
            if (!all(isfinite(flow)) || !all(isfinite(confidence)) ||
                flow.z < minAnchorConfidence || length(flow.xy) > maxFlowPx)
                continue;

            const float neighbourLuma = SampleCellLuma(neighbour);
            const float colourWeight = exp(-abs(targetLuma - neighbourLuma) / 0.075);
            const float edgeWeight = 1.0 - 0.5 * abs(edgeConfidence - saturate(confidence.a));
            const float distance2 = float(dx * dx + dy * dy);
            const float spatialWeight = exp(-distance2 / 8.0);
            const float pathWeight = EdgePathWeight(cell, neighbour, targetLuma, neighbourLuma);
            const float baseWeight = saturate(flow.z) * colourWeight * edgeWeight *
                                     spatialWeight * pathWeight;
            if (baseWeight <= 1e-4) continue;

            const float residual = length(flow.xy - meanFlow);
            const float u = residual / robustScale;
            const float oneMinus = max(0.0, 1.0 - u * u);
            const float weight = baseWeight * oneMinus * oneMinus;
            if (weight <= 1e-5) continue;
            if (weight >= 0.05)
            {
                ++inliers;
                minDistance = min(minDistance, sqrt(distance2));
            }
            robustWeightSum += weight;
            robustFlow += flow.xy * weight;
            robustConfidence += saturate(flow.z) * weight;
            robustUniqueness += saturate(confidence.x) * weight;
            robustMatch += saturate(confidence.z) * weight;
            robustSad += max(flow.w, 0.0) * weight;
            residualSum += residual * weight;
        }
    }

    if (inliers < 2u || robustWeightSum < 0.25)
    {
        dstFlow[cell] = rawFlow;
        dstConfidence[cell] = rawConfidence;
        dstProvenance[cell] = 0.0;
        return;
    }

    meanFlow = robustFlow / robustWeightSum;
    const float meanResidual = residualSum / robustWeightSum;
    const float coherence = exp(-meanResidual / robustScale);
    const float support = saturate(robustWeightSum / 0.85);
    const float locality = exp(-minDistance / 4.0);
    const float averageConfidence = robustConfidence / robustWeightSum;
    const float propagatedConfidence = min(0.35,
        averageConfidence * coherence * support * locality);

    if (!all(isfinite(meanFlow)) || propagatedConfidence < minOutputConfidence ||
        length(meanFlow) > maxFlowPx)
    {
        dstFlow[cell] = rawFlow;
        dstConfidence[cell] = rawConfidence;
        dstProvenance[cell] = 0.0;
        return;
    }

    const float uniqueness = saturate((robustUniqueness / robustWeightSum) * coherence);
    const float match = saturate((robustMatch / robustWeightSum) * coherence);
    const float sad = max(0.0, robustSad / robustWeightSum);
    dstFlow[cell] = float4(meanFlow, propagatedConfidence, sad);
    // Texture/edge remain the target cell's own measurements. Consumers can
    // distinguish a flat propagated patch from a genuinely textured anchor.
    dstConfidence[cell] = float4(uniqueness, textureConfidence, match, edgeConfidence);
    dstProvenance[cell] = 1.0;
}
