// D3D11-compatible coarse-to-fine block optical flow, following the multi-level
// search approach used by FidelityFX Optical Flow. This is a separate SM5
// implementation for FlowScale; it does not include AMD shader source code.
// Vectors point from the current image to the previous image and are stored
// in full input-pixel units at every pyramid level.
Texture2D<float>  texPrev      : register(t0);
Texture2D<float>  texCur       : register(t1);
Texture2D<float4> texPriorFlow : register(t2);
RWTexture2D<float4> dstFlow   : register(u0);
RWTexture2D<float4> dstConfidence : register(u1);
SamplerState samLinear        : register(s0);

cbuffer FlowPyramidParams : register(b0)
{
    uint2 lumaSize;
    uint2 flowSize;
    int gridStep;
    int levelScale;
    int searchRadius;
    int usePrior;
}

float BlockSad(int2 currentCenter, int2 previousCenter)
{
    const int2 hi = int2(lumaSize) - 1;
    // Do not replicate border texels into a matching patch. Clamping a patch
    // creates artificial low-SAD matches at image edges and poisons confidence.
    if (any(currentCenter < int2(1, 1)) || any(currentCenter >= hi) ||
        any(previousCenter < int2(1, 1)) || any(previousCenter >= hi)) return 10000.0;
    const int2 c = currentCenter;
    const int2 p = previousCenter;
    float sad = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            const int2 d = int2(x, y);
            sad += abs(texCur.Load(int3(clamp(c + d, int2(0, 0), hi), 0)) -
                       texPrev.Load(int3(clamp(p + d, int2(0, 0), hi), 0)));
        }
    }
    return sad * (1.0 / 9.0);
}

float StructureTextureConfidence(int2 center)
{
    const int2 hi = int2(lumaSize) - 1;
    float jxx = 0.0;
    float jxy = 0.0;
    float jyy = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            const int2 p = clamp(center + int2(x, y), int2(0, 0), hi);
            const float gx = 0.5 * (
                texCur.Load(int3(clamp(p + int2(1, 0), int2(0, 0), hi), 0)) -
                texCur.Load(int3(clamp(p - int2(1, 0), int2(0, 0), hi), 0)));
            const float gy = 0.5 * (
                texCur.Load(int3(clamp(p + int2(0, 1), int2(0, 0), hi), 0)) -
                texCur.Load(int3(clamp(p - int2(0, 1), int2(0, 0), hi), 0)));
            jxx += gx * gx;
            jxy += gx * gy;
            jyy += gy * gy;
        }
    }
    jxx *= (1.0 / 9.0);
    jxy *= (1.0 / 9.0);
    jyy *= (1.0 / 9.0);
    const float trace = jxx + jyy;
    const float disc = sqrt(max((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy, 0.0));
    const float lambdaMin = max(0.0, 0.5 * (trace - disc));
    // The minimum eigenvalue rejects one-dimensional edges (aperture problem)
    // while preserving corners and genuinely two-dimensional texture.
    return saturate(sqrt(lambdaMin) / 0.05);
}
float PeakUniqueness(float bestSad, float secondSad)
{
    if (secondSad >= 9999.0 || secondSad <= bestSad + 1e-6) return 0.0;
    const float relativeMargin = (secondSad - bestSad) / max(abs(secondSad), 0.02);
    return saturate(relativeMargin * 2.5);
}

float4 SamplePriorVectorMedoid(float2 uv)
{
    uint priorWidth = 0;
    uint priorHeight = 0;
    texPriorFlow.GetDimensions(priorWidth, priorHeight);
    const float2 priorSize = max(float2(priorWidth, priorHeight), float2(1.0, 1.0));
    const float2 texel = 1.0 / priorSize;
    float4 candidates[5];
    candidates[0] = texPriorFlow.SampleLevel(samLinear, uv, 0);
    candidates[1] = texPriorFlow.SampleLevel(samLinear, saturate(uv - float2(texel.x, 0)), 0);
    candidates[2] = texPriorFlow.SampleLevel(samLinear, saturate(uv + float2(texel.x, 0)), 0);
    candidates[3] = texPriorFlow.SampleLevel(samLinear, saturate(uv - float2(0, texel.y)), 0);
    candidates[4] = texPriorFlow.SampleLevel(samLinear, saturate(uv + float2(0, texel.y)), 0);

    // Pick an observed vector (medoid), rather than averaging a single bad
    // coarse-level outlier into the seed used by every finer level.
    float bestCost = 1e30;
    int bestIndex = 0;
    [unroll]
    for (int i = 0; i < 5; ++i)
    {
        float cost = 0.0;
        [unroll]
        for (int j = 0; j < 5; ++j)
            cost += length(candidates[i].xy - candidates[j].xy);
        if (cost < bestCost)
        {
            bestCost = cost;
            bestIndex = i;
        }
    }
    return candidates[bestIndex];
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThread : SV_DispatchThreadID)
{
    if (dispatchThread.x >= flowSize.x || dispatchThread.y >= flowSize.y) return;

    const uint2 block = dispatchThread.xy;
    const float2 flowUv = (float2(block) + 0.5) / float2(flowSize);
    float4 prior = float4(0, 0, 1, 0);
    float priorGlobalUniqueness = 1.0;
    if (usePrior != 0)
    {
        prior = SamplePriorVectorMedoid(flowUv);
        // The flow texture's Z channel carries the coarsest global uniqueness
        // value unchanged through every finer pyramid level.
        priorGlobalUniqueness = saturate(prior.z);
    }
    // Align estimates to the centres represented by flowTex.SampleLevel in
    // warp_blend.hlsl. The old block*gridStep/2 placed estimates at cell
    // corners, while normalized sampling interpreted them as cell centres.
    // Use the actual per-level dimensions because ceil-halving makes the
    // coarsest grid cells non-uniform relative to the nominal gridStep.
    const float2 centerF = (float2(block) + 0.5) *
                           (float2(lumaSize) / float2(flowSize)) - 0.5;
    const int2 center = clamp(int2(round(centerF)), int2(0, 0), int2(lumaSize) - 1);
    if (any(center < int2(1, 1)) || any(center >= int2(lumaSize) - 1))
    {
        dstFlow[block] = float4(prior.xy, 0.0, 10000.0);
        dstConfidence[block] = float4(0, 0, 0, usePrior != 0 ? saturate(prior.z) : 1.0);
        return;
    }

    const int2 priorAtLevel = usePrior != 0
        ? int2(round(prior.xy / float(levelScale))) : int2(0, 0);
    float bestSad = 10000.0;
    int2 bestOffset = int2(0, 0);
    [loop]
    for (int dy = -searchRadius; dy <= searchRadius; ++dy)
    {
        [loop]
        for (int dx = -searchRadius; dx <= searchRadius; ++dx)
        {
            const int2 offset = int2(dx, dy);
            const float sad = BlockSad(center, center + priorAtLevel + offset);
            const int mag2 = dx * dx + dy * dy;
            const int bestMag2 = bestOffset.x * bestOffset.x + bestOffset.y * bestOffset.y;
            if (sad < bestSad - 1e-6 ||
                (abs(sad - bestSad) <= 1e-6 && mag2 < bestMag2))
            {
                bestSad = sad;
                bestOffset = offset;
            }
        }
    }

    // Measure uniqueness against a different local minimum, not the adjacent
    // samples belonging to the same broad SAD basin. A 3x3 suppression window
    // around the winner avoids the systematic low-uniqueness bias observed in
    // small residual searches. Only the coarsest level performs this global
    // measurement; finer levels carry it unchanged with the vector seed.
    float globalUniqueness = priorGlobalUniqueness;
    if (usePrior == 0)
    {
        const int suppressionRadius = max(1, searchRadius / 3);
        float secondDistinctSad = 10000.0;
        [loop]
        for (int dy = -searchRadius; dy <= searchRadius; ++dy)
        {
            [loop]
            for (int dx = -searchRadius; dx <= searchRadius; ++dx)
            {
                if (abs(dx - bestOffset.x) <= suppressionRadius &&
                    abs(dy - bestOffset.y) <= suppressionRadius) continue;
                const float sad = BlockSad(center, center + int2(dx, dy));
                secondDistinctSad = min(secondDistinctSad, sad);
            }
        }
        globalUniqueness = PeakUniqueness(bestSad, secondDistinctSad);
    }

    const int2 displacement = (priorAtLevel + bestOffset) * levelScale;
    const float textureConfidence = StructureTextureConfidence(center);
    const float matchConfidence = saturate(1.0 - bestSad / 0.18);

    // .z carries global uniqueness between pyramid levels. The final half-res
    // refinement combines it with fresh local texture and photometric evidence
    // to produce the final confidence consumed by warp_blend.hlsl.
    dstFlow[block] = float4(float2(displacement), globalUniqueness, bestSad);
    dstConfidence[block] = float4(globalUniqueness, textureConfidence,
                                  matchConfidence, priorGlobalUniqueness);
}
