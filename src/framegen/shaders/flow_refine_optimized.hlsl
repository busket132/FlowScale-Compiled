// Optimized half-resolution refinement for RTX 3070 Laptop
// - Uses 5-sample SAD like coarse pass
// - Aggressive radius limiting (max 3x3 refinement)
// float4 flow carries (x, y, confidence, best SAD)

Texture2D<float>  texPrev  : register(t0);
Texture2D<float>  texCur   : register(t1);
Texture2D<float4> texFlowA : register(t2);
RWTexture2D<float4> dstF   : register(u0);
RWTexture2D<float4> dstConfidence : register(u1);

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
};

// Cross-pattern 5-sample SAD for half-resolution refinement
float SadBlockHalf(int2 curC, int2 prevC)
{
    const int2 hi = int2(srcSize) / 2 - 1;
    if (any(curC < int2(1, 1)) || any(curC >= hi) ||
        any(prevC < int2(1, 1)) || any(prevC >= hi)) return 10000.0;
    const int2 c0 = curC;
    const int2 p0 = prevC;
    
    const float cCenter = texCur.Load(int3(c0, 0));
    const float pCenter = texPrev.Load(int3(p0, 0));
    float sad = abs(pCenter - cCenter);
    
    int2 dirs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int i = 0; i < 4; ++i) {
        int2 offset = dirs[i];
        int2 cPos = clamp(c0 + offset, int2(0, 0), hi);
        int2 pPos = clamp(p0 + offset, int2(0, 0), hi);
        sad += abs(texPrev.Load(int3(pPos, 0)) - texCur.Load(int3(cPos, 0)));
    }
    return sad;
}

float StructureTextureConfidenceHalf(int2 center, out float edgeConfidence)
{
    const int2 hi = int2(srcSize) / 2 - 1;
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
    const float lambdaMax = max(0.0, 0.5 * (trace + disc));
    // The minimum eigenvalue describes 2D matchability; the maximum eigenvalue
    // distinguishes a flat patch from a strong one-dimensional edge. Global
    // camera priors may fill flat regions, but must not smear across edges.
    edgeConfidence = saturate(sqrt(lambdaMax) / 0.05);
    return saturate(sqrt(lambdaMin) / 0.05);
}
[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const float2 halfSize = float2(int2(srcSize) / 2);
    const float2 centerF = (float2(dt.xy) + 0.5) * (halfSize / float2(dstSize)) - 0.5;
    const int2 center = clamp(int2(round(centerF)), int2(0, 0), int2(halfSize) - 1);
    const float4 prior = texFlowA.Load(int3(dt.xy, 0));
    if (any(center < int2(1, 1)) || any(center >= int2(halfSize) - 1))
    {
        dstF[dt.xy] = float4(prior.xy, 0.0, 10000.0);
        dstConfidence[dt.xy] = float4(0, 0, 0, 0.0);
        return;
    }

    const int2 priorD = int2(round(prior.xy * 0.5));
    float best = 10000.0;
    int2 bestD = priorD;
    
    // Aggressive radius limiting: max 3x3 around prior
    int activeRefineR = min(refineR, 2);  // Max 5x5 = 25 iterations
    
    if (activeRefineR == 1) {
        // 3x3 refinement around prior (9 candidates)
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int2 d = priorD + int2(dx, dy);
                const float sad = SadBlockHalf(center, center + d);
                const int2 rel = d - priorD;
                const int2 bestRel = bestD - priorD;
                const int mag2 = rel.x * rel.x + rel.y * rel.y;
                const int bestMag2 = bestRel.x * bestRel.x + bestRel.y * bestRel.y;
                if (sad < best - 1e-6 || (abs(sad - best) <= 1e-6 && mag2 < bestMag2)) {
                    best = sad;
                    bestD = d;
                }
            }
        }
    } else if (activeRefineR >= 2) {
        // 5x5 refinement (up to 25 candidates)
        for (int dy = -activeRefineR; dy <= activeRefineR; ++dy) {
            for (int dx = -activeRefineR; dx <= activeRefineR; ++dx) {
                const int2 d = priorD + int2(dx, dy);
                const float sad = SadBlockHalf(center, center + d);
                const int2 rel = d - priorD;
                const int2 bestRel = bestD - priorD;
                const int mag2 = rel.x * rel.x + rel.y * rel.y;
                const int bestMag2 = bestRel.x * bestRel.x + bestRel.y * bestRel.y;
                if (sad < best - 1e-6 || (abs(sad - best) <= 1e-6 && mag2 < bestMag2)) {
                    best = sad;
                    bestD = d;
                }
            }
        }
    }

    // Sub-pixel refinement with parabola fitting
    // Only do this if we have a good match
    if (best < 9999.0) {
        const float s1 = SadBlockHalf(center, center + bestD + int2(-1, 0));
        const float s0 = best;
        const float s2 = SadBlockHalf(center, center + bestD + int2(1, 0));
        float subX = 0.0;
        const float denX = s1 - 2.0 * s0 + s2;
        if (s0 <= s1 && s0 <= s2 && denX > 1e-6)
            subX = clamp(0.5 * (s1 - s2) / denX, -0.5, 0.5);

        const float t1 = SadBlockHalf(center, center + bestD + int2(0, -1));
        const float t2 = SadBlockHalf(center, center + bestD + int2(0, 1));
        float subY = 0.0;
        const float denY = t1 - 2.0 * s0 + t2;
        if (s0 <= t1 && s0 <= t2 && denY > 1e-6)
            subY = clamp(0.5 * (t1 - t2) / denY, -0.5, 0.5);

        // Uniqueness is established once by the coarse pyramid search. The
        // small refinement window samples the same peak, so adjacent offsets
        // must not be treated as independent competing matches.
        const float globalUniqueness = saturate(prior.z);
        float edgeConfidence = 0.0;
        const float textureConfidence = StructureTextureConfidenceHalf(center, edgeConfidence);
        const float matchConfidence = saturate(1.0 - best / 2.1);
        const float confidence = globalUniqueness * textureConfidence * matchConfidence;

        dstF[dt.xy] = float4((float2(bestD) + float2(subX, subY)) * 2.0, confidence, best);
        dstConfidence[dt.xy] = float4(globalUniqueness, textureConfidence,
                                      matchConfidence, edgeConfidence);
    } else {
        // Keep the prior vector only as a diagnostic seed. A failed local
        // refinement must not inherit the coarse global uniqueness as if it
        // were a verified final match; fail closed for the warp stage.
        dstF[dt.xy] = float4(prior.xy, 0.0, prior.w);
        dstConfidence[dt.xy] = float4(0.0, 0.0, 0.0, 0.0);
    }
}
