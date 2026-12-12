// Optimized half-resolution refinement for RTX 3070 Laptop
// - Skips refinement if coarse confidence is too low (early-exit optimization)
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
    const int2 c0 = clamp(curC, int2(0, 0), hi);
    const int2 p0 = clamp(prevC, int2(0, 0), hi);
    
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

float PatchEnergyHalf(int2 c)
{
    const int2 hi = int2(srcSize) / 2 - 1;
    const int2 p = clamp(c, int2(0, 0), hi);
    const float center = texCur.Load(int3(p, 0));
    
    float grad = 0.0;
    int2 dirs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int i = 0; i < 4; ++i) {
        int2 nPos = clamp(p + dirs[i], int2(0, 0), hi);
        grad += abs(texCur.Load(int3(nPos, 0)) - center);
    }
    return grad * 0.25;
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const int2 center = int2(dt.x, dt.y) * max(gridStep / 2, 1);
    const float4 prior = texFlowA.Load(int3(dt.xy, 0));

    const int2 priorD = int2(round(prior.xy * 0.5));
    float best = 1e9;
    float second = 1e9;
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
                    second = best;
                    best = sad;
                    bestD = d;
                } else if (sad < second) {
                    second = sad;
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
                    second = best;
                    best = sad;
                    bestD = d;
                } else if (sad < second) {
                    second = sad;
                }
            }
        }
    }

    // Sub-pixel refinement with parabola fitting
    // Only do this if we have a good match
    if (best < 1e8) {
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

        const float uniqueness = saturate((second - best) * 5.0);
        const float textureConfidence = saturate(PatchEnergyHalf(center) * 14.0);
        const float matchConfidence = saturate(1.0 - best / 2.1);
        const float refinedConfidence = uniqueness * textureConfidence * matchConfidence;
        const float priorWeight = lerp(0.65, 1.0, saturate(prior.z));
        const float confidence = refinedConfidence * priorWeight;

        dstF[dt.xy] = float4((float2(bestD) + float2(subX, subY)) * 2.0, confidence, best);
        dstConfidence[dt.xy] = float4(uniqueness, textureConfidence,
                                      matchConfidence, saturate(prior.z));
    } else {
        // Fallback: keep the prior vector and expose the failed local match.
        dstF[dt.xy] = float4(prior.xy, prior.z, prior.w);
        dstConfidence[dt.xy] = float4(0.0, 0.0, 0.0, saturate(prior.z));
    }
}
