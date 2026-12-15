// Optimized coarse optical flow for RTX 3070 Laptop
// - Reduced SAD from 9 samples (3x3) to 5 samples (cross pattern)
// - Aggressive search radius limiting
// - Branch-minimized matching confidence
// Output: float4 = (cur->prev flow in source pixels, confidence, best SAD)

Texture2D<float> texPrev : register(t0);
Texture2D<float> texCur  : register(t1);
RWTexture2D<float4> dstF : register(u0);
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

// Cross-pattern 5-sample SAD for coarse matching
// Much faster than 3x3 (9 samples) while preserving edge detection
float SadBlock(int2 curC, int2 prevC)
{
    const int2 hi = int2(srcSize) / 4 - 1;
    if (any(curC < int2(1, 1)) || any(curC >= hi) ||
        any(prevC < int2(1, 1)) || any(prevC >= hi)) return 10000.0;
    const int2 c0 = curC;
    const int2 p0 = prevC;
    
    // Load center + 4 cardinal neighbors
    const float cCenter = texCur.Load(int3(c0, 0));
    const float pCenter = texPrev.Load(int3(p0, 0));
    float sad = abs(pCenter - cCenter);
    
    // Optim: Load cardinal samples in parallel (compiler will optimize)
    int2 dirs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    for (int i = 0; i < 4; ++i) {
        int2 offset = dirs[i];
        int2 cPos = clamp(c0 + offset, int2(0, 0), hi);
        int2 pPos = clamp(p0 + offset, int2(0, 0), hi);
        sad += abs(texPrev.Load(int3(pPos, 0)) - texCur.Load(int3(cPos, 0)));
    }
    return sad;
}

// Local structure-tensor confidence: distinguish corners from one-dimensional
// edges instead of treating any gradient energy as a fully constrained match.
float StructureTextureConfidenceQuarter(int2 center, out float edgeConfidence)
{
    const int2 hi = int2(srcSize) / 4 - 1;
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
    edgeConfidence = saturate(sqrt(lambdaMax) / 0.05);
    return saturate(sqrt(lambdaMin) / 0.05);
}
float PeakUniqueness(float bestSad, float secondSad)
{
    if (secondSad >= 9999.0 || secondSad <= bestSad + 1e-6) return 0.0;
    const float relativeMargin = (secondSad - bestSad) / max(abs(secondSad), 0.02);
    return saturate(relativeMargin * 2.5);
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const float2 quarterSize = float2(int2(srcSize) / 4);
    const float2 centerF = (float2(dt.xy) + 0.5) *
                           (quarterSize / float2(dstSize)) - 0.5;
    const int2 center = clamp(int2(round(centerF)), int2(0, 0), int2(quarterSize) - 1);
    
    // Keep Performance at 7x7 and allow Balanced a 9x9 search.
    int activeSearchR = min(searchR, 4);  // Max 9x9 = 81 iterations
    
    float best = 10000.0;
    float second = 10000.0;
    int2 bestD = int2(0, 0);
    
    // Unrolled inner loop for small searchR values
    // This helps the GPU compiler optimize better than dynamic loops
    if (activeSearchR == 1) {
        // 3x3 search (9 candidates) - ultra fast
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int2 d = int2(dx, dy);
                const float sad = SadBlock(center, center + d);
                const int mag2 = d.x * d.x + d.y * d.y;
                const int bestMag2 = bestD.x * bestD.x + bestD.y * bestD.y;
                if (sad < best - 1e-6 || (abs(sad - best) <= 1e-6 && mag2 < bestMag2)) {
                    second = best;
                    best = sad;
                    bestD = d;
                } else if (sad < second) {
                    second = sad;
                }
            }
        }
    } else {
        // 5x5 or 7x7 search with clamping
        for (int dy = -activeSearchR; dy <= activeSearchR; ++dy) {
            for (int dx = -activeSearchR; dx <= activeSearchR; ++dx) {
                const int2 d = int2(dx, dy);
                const float sad = SadBlock(center, center + d);
                const int mag2 = d.x * d.x + d.y * d.y;
                const int bestMag2 = bestD.x * bestD.x + bestD.y * bestD.y;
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

    // Confidence computation with optimized branch-free logic
    const float uniqueness = PeakUniqueness(best, second);
    float edgeConfidence = 0.0;
    const float textureConfidence = StructureTextureConfidenceQuarter(center, edgeConfidence);
    const float matchConfidence = saturate(1.0 - best / 1.65);
    const float confidence = uniqueness * textureConfidence * matchConfidence;

    dstF[dt.xy] = float4(float2(bestD) * 4.0, confidence, best);
    // RGBA = uniqueness, 2D texture confidence, match confidence, edge strength.
    dstConfidence[dt.xy] = float4(uniqueness, textureConfidence, matchConfidence, edgeConfidence);
}
