// Coarse optical flow with an explicit confidence channel.
// Output float4 = (cur->prev flow in source pixels, confidence, best SAD).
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
}

// Five-sample cross SAD. The old 3x3 patch loaded nine pairs for every
// candidate displacement; this preserves a center + cardinal structure with
// substantially fewer texture reads. PatchEnergy still rejects flat regions.
float SadBlock(int2 curC, int2 prevC)
{
    const int2 hi = int2(srcSize) / 4 - 1;
    const int2 c0 = clamp(curC, int2(0, 0), hi);
    const int2 p0 = clamp(prevC, int2(0, 0), hi);
    const int2 left = int2(-1, 0);
    const int2 right = int2(1, 0);
    const int2 up = int2(0, -1);
    const int2 down = int2(0, 1);

    float sad = abs(texPrev.Load(int3(p0, 0)) - texCur.Load(int3(c0, 0)));
    sad += abs(texPrev.Load(int3(clamp(p0 + left, int2(0, 0), hi), 0)) -
               texCur.Load(int3(clamp(c0 + left, int2(0, 0), hi), 0)));
    sad += abs(texPrev.Load(int3(clamp(p0 + right, int2(0, 0), hi), 0)) -
               texCur.Load(int3(clamp(c0 + right, int2(0, 0), hi), 0)));
    sad += abs(texPrev.Load(int3(clamp(p0 + up, int2(0, 0), hi), 0)) -
               texCur.Load(int3(clamp(c0 + up, int2(0, 0), hi), 0)));
    sad += abs(texPrev.Load(int3(clamp(p0 + down, int2(0, 0), hi), 0)) -
               texCur.Load(int3(clamp(c0 + down, int2(0, 0), hi), 0)));
    return sad;
}

float PatchEnergy(int2 c)
{
    // Five-sample local gradient is a cheaper texture-confidence measure than
    // the previous 3x3 mean + 3x3 deviation (18 additional texture loads).
    const int2 hi = int2(srcSize) / 4 - 1;
    const int2 p = clamp(c, int2(0, 0), hi);
    const float center = texCur.Load(int3(p, 0));
    const float l = texCur.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), hi), 0));
    const float r = texCur.Load(int3(clamp(p + int2( 1, 0), int2(0, 0), hi), 0));
    const float u = texCur.Load(int3(clamp(p + int2(0, -1), int2(0, 0), hi), 0));
    const float d = texCur.Load(int3(clamp(p + int2(0,  1), int2(0, 0), hi), 0));
    return (abs(l - center) + abs(r - center) +
            abs(u - center) + abs(d - center)) * 0.25;
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    const int2 center = int2(dt.x, dt.y) * max(gridStep / 4, 1);
    float best = 1e9;
    float second = 1e9;
    int2 bestD = int2(0, 0);
    [loop]
    for (int dy = -searchR; dy <= searchR; ++dy)
    [loop]
    for (int dx = -searchR; dx <= searchR; ++dx)
    {
        const int2 d = int2(dx, dy);
        const float sad = SadBlock(center, center + d);
        const int mag2 = d.x * d.x + d.y * d.y;
        const int bestMag2 = bestD.x * bestD.x + bestD.y * bestD.y;
        // Deterministic tie break: on a flat/ambiguous patch prefer the
        // smallest displacement instead of whichever loop offset came first.
        if (sad < best - 1e-6 || (abs(sad - best) <= 1e-6 && mag2 < bestMag2))
        {
            second = best;
            best = sad;
            bestD = d;
        }
        else if (sad < second)
        {
            second = sad;
        }
    }

    const float uniqueness = saturate((second - best) * 12.0);
    const float textureConfidence = saturate(PatchEnergy(center) * 18.0);
    const float matchConfidence = saturate(1.0 - best / 1.65);
    const float confidence = uniqueness * textureConfidence * matchConfidence;

    dstF[dt.xy] = float4(float2(bestD) * 4.0, confidence, best);
    // RGBA = uniqueness, texture, match, prior-confidence (1 for this level).
    dstConfidence[dt.xy] = float4(uniqueness, textureConfidence, matchConfidence, 1.0);
}
