// Coarse optical flow with an explicit confidence channel.
// Output float4 = (cur->prev flow in source pixels, confidence, best SAD).
Texture2D<float> texPrev : register(t0);
Texture2D<float> texCur  : register(t1);
RWTexture2D<float4> dstF : register(u0);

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

float SadBlock(int2 curC, int2 prevC)
{
    float sad = 0.0;
    [unroll]
    for (int j = -1; j <= 1; ++j)
    [unroll]
    for (int i = -1; i <= 1; ++i)
    {
        const int2 d = int2(i, j);
        const int2 pc = clamp(prevC + d, int2(0, 0), int2(srcSize) / 4 - 1);
        const int2 cc = clamp(curC + d,  int2(0, 0), int2(srcSize) / 4 - 1);
        sad += abs(texPrev.Load(int3(pc, 0)) - texCur.Load(int3(cc, 0)));
    }
    return sad;
}

float PatchEnergy(int2 c)
{
    float sum = 0.0;
    [unroll]
    for (int j = -1; j <= 1; ++j)
    [unroll]
    for (int i = -1; i <= 1; ++i)
    {
        const int2 p = clamp(c + int2(i, j), int2(0, 0), int2(srcSize) / 4 - 1);
        sum += texCur.Load(int3(p, 0));
    }
    const float mean = sum / 9.0;
    float energy = 0.0;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    [unroll]
    for (int x = -1; x <= 1; ++x)
    {
        const int2 p = clamp(c + int2(x, y), int2(0, 0), int2(srcSize) / 4 - 1);
        energy += abs(texCur.Load(int3(p, 0)) - mean);
    }
    return energy / 9.0;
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
    const float textureConfidence = saturate(PatchEnergy(center) * 24.0);
    const float matchConfidence = saturate(1.0 - best / 2.25);
    const float confidence = uniqueness * textureConfidence * matchConfidence;

    dstF[dt.xy] = float4(float2(bestD) * 4.0, confidence, best);
}
