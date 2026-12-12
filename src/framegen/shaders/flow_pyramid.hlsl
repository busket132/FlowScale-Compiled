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
    const int2 c = clamp(currentCenter, int2(0, 0), hi);
    const int2 p = clamp(previousCenter, int2(0, 0), hi);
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

float LocalTextureEnergy(int2 center)
{
    const int2 hi = int2(lumaSize) - 1;
    const int2 p = clamp(center, int2(0, 0), hi);
    const float c = texCur.Load(int3(p, 0));
    const float l = texCur.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), hi), 0));
    const float r = texCur.Load(int3(clamp(p + int2( 1, 0), int2(0, 0), hi), 0));
    const float u = texCur.Load(int3(clamp(p + int2(0, -1), int2(0, 0), hi), 0));
    const float d = texCur.Load(int3(clamp(p + int2(0,  1), int2(0, 0), hi), 0));
    return (abs(l - c) + abs(r - c) + abs(u - c) + abs(d - c)) * 0.25;
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThread : SV_DispatchThreadID)
{
    if (dispatchThread.x >= flowSize.x || dispatchThread.y >= flowSize.y) return;

    const uint2 block = dispatchThread.xy;
    const float2 flowUv = (float2(block) + 0.5) / float2(flowSize);
    // Keep sample centers aligned with the existing half-resolution refine
    // pass. Each flow level is downsampled alongside the luma pyramid, so the
    // source-grid spacing remains gridStep / 2 in that level's texels.
    const float2 centerF = float2(block) * (float(gridStep) * 0.5);
    const int2 center = clamp(int2(centerF), int2(0, 0), int2(lumaSize) - 1);

    float4 prior = float4(0, 0, 1, 0);
    if (usePrior != 0)
        prior = texPriorFlow.SampleLevel(samLinear, flowUv, 0);

    const int2 priorAtLevel = usePrior != 0
        ? int2(round(prior.xy / float(levelScale))) : int2(0, 0);
    float bestSad = 1e9;
    float secondSad = 1e9;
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
                secondSad = bestSad;
                bestSad = sad;
                bestOffset = offset;
            }
            else if (sad < secondSad)
            {
                secondSad = sad;
            }
        }
    }

    const int2 displacement = (priorAtLevel + bestOffset) * levelScale;
    const float uniqueness = saturate((secondSad - bestSad) * 10.0);
    const float textureConfidence = saturate(LocalTextureEnergy(center) * 24.0);
    const float matchConfidence = saturate(1.0 - bestSad / 0.18);
    const float localConfidence = uniqueness * textureConfidence * matchConfidence;
    // Coarse confidence is a prior, not a hard ceiling. At each finer level
    // the local match is re-evaluated with more image detail and may recover.
    const float priorConfidence = usePrior != 0 ? saturate(prior.z) : 1.0;
    const float priorWeight = lerp(0.65, 1.0, priorConfidence);
    const float confidence = localConfidence * priorWeight;

    dstFlow[block] = float4(float2(displacement), confidence, bestSad);
    dstConfidence[block] = float4(uniqueness, textureConfidence,
                                  matchConfidence, priorConfidence);
}
