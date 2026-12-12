// One thread per flow cell, once per source pair. Re-score seeds from
// adjacent cells against a wider target patch instead of copying their motion.
Texture2D<float4> forwardField : register(t0);
Texture2D<float4> reverseField : register(t1);
Texture2D<float> oldY : register(t2);
Texture2D<float> newY : register(t3);
Texture2D<float4> wideField : register(t4);
Texture2D<float4> historyGrid : register(t5);
SamplerState linearClamp : register(s1);
RWTexture2D<float4> prepared : register(u0);

cbuffer Parameters : register(b0)
{
    uint2 sourceSize, gridSize;
    float historyScale, tau, occ, maxFlow;
    int bidirectional, refinement, gridStep;
    float suppression;
    uint4 flags;
}

float PatchError(float2 uv, float2 delta)
{
    float2 stepUV = 0.30 * float(gridStep) / float2(sourceSize);
    float sum = 0.0;
    [unroll] for (int j = -1; j <= 1; ++j)
    [unroll] for (int i = -1; i <= 1; ++i)
    {
        float2 p = uv + float2(i,j) * stepUV;
        sum += abs(newY.SampleLevel(linearClamp,p,0) -
                   oldY.SampleLevel(linearClamp,p+delta,0));
    }
    return sum / 9.0;
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gridSize)) return;
    float2 uv = (float2(id.xy)+0.5)/float2(gridSize);
    float still = PatchError(uv, float2(0,0));
    float best = still;
    float2 motion = 0.0;
    float support = 0.0;
    float agreement = 1.0;
    if (still > 0.002)
    {
        [loop] for (int i = 0; i < 11; ++i)
        {
            int2 cell = int2(id.xy) + int2(i%3-1,i/3-1);
            float4 seed;
            if (i == 10)
            {
                // Transport B->A to A, then validate the older A->previous
                // displacement against this pair. Prefer fresh matches on ties.
                if (historyScale <= 0.0 || support > 0.90) break;
                float2 anchor = uv + motion / float2(sourceSize);
                float4 prior = historyGrid.SampleLevel(linearClamp,anchor,0);
                if (prior.z < 0.65 || prior.w < 0.75 * prior.z) continue;
                seed = float4(prior.xy * (historyScale / prior.z), prior.z, 0);
            }
            else if (i == 9)
                seed = wideField.SampleLevel(linearClamp,uv,0);
            else
            {
                if (any(cell < 0) || any(cell >= int2(gridSize))) continue;
                seed = forwardField.Load(int3(cell,0));
            }
            if (!all(isfinite(seed)) || seed.w > 1.0 || length(seed.xy) > maxFlow) continue;
            float2 delta = seed.xy / float2(sourceSize);
            float2 pos = uv + delta;
            if (any(pos < 0.0) || any(pos > 1.0)) continue;
            float error = PatchError(uv,delta);
            float fb = 1.0;
            if (bidirectional != 0)
            {
                float4 back = reverseField.SampleLevel(linearClamp,pos,0);
                float limit = max(3.0,0.22*length(seed.xy));
                fb = 1.0 - smoothstep(limit, 2.5*limit, length(seed.xy+back.xy));
            }
            if (i == 10 && (error > 0.04 || fb < 0.65 || error > 0.6 * still)) continue;
            float score = error + 0.008*(1.0-fb) + 0.003*(1.0-saturate(seed.z))
                                + ((i == 4 || i == 9) ? 0.0 : 0.0015);
            if (i == 10) score += 0.003;
            if (score < best)
            {
                best = score;
                motion = seed.xy;
                agreement = fb;
                support = (1.0-smoothstep(0.035,0.16,error)) *
                          smoothstep(0.0,0.25,(still-score)/max(still,0.02)) *
                          lerp(0.45,1.0,fb);
            }
        }
    }
    // Premultiplication lets the hardware filter vectors without giving
    // rejected seeds displacement weight. Static areas anchor the zero field.
    if (support <= 0.0) motion = 0.0;
    float weight = support > 0.0 ? support : (still <= 0.008 ? 1.0 : 0.0);
    prepared[id.xy] = float4(motion*weight,weight,agreement*weight);
}
