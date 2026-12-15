// One thread per flow cell, once per source pair. Re-score seeds from
// adjacent cells against a wider target patch instead of copying their motion.
Texture2D<float4> forwardField : register(t0);
Texture2D<float4> reverseField : register(t1);
Texture2D<float> oldY : register(t2);
Texture2D<float> newY : register(t3);
Texture2D<float4> wideField : register(t4);
Texture2D<float4> historyGrid : register(t5);
Texture2D<float4> oldHud : register(t6);
SamplerState linearClamp : register(s1);
RWTexture2D<float4> prepared : register(u0);
RWTexture2D<float4> newHud : register(u1);

cbuffer Parameters : register(b0)
{
    uint2 sourceSize, gridSize;
    float historyScale, tau, occ, maxFlow;
    int bidirectional, refinement, gridStep;
    float suppression;
    uint4 flags;
}

float PatchError(float2 uv, float2 stepUV, float2 delta, float currentPatch[9])
{
    float sum = 0.0;
    [unroll] for (int j = -1; j <= 1; ++j)
    [unroll] for (int i = -1; i <= 1; ++i)
    {
        float2 p = uv + float2(i,j) * stepUV;
        sum += abs(currentPatch[(j+1)*3+i+1] -
                   oldY.SampleLevel(linearClamp,p+delta,0));
    }
    return sum / 9.0;
}

// Ternary Census: ignore near-flat samples and compare the sign of
// each contrast against the centre rather than absolute luminance.
int CensusMismatch(float2 uv, float2 stepUV, float2 delta, float currentPatch[9])
{
    const float2 anchor = uv + delta;
    const float centre = oldY.SampleLevel(linearClamp,anchor,0);
    int mismatch = 0;
    [unroll] for (int j = -1; j <= 1; ++j)
    [unroll] for (int i = -1; i <= 1; ++i)
    {
        if (i == 0 && j == 0) continue;
        float contrast = currentPatch[(j+1)*3+i+1] - currentPatch[4];
        float corresponding = oldY.SampleLevel(linearClamp,anchor+float2(i,j)*stepUV,0) - centre;
        if (abs(contrast) >= 0.02 && corresponding * sign(contrast) < 0.01)
            ++mismatch;
    }
    return mismatch;
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gridSize)) return;
    float2 uv = (float2(id.xy)+0.5)/float2(gridSize);
    const float2 stepUV = 0.30 * float(gridStep) / float2(sourceSize);
    float currentPatch[9];
    [unroll] for (int j = -1; j <= 1; ++j)
    [unroll] for (int i = -1; i <= 1; ++i)
    {
        float2 p = uv + float2(i,j) * stepUV;
        currentPatch[(j+1)*3+i+1] = newY.SampleLevel(linearClamp,p,0);
    }
    float staticSum = 0.0;
    int stableSamples = 0;
    int changedSamples = 0;
    float stableMin = 1.0, stableMax = 0.0;
    [unroll] for (int j = -1; j <= 1; ++j)
    [unroll] for (int i = -1; i <= 1; ++i)
    {
        float2 p = uv + float2(i,j) * stepUV;
        float value = currentPatch[(j+1)*3+i+1];
        float residual = abs(value - oldY.SampleLevel(linearClamp,p,0));
        staticSum += residual;
        if (bidirectional != 0 && residual < 0.035)
        {
            ++stableSamples;
            stableMin = min(stableMin,value);
            stableMax = max(stableMax,value);
        }
        changedSamples += residual > 0.075 ? 1 : 0;
    }
    float still = staticSum / 9.0;
    float best = still;
    float2 motion = 0.0;
    float support = 0.0;
    float agreement = 1.0;
    const float tieMargin = 0.006;
    float runnerScore = 10000.0;
    float2 runnerMotion = 0.0;
    float runnerSupport = 0.0;
    float runnerAgreement = 0.0;
    bool winnerFromHistory = false;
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
            float error = PatchError(uv,stepUV,delta,currentPatch);
            // Only Balanced considers a runner-up. The error is a lower
            // bound on the final score, so distant candidates can still exit.
            float scoreLimit = best + ((bidirectional != 0 && i < 10) ? tieMargin : 0.0);
            if (error >= scoreLimit) continue;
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
            if (score >= scoreLimit) continue;
            float candidateSupport = (1.0-smoothstep(0.035,0.16,error)) *
                                     smoothstep(0.0,0.25,(still-score)/max(still,0.02)) *
                                     lerp(0.45,1.0,fb);
            if (score < best)
            {
                if (bidirectional != 0 && support > 0.0 &&
                    dot(seed.xy-motion,seed.xy-motion) >= 4.0)
                {
                    runnerScore = best;
                    runnerMotion = motion;
                    runnerSupport = support;
                    runnerAgreement = agreement;
                }
                best = score;
                motion = seed.xy;
                agreement = fb;
                support = candidateSupport;
                winnerFromHistory = i == 10;
            }
            else if (bidirectional != 0 && candidateSupport > 0.0 &&
                     score < runnerScore && dot(seed.xy-motion,seed.xy-motion) >= 4.0)
            {
                runnerScore = score;
                runnerMotion = seed.xy;
                runnerSupport = candidateSupport;
                runnerAgreement = fb;
            }
        }
        // Resolve only actual ambiguity between well-supported, distinct
        // spatial candidates. History keeps its stricter existing checks.
        [branch] if (bidirectional != 0 && !winnerFromHistory && runnerScore-best < tieMargin &&
                     support > 0.15 && runnerSupport > 0.15 &&
                     agreement >= 0.60 && runnerAgreement >= 0.60 &&
                     dot(runnerMotion-motion,runnerMotion-motion) >= 4.0)
        {
            int edges = 0;
            [unroll] for (int k = 0; k < 9; ++k)
                edges += abs(currentPatch[k]-currentPatch[4]) >= 0.02 ? 1 : 0;
            [branch] if (edges >= 3)
            {
                float2 texel = 1.0 / float2(sourceSize);
                int primary = CensusMismatch(uv,stepUV,motion*texel,currentPatch);
                int competing = CensusMismatch(uv,stepUV,runnerMotion*texel,currentPatch);
                if (competing + 2 <= primary && competing * 2 <= edges)
                {
                    motion = runnerMotion;
                    support = runnerSupport;
                    agreement = runnerAgreement;
                }
                else if (abs(primary-competing) <= 1)
                    support *= 0.85;
            }
        }
    }
    // Premultiplication lets the hardware filter vectors without giving
    // rejected seeds displacement weight. Static areas anchor the zero field.
    if (support <= 0.0) motion = 0.0;
    float weight = support > 0.0 ? support : (still <= 0.008 ? 1.0 : 0.0);
    prepared[id.xy] = float4(motion*weight,weight,agreement*weight);
    float hud = 0.0;
    if (bidirectional != 0 && still < 0.20)
    {
        // Use the same cell in screen space, independent of the scene flow.
        float priorHud = historyScale > 0.0 ? oldHud.Load(int3(id.xy,0)).x : 0.0;
        bool mixedMotion = stableSamples >= 2 && changedSamples >= 2 &&
                           stableMax-stableMin > 0.12 && dot(motion,motion) >= 4.0 &&
                           agreement >= 0.60 && support > 0.20;
        hud = saturate(priorHud + (mixedMotion ? 0.28 : -0.10));
    }
    newHud[id.xy] = float4(hud,0,0,0);
}
