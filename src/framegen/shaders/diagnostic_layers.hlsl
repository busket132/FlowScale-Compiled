// Runs only at stop-time export. Reads the actual prepared primary and
// tests a separate candidate without touching the live interpolation path.
Texture2D<float4> forwardField : register(t0);
Texture2D<float4> reverseField : register(t1);
Texture2D<float> oldY : register(t2);
Texture2D<float> newY : register(t3);
Texture2D<float4> wideField : register(t4);
Texture2D<float4> primaryGrid : register(t5);
SamplerState linearClamp : register(s1);
RWTexture2D<float4> candidates : register(u0);

cbuffer Parameters : register(b0)
{
    uint2 sourceSize, gridSize;
    float historyScale, tau, occ, maxFlow;
    int bidirectional, refinement, gridStep;
    float suppression;
    uint4 flags;
}

// Look for a distinct motion explaining a different part of this cell.
// A mean-SAD runner-up may lose at the majority of taps and still be the
// right answer on one side of an edge. Require both layers to win a
// connected pair of taps. Bits are row-major in a 3x3 neighbourhood.
bool HasPair(uint mask)
{
    return ((mask & (mask >> 1) & 0xDBu) | (mask & (mask >> 3))) != 0u;
}

float3 FindComplement(int2 cell, float2 uv, float2 primary)
{
    float2 texel = 1.0 / float2(sourceSize);
    // A minority surface can pass between adjacent central patches.
    float2 spacing = 0.5 / float2(gridSize);
    float2 margin = spacing + 0.5 * texel;
    float patch[9];
    float2 anchor = uv + primary * texel;
    if (any(uv < margin) || any(uv > 1.0-margin) || any(anchor < margin) || any(anchor > 1.0-margin)) return 0.0;
    float base[9];
    uint matched = 0u, unmatched = 0u;
    [unroll] for (int k = 0; k < 9; ++k)
    {
        float2 tap = float2(k%3-1,k/3-1)*spacing;
        patch[k] = newY.SampleLevel(linearClamp,uv+tap,0);
        float e = abs(patch[k]-oldY.SampleLevel(linearClamp,anchor+tap,0));
        base[k] = e;
        if (e < 0.045) matched |= 1u << k;
        if (e > 0.010) unmatched |= 1u << k;
    }
    if (!HasPair(matched) || !HasPair(unmatched)) return 0.0;
    float2 chosen = 0.0;
    float bestGain = 0.0;
    [loop] for (int i = 0; i < 20; ++i)
    {
        float2 v = 0.0;
        if (i < 18)
        {
            int2 q = cell + int2(i%3-1,(i%9)/3-1);
            if (any(q < 0) || any(q >= int2(gridSize))) continue;
            float4 seed = i < 9 ? forwardField.Load(int3(q,0)) : reverseField.Load(int3(q,0));
            if (!all(isfinite(seed)) || seed.w > 1.0) continue;
            v = i < 9 ? seed.xy : -seed.xy;
        }
        else if (i == 18) v = wideField.SampleLevel(linearClamp,uv,0).xy;
        // Last candidate is a stationary layer, not a phase-dependent fallback.
        if (!all(isfinite(v)) || dot(v,v) > maxFlow*maxFlow ||
            dot(v-primary,v-primary) < 16.0) continue;
        float2 origin = uv + v * texel;
        if (any(origin < margin) || any(origin > 1.0-margin)) continue;
        uint wins = 0u, keep = 0u;
        float gain = 0.0;
        [unroll] for (int k = 0; k < 9; ++k)
        {
            float2 tap = float2(k%3-1,k/3-1)*spacing;
            float e = abs(patch[k]-oldY.SampleLevel(linearClamp,origin+tap,0));
            if (e < 0.045 && e+0.010 < base[k])
            {
                wins |= 1u << k;
                gain += min(0.10,base[k]-e);
            }
            if (base[k] < 0.045 && base[k]+0.010 < e) keep |= 1u << k;
        }
        if (!HasPair(wins) || !HasPair(keep)) continue;
        float fb = 1.0;
        if (dot(v,v) >= 1.0)
        {
            float2 reverse = reverseField.SampleLevel(linearClamp,origin,0).xy;
            float limit = max(3.0,0.22*length(v));
            fb = 1.0 - smoothstep(limit, 2.5*limit, length(v+reverse));
        }
        float score = gain * lerp(0.45,1.0,fb);
        if (score > bestGain)
        {
            bestGain = score;
            chosen = v;
        }
    }
    return float3(chosen,smoothstep(0.03,0.18,bestGain));
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gridSize)) return;
    float2 uv = (float2(id.xy)+0.5) / float2(gridSize);
    float4 cell = primaryGrid.Load(int3(id.xy,0));
    candidates[id.xy] = 0.0;
    if (bidirectional == 0 || !all(isfinite(cell)) || cell.z < 0.06) return;
    float2 primary = cell.xy / cell.z;
    candidates[id.xy] = float4(FindComplement(int2(id.xy),uv,primary),0);
}
