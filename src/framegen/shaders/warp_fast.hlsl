// Shared grid for all phases. No per-pixel affine fit, neighbour search or exp.
Texture2D<float4> previous : register(t0);
Texture2D<float4> current : register(t1);
Texture2D<float4> motionGrid : register(t2);
SamplerState linearClamp : register(s1);
RWTexture2D<float4> outputImage : register(u0);
RWTexture2D<float4> masks : register(u1);
RWTexture2D<float4> metrics : register(u2);
cbuffer Parameters : register(b0)
{
    uint2 sourceSize, outputSize;
    float t, tau, occ, maxFlow;
    int bidirectional, refinement, gridStep;
    float suppression;
    uint diagnostics;
    uint3 padding;
}

float Difference(float3 a, float3 b)
{
    return dot(abs(a-b), float3(0.25,0.625,0.125));
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= outputSize)) return;
    uint2 p = id.xy;
    float3 b = current.Load(int3(p,0)).rgb;
    if (t >= 1.0) { outputImage[p] = float4(b,1); return; }
    float3 a = previous.Load(int3(p,0)).rgb;
    float2 texel = 1.0/float2(sourceSize);
    float2 uv = (float2(p)+0.5)*texel;
    float4 field = motionGrid.SampleLevel(linearClamp,uv,0);
    float2 delta = field.xy / max(field.z,0.001) * texel;
    float2 anchor = uv-(1.0-t)*delta;
    // The grid is anchored in B even for one-direction estimation.
    {
        field = motionGrid.SampleLevel(linearClamp,anchor,0);
        delta = field.xy / max(field.z,0.001) * texel;
    }
    float2 pa = uv+t*delta;
    float2 pb = uv-(1.0-t)*delta;
    float change = Difference(a,b);
    bool valid = field.z >= 0.06 && all(min(pa,pb)>=0.0) && all(max(pa,pb)<=1.0);
    float3 result = lerp(a,b,t);
    float weight = 0.0, photo = 0.0;
    bool canWarp = valid && dot(field.xy,field.xy) > 0.0001;
    float3 wa = a, wb = b;
    if (canWarp)
    {
        wa = previous.SampleLevel(linearClamp,pa,0).rgb;
        wb = current.SampleLevel(linearClamp,pb,0).rgb;
    }
    float error = Difference(wa,wb);
    bool rescued = false;
    // At a motion boundary the filtered estimate can be missing entirely.
    [branch] if (error > 0.065 && change > 0.035)
    {
        uint gw, gh;
        motionGrid.GetDimensions(gw,gh);
        int2 size = int2(gw,gh);
        int2 cell = clamp(int2(saturate(anchor)*float2(gw,gh)),int2(0,0),size-1);
        int attempts = canWarp ? 1 : 3;
        [loop] for (int i = 0; i < attempts; ++i)
        {
            int2 q = cell;
            if (i > 0)
            {
                float2 side = frac(uv*float2(gw,gh))-0.5;
                q = int2(uv*float2(gw,gh)) + (i == 1 ?
                    int2(side.x < 0 ? -1 : 1,0) : int2(0,side.y < 0 ? -1 : 1));
            }
            if (any(q < 0) || any(q >= size)) continue;
            float4 candidate = motionGrid.Load(int3(q,0));
            if (candidate.z <= 0.45 || candidate.w < 0.65*candidate.z) continue;
            float2 offset = candidate.xy / candidate.z * texel;
            float2 ca = uv + t*offset;
            float2 cb = uv - (1.0-t)*offset;
            if (any(min(ca,cb) < 0.0) || any(max(ca,cb) > 1.0)) continue;
            float3 altA = previous.SampleLevel(linearClamp,ca,0).rgb;
            float3 altB = current.SampleLevel(linearClamp,cb,0).rgb;
            float altError = Difference(altA,altB);
            if (altError + 0.025 >= min(error,change)) continue;
            if (!canWarp && (altError > 0.035 || altError > 0.35*change)) continue;
            field = candidate;
            wa = altA;
            wb = altB;
            error = altError;
            rescued = !canWarp;
        }
    }
    if (canWarp || rescued)
    {
        photo = 1.0-smoothstep(0.055,lerp(0.30,0.14,suppression),error);
        // A moving edge may pass through a pixel with equal endpoint
        // colours. Preserve that trajectory unless warping increases error.
        float improvement = 1.0-smoothstep(0.06,0.22,error-change);
        weight = smoothstep(0.06,0.40,field.z)*photo*improvement;
        if (bidirectional != 0)
            weight *= lerp(0.35,1.0,smoothstep(0.1,0.8,field.w/max(field.z,0.001)));
        if (rescued) weight *= 0.75;
        result = lerp(result,lerp(wa,wb,t),weight);
    }
    // Keep stationary, saturated glyphs when the warp replaces them with
    // a different colour. Avoid locking monochrome repeating scenery.
    float chroma = max(a.r,max(a.g,a.b)) - min(a.r,min(a.g,a.b));
    bool protect = chroma > 0.24 && change < 0.025 && Difference(result,a) > 0.06;
    [branch] if (protect)
    {
        int2 hi = int2(sourceSize)-1;
        int2 x = min(int2(p)+int2(2,0),hi);
        int2 y = min(int2(p)+int2(0,2),hi);
        float3 ax = previous.Load(int3(x,0)).rgb;
        float3 ay = previous.Load(int3(y,0)).rgb;
        protect = (Difference(a,ax) > 0.07 && Difference(ax,current.Load(int3(x,0)).rgb) < 0.045) ||
                  (Difference(a,ay) > 0.07 && Difference(ay,current.Load(int3(y,0)).rgb) < 0.045);
    }
    if (protect)
    {
        result = lerp(a,b,t);
        weight = 0.0;
    }
    outputImage[p] = float4(result,1.0);
    if (diagnostics != 0)
    {
        uint reason = weight >= 0.999 ? 0u : (weight > 0.0 ? 14u : (valid ? 17u : 16u));
        if (protect) reason = 18u;
        else if (rescued && weight > 0.0) reason = 19u;
        masks[p] = float4(valid ? 1.0 : 0.0,field.w >= 0.5*field.z && valid ? 1.0 : 0.0,
                          weight >= 0.999 ? 1.0 : 0.0,float(reason)/255.0);
        metrics[p] = float4(field.z,field.w/max(field.z,0.001),photo,weight);
    }
}
