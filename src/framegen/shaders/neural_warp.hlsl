// v31: interpolate geometry, select exactly one source per output pixel.
Texture2D<float4> prevTex   : register(t0);
Texture2D<float4> curTex    : register(t1);
Texture2D<float4> flowTex   : register(t2); // xy = f01_mid (full-res px at t=0.5), zw = f10_mid
Texture2D<float> maskTex    : register(t3); // signed visibility logit
Texture2D<float>  reticleTex: register(t4); // 256x256 temporal center reticle confidence

Texture2D<float4> camera : register(t5); // signed half motion in UV, active, support
Texture2D<float> localLayer : register(t6);
Texture2D<float4> residualFlow : register(t7);
Texture2D<float> alignedMask : register(t8);

Texture2D<float> guardTex : register(t9);
SamplerState samPoint       : register(s0);
SamplerState samLinear      : register(s1);
RWTexture2D<float4> dstOut  : register(u0);

cbuffer NeuralWarpCb : register(b0)
{
    uint2 dstSize;
    float tParam;
    uint  debugView;
};

float SampleReticle(int2 px, uint2 fullSz)
{
    const int2 extent = min(int2(fullSz), int2(256, 256));
    const int2 origin = (int2(fullSz) - extent) / 2;
    const int2 rp = px - origin;
    if (rp.x < 0 || rp.y < 0 || any(rp >= extent)) return 0.0;
    return reticleTex.Load(int3(rp, 0));
}

float SampleReticleUv(float2 uv, uint2 fullSz)
{
    const float2 px = uv * float2(fullSz) - 0.5;
    const int2 p0 = int2(floor(px));
    const int2 extent = min(int2(fullSz), int2(256, 256));
    const int2 origin = (int2(fullSz) - extent) / 2;
    const int2 rp = p0 - origin;
    if (rp.x < -1 || rp.y < -1 || any(rp >= extent)) return 0.0;
    // Check 2x2 bilinear footprint so background never grabs a ghost copy of the crosshair
    float r = 0.0;
    [unroll] for (int dy = 0; dy <= 1; ++dy)
    {
        [unroll] for (int dx = 0; dx <= 1; ++dx)
        {
            int2 q = rp + int2(dx, dy);
            if (q.x >= 0 && q.y >= 0 && all(q < extent))
                r = max(r, reticleTex.Load(int3(q, 0)));
        }
    }
    return r;
}

float peak3(float3 v) { return max(abs(v.x),max(abs(v.y),abs(v.z))); }
float spread3(float3 v) { return max(v.x,max(v.y,v.z))-min(v.x,min(v.y,v.z)); }
// Dense connected panels retain their interior. On the outside fringe
// require stable RGB or a consistent chromatic stroke across both captures.
bool protectedAt(float2 uv)
{
    float2 extent=16.0*float2((dstSize+15u)/16u);
    float v=guardTex.SampleLevel(samLinear,uv*float2(dstSize)/extent,0);
    if(v>.75) return true;
    if(v<=.25) return false;
    int2 p=clamp(int2(uv*float2(dstSize)),0,int2(dstSize)-1);
    float3 a=prevTex.Load(int3(p,0)).rgb;
    float3 b=curTex.Load(int3(p,0)).rgb;
    if(peak3(a-b)<28.0/255) return true;
    float3 ca=a-(a.x+a.y+a.z)/3, cb=b-(b.x+b.y+b.z)/3;
    return min(spread3(a),spread3(b))>32.0/255 &&
        peak3(ca-cb)<.55*max(peak3(ca),peak3(cb))+12.0/255;
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;

    if (tParam <= 0.001)
    {
        dstOut[dt.xy] = prevTex.Load(int3(dt.xy, 0));
        return;
    }
    if (tParam >= 0.999)
    {
        dstOut[dt.xy] = curTex.Load(int3(dt.xy, 0));
        return;
    }

    const int2 ip = int2(dt.xy);
    const float2 uv = (float2(dt.xy) + 0.5) / float2(dstSize);
    const float2 texel = 1.0 / float2(dstSize);

    const bool nearA = tParam < 0.5;
    const bool guarded = debugView==0 || debugView==7;
    [branch] if(guarded)
    {
        bool fixedPixel=protectedAt(uv);
        if(debugView==7) {
            dstOut[dt.xy]=fixedPixel?float4(1,1,1,1):float4(0,0,0,1);
            return;
        }
        if(fixedPixel) {
            dstOut[dt.xy]=nearA?prevTex.Load(int3(ip,0)):curTex.Load(int3(ip,0));
            return;
        }
    }
    // Each hypothesis has its own midpoint coordinate. Never interpolate
    // motion across the discrete local/camera boundary.
    const float4 cam = camera.Load(int3(0,0,0));
    const bool active = cam.z > .5 && debugView != 6;
    float2 advUv = uv;
    float4 flMid = flowTex.SampleLevel(samLinear, uv, 0);
    if (abs(tParam - 0.5) > 0.01)
    {
        advUv = saturate(uv + (flMid.zw - flMid.xy) * ((0.5 - tParam) * texel));
        flMid = flowTex.SampleLevel(samLinear, advUv, 0);
    }
    bool background = false;
    [branch] if (active)
    {
        background = localLayer.SampleLevel(samLinear,advUv,0) < .5;
        if (background)
        {
            float4 restore = float4(-cam.xy,cam.xy)*float4(dstSize,dstSize);
            advUv=uv;
            flMid=residualFlow.SampleLevel(samLinear,uv,0)+restore;
            if (abs(tParam - 0.5) > 0.01)
            {
                advUv=saturate(uv+(flMid.zw-flMid.xy)*((.5-tParam)*texel));
                flMid=residualFlow.SampleLevel(samLinear,advUv,0)+restore;
            }
        }
    }
    if (debugView==5)
    {
        dstOut[dt.xy]=!active?float4(0,0,0,1):(background?float4(0,1,0,1):float4(1,0,1,1));
        return;
    }
    const float center = SampleReticle(ip, dstSize);
    [branch] if ((debugView == 0 || debugView == 6 || debugView == 8) && center > 0.50)
    {
        dstOut[dt.xy] = nearA ? prevTex.Load(int3(ip,0)) : curTex.Load(int3(ip,0));
        return;
    }
    const float2 uvA = uv + flMid.xy * (2.0 * tParam) * texel;
    const float2 uvB = uv + flMid.zw * (2.0 * (1.0 - tParam)) * texel;
    const float2 margin = 0.5 * texel;
    const bool validA = all(uvA >= margin) && all(uvA <= 1.0 - margin);
    const bool validB = all(uvB >= margin) && all(uvB <= 1.0 - margin);
    bool useA = maskTex.SampleLevel(samLinear, advUv, 0) >= 0.0;
    [branch] if (background)
    {
        useA = alignedMask.SampleLevel(samLinear,advUv,0)>=0;
        // Reject a background lookup that would duplicate local geometry.
        if (validA && validB && debugView!=3)
        {
            bool localA=localLayer.SampleLevel(samLinear,uvA,0)>=.5;
            bool localB=localLayer.SampleLevel(samLinear,uvB,0)>=.5;
            if(localA!=localB) useA=localB;
        }
    }
    [branch] if (debugView > 0 && debugView < 5)
    {
        if (debugView == 1) dstOut[dt.xy] = prevTex.SampleLevel(samLinear, uvA, 0);
        else if (debugView == 2) dstOut[dt.xy] = curTex.SampleLevel(samLinear, uvB, 0);
        else if (debugView == 3) dstOut[dt.xy] = useA ? float4(1,1,1,1) : float4(0,0,0,1);
        else if (!validA && !validB) dstOut[dt.xy] = curTex.Load(int3(ip,0));
        else if (validA && (useA || !validB)) dstOut[dt.xy] = prevTex.SampleLevel(samLinear, uvA, 0);
        else dstOut[dt.xy] = curTex.SampleLevel(samLinear, uvB, 0);
        return;
    }
    if (validA != validB)
    {
        useA=validA;
        // A single valid projection can still land inside the source HUD.
        // Keep the same endpoint, but never transport the widget to the edge.
        float2 onlyUv=useA?uvA:uvB;
        [branch] if(guarded && (protectedAt(onlyUv) || SampleReticleUv(onlyUv,dstSize)>.45)) {
            dstOut[dt.xy]=useA?prevTex.Load(int3(ip,0)):curTex.Load(int3(ip,0));
            return;
        }
    }
    else if (!validA)
    {
        dstOut[dt.xy] = nearA ? prevTex.Load(int3(ip,0)) : curTex.Load(int3(ip,0));
        return;
    }
    else
    {
        bool hitA = SampleReticleUv(uvA, dstSize) > 0.45;
        bool hitB = SampleReticleUv(uvB, dstSize) > 0.45;
        [branch] if(guarded && !hitA && !hitB) {
            hitA=protectedAt(uvA);
            hitB=protectedAt(uvB);
        }
        if (hitA != hitB) useA = hitB;
        else if (guarded && hitA && hitB) {
            dstOut[dt.xy]=nearA?prevTex.Load(int3(ip,0)):curTex.Load(int3(ip,0));
            return;
        }
    }

    // No point-snap contest. Avoid reading both endpoint colors in the interior.
    float3 col;
    [branch] if (useA) col = prevTex.SampleLevel(samLinear, uvA, 0).rgb;
    else col = curTex.SampleLevel(samLinear, uvB, 0).rgb;
    // Keep peripheral static UI only with stable color AND local contrast.
    [branch] if (any(abs(uv - 0.5) > float2(0.31, 0.34)))
    {
        float3 a0 = prevTex.Load(int3(ip,0)).rgb;
        float3 b0 = curTex.Load(int3(ip,0)).rgb;
        [branch] if (all(abs(a0-b0) < 0.038) && any(abs(col-b0) > 0.09))
        {
            int2 qx = min(ip + int2(1,0), int2(dstSize)-1);
            int2 qy = min(ip + int2(0,1), int2(dstSize)-1);
            float3 ea = a0 - 0.5*(prevTex.Load(int3(qx,0)).rgb + prevTex.Load(int3(qy,0)).rgb);
            float3 eb = b0 - 0.5*(curTex.Load(int3(qx,0)).rgb + curTex.Load(int3(qy,0)).rgb);
            if (any(abs(ea)>0.035) && all(abs(ea-eb)<0.04)) col = nearA ? a0 : b0;
        }
    }
    dstOut[dt.xy] = float4(col, 1.0);
}
