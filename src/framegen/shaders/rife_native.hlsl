// Fields are intermediate-to-A, intermediate-to-B, and the weight of A.
// Each displacement is in half-resolution pixels. Render from native RGB.
Texture2D<float4> oldRGB : register(t0);
Texture2D<float4> newRGB : register(t1);
Texture2D<float4> flow : register(t2);
Texture2D<float> mask : register(t3);
Texture2D<float4> incumbent : register(t4);
SamplerState linearClamp : register(s1);
RWTexture2D<float4> outputImage : register(u0);

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h, fw, fh;
    outputImage.GetDimensions(w,h);
    if (any(id.xy>=uint2(w,h))) return;
    flow.GetDimensions(fw,fh);
    const float2 pixel = float2(id.xy)+0.5;
    const float2 uv = pixel/float2(w,h);
    const float2 at = pixel*(0.5/float2(fw,fh));
    float4 d = flow.SampleLevel(linearClamp,at,0);
    float m = mask.SampleLevel(linearClamp,at,0);
    if (m < 0.0)
    {
        outputImage[id.xy] = float4((m < -1.5 ? oldRGB.Load(int3(id.xy,0)).rgb :
                                                           newRGB.Load(int3(id.xy,0)).rgb),1.0);
        return;
    }
    const float2 scale=2.0/float2(w,h);
    float3 a = oldRGB.SampleLevel(linearClamp,uv+d.xy*scale,0).rgb;
    float3 b = newRGB.SampleLevel(linearClamp,uv+d.zw*scale,0).rgb;
    if (m >= 1.5)
    {
        outputImage[id.xy]=float4(lerp(b,a,saturate(m-2.0)),1.0);
        return;
    }
    const float3 a0=oldRGB.Load(int3(id.xy,0)).rgb;
    const float3 b0=newRGB.Load(int3(id.xy,0)).rgb;
    const float3 delta=abs(a0-b0);
    const float onset=smoothstep(.004,.035,max(delta.r,max(delta.g,delta.b)));
    const float unaligned=dot(delta,float3(1./3.,1./3.,1./3.));
    const float photo=dot(abs(a-b),float3(1./3.,1./3.,1./3.));
    const float confidence=1.0-smoothstep(.06,.22,photo);
    const float corroboration=smoothstep(-.015,.075,unaligned-photo);
    // Keep the existing renderer when the learned trajectories have weak
    // endpoint evidence. HUD is not identified by a rectangle or a color.
    const float strength=onset*confidence*(.4+.6*corroboration);
    const float3 base=incumbent.Load(int3(id.xy,0)).rgb;
    outputImage[id.xy]=float4(lerp(base,lerp(b,a,saturate(m)),strength),1.0);
}
