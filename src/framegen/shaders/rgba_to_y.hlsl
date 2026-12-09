// FrameGen pass: RGBA -> half-resolution luma in one pass.
// Each output texel averages a 2x2 source footprint. This replaces a full-res
// luma dispatch followed by a separate 2x downsample dispatch.
Texture2D<float4> texSrc : register(t0);
RWTexture2D<float> dstY  : register(u0);

cbuffer FgParams : register(b0)
{
    uint2 srcSize;
    uint2 dstSize;
    float tParam;
    float tau;
    float kOcc;
    float flowClamp;
    int   searchR;
    int   refineR;
    int   gridStep;
    float sharpen;
}

float LumaAt(uint2 p)
{
    const float3 c = texSrc.Load(int3(min(p, srcSize - 1), 0)).rgb;
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;
    const uint2 p = dt.xy * 2;
    const float y =
        LumaAt(p) +
        LumaAt(p + uint2(1, 0)) +
        LumaAt(p + uint2(0, 1)) +
        LumaAt(p + uint2(1, 1));
    dstY[dt.xy] = y * 0.25;
}
