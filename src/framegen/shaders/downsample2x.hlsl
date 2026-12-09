// FrameGen pass: 2x2 box downsample for the luma pyramid.
Texture2D<float> texSrc  : register(t0);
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

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= dstSize.x || dt.y >= dstSize.y) return;
    const uint2 p = dt.xy * 2;
    const uint2 hi = srcSize - 1;
    const float s =
        texSrc.Load(int3(min(p, hi), 0)) +
        texSrc.Load(int3(min(p + uint2(1, 0), hi), 0)) +
        texSrc.Load(int3(min(p + uint2(0, 1), hi), 0)) +
        texSrc.Load(int3(min(p + uint2(1, 1), hi), 0));
    dstY[dt.xy] = s * 0.25;
}
