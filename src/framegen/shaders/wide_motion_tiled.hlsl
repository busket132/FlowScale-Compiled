// A/B variant of wide_motion.hlsl: same outputs, cache the first luma stencil.
// One group per 4x4 motion cells. All 64 lanes share the displacement
// between levels. R16G16B16A16_FLOAT scratch stores B-to-A source pixels.
Texture2D<float> old16 : register(t0);
Texture2D<float> new16 : register(t1);
Texture2D<float> old8  : register(t2);
Texture2D<float> new8  : register(t3);
Texture2D<float> old4  : register(t4);
Texture2D<float> new4  : register(t5);
Texture2D<float> old2  : register(t6);
Texture2D<float> new2  : register(t7);
RWTexture2D<float4> wide : register(u0);

groupshared float costs[64];
groupshared uint indices[64];
groupshared int2 motion;
// Radius 8 plus a five-texel patch: [-10,+10] in each axis.
// Both cached loads use exactly the same clamp as the baseline search.
groupshared float oldTile[21*21];
groupshared float currentPatch[25];

void MatchLevel(Texture2D<float> prevY, Texture2D<float> curY,
                float2 uv, int scale, int radius, uint lane, bool cached)
{
    uint w, h;
    prevY.GetDimensions(w,h);
    int2 hi = int2(w,h)-1;
    int2 c = int2(round(uv * float2(w,h)-0.5));
    int2 prior = motion / scale;
    int side = 2*radius+1;
    float low = 1e5;
    uint winner = 0;
    [loop] for (int k = int(lane); k < side*side; k += 64)
    {
        int2 d = int2(k%side,k/side)-radius;
        int2 p = c+prior+d;
        if (any(p<0) || any(p>hi)) continue;
        float sum = 0;
        [unroll] for (int j=-2;j<=2;++j)
        [unroll] for (int i=-2;i<=2;++i)
        {
            int2 q = int2(i,j);
            if (cached)
            {
                int2 tilePos = 10 + d + q;
                sum += abs(currentPatch[(j+2)*5+i+2] - oldTile[tilePos.y*21+tilePos.x]);
            }
            else
            sum += abs(curY.Load(int3(clamp(c+q,int2(0,0),hi),0)) -
                       prevY.Load(int3(clamp(p+q,int2(0,0),hi),0)));
        }
        float score = sum * 0.04 + 0.00003 * float(d.x*d.x + d.y*d.y);
        if (score < low) { low=score; winner=uint(k); }
    }
    costs[lane]=low;
    indices[lane]=winner;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint stride=32u;stride>0u;stride>>=1u)
    {
        if (lane < stride)
        {
            uint other=lane+stride;
            if (costs[other]<costs[lane] ||
                (costs[other]==costs[lane] && indices[other]<indices[lane]))
            {
                costs[lane]=costs[other];
                indices[lane]=indices[other];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane==0u)
    {
        int k0=int(indices[0]);
        motion=costs[0]<1e4 ? (prior+int2(k0%side,k0/side)-radius)*scale : int2(0,0);
    }
    GroupMemoryBarrierWithGroupSync();
}

void SearchWide(uint3 groupId, uint lane, bool tiled)
{
    uint w,h;
    wide.GetDimensions(w,h);
    float2 uv=(float2(groupId.xy)+0.5)/float2(w,h);
    if (lane==0u) motion=int2(0,0);
    if (tiled)
    {
        // The first level has zero prior. Fill its 21x21 cached source tile
        // cooperatively before the existing group synchronization.
        uint lw,lh;
        old16.GetDimensions(lw,lh);
        int2 hi=int2(lw,lh)-1;
        int2 c=int2(round(uv*float2(lw,lh)-0.5));
        [loop] for (uint k=lane;k<21u*21u;k+=64u)
        {
            int2 p=c+int2(k%21u,k/21u)-10;
            oldTile[k]=old16.Load(int3(clamp(p,int2(0,0),hi),0));
        }
        if (lane<25u)
        {
            int2 p=c+int2(lane%5u,lane/5u)-2;
            currentPatch[lane]=new16.Load(int3(clamp(p,int2(0,0),hi),0));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    MatchLevel(old16,new16,uv,16,8,lane,tiled);
    MatchLevel(old8,new8,uv,8,1,lane,false);
    MatchLevel(old4,new4,uv,4,1,lane,false);
    MatchLevel(old2,new2,uv,2,1,lane,false);
    if (lane==0u) wide[groupId.xy]=float4(float2(motion),1.0,0.0);
}

[numthreads(64,1,1)]
void main(uint3 groupId : SV_GroupID, uint lane : SV_GroupIndex)
{
    SearchWide(groupId,lane,true);
}
