// Camera translation from learned descriptors only. No raw image search.
// Shared NeuralFlowCb prefix. dstSize is the current encoder level, arrSize = b2.
cbuffer AlignCB : register(b0) {
    uint2 dstSize, srcSize, fullSize, arrSize;
    uint mode, stepPx, searchSide, unused1;
};
Texture2DArray<float4> encA : register(t0);
Texture2DArray<float4> encB : register(t1);
Texture2D<float4> stateTex : register(t2);
Texture2D<float4> rgbA : register(t3);
Texture2D<float4> rgbB : register(t4);
Texture2DArray<float4> coarseA : register(t5);
Texture2DArray<float4> coarseB : register(t6);
Texture2D<float4> nativeFlow : register(t7);
Texture2D<float4> residualFlow : register(t8);
Texture2D<float4> decision : register(t9);
SamplerState lin : register(s1);
RWTexture2D<float4> result : register(u0);
RWTexture2D<float4> other : register(u1);
RWTexture2DArray<float4> shiftedA : register(u2);
RWTexture2DArray<float4> shiftedB : register(u3);
RWBuffer<uint> argsOut : register(u4);
groupshared float2 sums[128];
void reduceVotes(uint lane,float2 v) {
    sums[lane]=v;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint stride=64;stride>0;stride>>=1) {
        if(lane<stride) sums[lane]+=sums[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
}
float4 winner(int n) {
    float4 best=float4(0,0,-100,0);
    [loop] for(int y=0;y<n;y++) [loop] for(int x=0;x<n;x++) {
        float4 v=stateTex.Load(int3(x,y,0));
        if(v.z>best.z) best=v;
    }
    return best;
}
// One group per candidate. Coarse search uses overlap-normalized correlation.
// Refine on a common interior at 16, 8 and 4 network pixels per cell.
groupshared float2 originPx;
[numthreads(128,1,1)]
void main(uint3 groupId:SV_GroupID,uint lane:SV_GroupIndex) {
    bool first=stepPx==32;
    if(lane==0) {
        originPx=0;
        [branch] if(!first) originPx=winner(stepPx==16?int(searchSide):3).xy;
    }
    GroupMemoryBarrierWithGroupSync();
    int2 dim=int2(dstSize);
    int2 base=int2(round(originPx/float(stepPx)));
    int2 delta=base+int2(groupId.xy)-(first?int(searchSide)/2:1);
    int2 margin=abs(base)+3;
    int2 lo=first?2+max(-delta,0):margin;
    int2 hi=first?dim-2-max(delta,0):dim-margin;
    bool ok=all(hi-lo>=3);
    if(first) ok=ok && all(abs(delta)*2<=dim-4);
    else ok=ok && any(originPx!=0);
    int2 span=max(hi-lo,1);
    int count=ok?span.x*span.y:0;
    float sum=0;
    [loop] for(int j=int(lane);j<count;j+=128) {
        int2 p=lo+int2(j%span.x,j/span.x);
        float4 a=encA.Load(int4(p,0,0)), b=encB.Load(int4(p+delta,0,0));
        float4 c=encA.Load(int4(p,1,0)), d=encB.Load(int4(p+delta,1,0));
        sum+=first?dot(a,b)+dot(c,d):rcp(.12+dot(a-b,a-b)+dot(c-d,c-d));
    }
    reduceVotes(lane,float2(sum,0));
    if(lane==0) {
        float2 motion=float2(delta)*float(stepPx);
        if(first && all(abs(delta)<2)) motion=0;
        result[groupId.xy]=float4(ok?motion:float2(0,0),ok?sums[0].x/max(count,1):-99,0);
    }
}
float dist8(Texture2DArray<float4> a,Texture2DArray<float4> b,float2 uv,float2 h) {
    float4 x=a.SampleLevel(lin,float3(uv-h,0),0)-b.SampleLevel(lin,float3(uv+h,0),0);
    float4 y=a.SampleLevel(lin,float3(uv-h,1),0)-b.SampleLevel(lin,float3(uv+h,1),0);
    return dot(x,x)+dot(y,y);
}
[numthreads(128,1,1)]
void acceptMotion(uint lane:SV_GroupIndex) {
    float2 g=winner(3).xy;
    float2 halfUV=g/(4.0*float2(arrSize));
    float2 votes=0;
    // Stratified central support. Ignore clamped projections.
    [loop] for(uint j=lane;j<2048;j+=128) {
        float2 uv=.12+.76*(float2(j%64,j/64)+.5)/float2(64,32);
        if(all(min(uv,1-uv)>abs(halfUV))) {
            float cost=.65*dist8(encA,encB,uv,halfUV)+.35*dist8(coarseA,coarseB,uv,halfUV);
            float zero=dist8(encA,encB,uv,0);
            votes+=float2((cost+.04<zero && cost<.56)?1:0,1);
        }
    }
    reduceVotes(lane,votes);
    float support=sums[0].x/max(sums[0].y,1.0);
    bool active=any(abs(g)>=48) && support>=.25 && sums[0].y>=1024;
    if(lane==0) result[uint2(0,0)]=float4(halfUV,active?1:0,support);
    // 5 levels x 8 possible output slice counts. Zero groups when rejected.
    if(lane>=40 && lane<48) {
        argsOut[3*lane]=active?0:(arrSize.x+7)/8;
        argsOut[3*lane+1]=(arrSize.y+7)/8;
        argsOut[3*lane+2]=lane%8+1;
    }
    if(lane<40) {
        uint2 size=max(arrSize / (1u << (lane/8)),uint2(1,1));
        argsOut[3*lane]=active?(size.x+7)/8:0;
        argsOut[3*lane+1]=(size.y+7)/8;
        argsOut[3*lane+2]=lane%8+1;
    }
}
[numthreads(8,8,1)]
void shiftInputs(uint3 id:SV_DispatchThreadID) {
    if(any(id.xy>=dstSize)) return;
    float2 h=stateTex.Load(int3(0,0,0)).xy;
    float2 uv=(id.xy+.5)/float2(dstSize);
    result[id.xy]=rgbA.SampleLevel(lin,uv-h,0);
    other[id.xy]=rgbB.SampleLevel(lin,uv+h,0);
    if(stepPx>2) {
        [unroll] for(uint k=0;k<2;k++) {
            shiftedA[uint3(id.xy,k)]=encA.SampleLevel(lin,float3(uv-h,k),0);
            shiftedB[uint3(id.xy,k)]=encB.SampleLevel(lin,float3(uv+h,k),0);
        }
    }
}
float matchError(float2 a,float2 b) {
    float4 d0=encA.SampleLevel(lin,float3(a,0),0)-encB.SampleLevel(lin,float3(b,0),0);
    float4 d1=encA.SampleLevel(lin,float3(a,1),0)-encB.SampleLevel(lin,float3(b,1),0);
    float3 delta=abs(rgbA.SampleLevel(lin,a,0).rgb-rgbB.SampleLevel(lin,b,0).rgb);
    return min(.65,dot(d0,d0)+dot(d1,d1))+2*min(.18,(delta.x+delta.y+delta.z)/3);
}
float advantage(float2 uv) {
    float2 h=decision.Load(int3(0,0,0)).xy;
    float4 invSize=rcp(float4(fullSize,fullSize));
    float4 g=uv.xyxy+residualFlow.SampleLevel(lin,uv,0)*invSize+float4(-h,h);
    float4 n=uv.xyxy+nativeFlow.SampleLevel(lin,uv,0)*invSize;
    float4 margin=.5/float4(dstSize,dstSize);
    if(any(g<margin)||any(g>1-margin)) return 0;
    if(any(n<margin)||any(n>1-margin)) return -.25;
    return matchError(g.xy,g.zw)-matchError(n.xy,n.zw);
}
float readVote(int2 p) { return stateTex.Load(int3(clamp(p,0,int2(dstSize)-1),0)).y; }
float readMask(int2 p) { return stateTex.Load(int3(clamp(p,0,int2(dstSize)-1),0)).x; }
[numthreads(8,8,1)]
void layerMask(uint3 id:SV_DispatchThreadID) {
    if(any(id.xy>=dstSize)) return;
    int2 p=int2(id.xy);
    float s=0, vote=0;
    if(mode==0) {
        float2 uv=(id.xy+.5)/float2(dstSize);
        float2 h=stateTex.Load(int3(0,0,0)).xy;
        vote=advantage(uv);
        float cg=.65*dist8(encA,encB,uv,h)+.35*dist8(coarseA,coarseB,uv,h);
        float cl=.65*dist8(encA,encB,uv,0)+.35*dist8(coarseA,coarseB,uv,0);
        s=clamp(min(cg,.56)-cl-.03,-.55,.55);
    } else if(mode==1) {
        [unroll] for(int y=-1;y<=1;y++) [unroll] for(int x=-1;x<=1;x++) s+=readMask(p+int2(x,y));
        s=s>0?1:0;
        vote=readVote(p);
    } else if(mode==2 || mode==3) {
        [unroll] for(int j=-5;j<=5;j++) {
            int2 q=clamp(p+(mode==2?int2(j,0):int2(0,j)),0,int2(dstSize)-1);
            float2 pairValue=stateTex.Load(int3(q,0)).xy;
            s+=pairValue.x;
            if(abs(j)<=4) vote+=pairValue.y;
        }
        s=mode==2?s/11:(s>3.52?1:0);
        vote/=9;
    } else {
        [unroll] for(int y=-2;y<=2;y++) [unroll] for(int x=-2;x<=2;x++) s=max(s,readMask(p+int2(x,y)));
        if(readVote(p)<=.055) s=0;
    }
    result[id.xy]=float4(s,vote,0,0);
}
