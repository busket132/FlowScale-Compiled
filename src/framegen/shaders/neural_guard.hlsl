// Fixed screen coordinates, sampled once per real pair. Each group covers
// 16x16 output pixels. No hardcoded positions for individual HUD widgets.
cbuffer GuardCB : register(b0) { uint2 sizePx; uint2 tiles; };
Texture2D<float4> imageA : register(t0);
Texture2D<float4> imageB : register(t1);
Texture2D<float> evidence : register(t2);
RWTexture2D<float> outputTex : register(u0);
groupshared uint score[64];
float peak(float3 v) { return max(abs(v.x),max(abs(v.y),abs(v.z))); }
float spread(float3 v) { return max(v.x,max(v.y,v.z))-min(v.x,min(v.y,v.z)); }
bool sameEdge(float3 a,float3 b) {
    return min(peak(a),peak(b))>16 && peak(a-b)<.42*max(peak(a),peak(b))+5;
}
bool peripheral(uint2 t) {
    return any(abs((float2(t)+.5)*16/float2(sizePx)-.5)>float2(.27,.30));
}
[numthreads(8,8,1)]
void main(uint3 groupId:SV_GroupID,uint3 id:SV_DispatchThreadID,uint lane:SV_GroupIndex) {
    score[lane]=0;
    [branch] if(peripheral(groupId.xy)) {
    int2 p=int2(id.xy*2+1);
    float3 a=imageA.Load(int3(p,0)).rgb*255;
    float3 b=imageB.Load(int3(p,0)).rgb*255;
    bool edge=sameEdge(a-imageA.Load(int3(p-int2(0,1),0)).rgb*255,b-imageB.Load(int3(p-int2(0,1),0)).rgb*255)
           || sameEdge(a-imageA.Load(int3(p-int2(1,0),0)).rgb*255,b-imageB.Load(int3(p-int2(1,0),0)).rgb*255);
    float3 d=a-b;
    bool chroma=min(spread(a),spread(b))>45 && peak(d-(d.x+d.y+d.z)/3)<32;
    score[lane]=edge && all(uint2(p)<sizePx) ? (chroma?2:(peak(d)<24?1:0)):0;
    // Low byte contains up to 128 edge votes. High byte counts stable samples.
    if(all(uint2(p)<sizePx) && (peak(d)<36 || chroma)) score[lane]+=256;
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint s=32;s>0;s>>=1) {
        if(lane<s) score[lane]+=score[lane+s];
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0) outputTex[groupId.xy]=float(score[0]&255u)+(score[0]>=4096u ? .5 : 0);
}
[numthreads(8,8,1)]
void clean(uint3 id:SV_DispatchThreadID) {
    if(any(id.xy>=tiles)) return;
    int2 p=int2(id.xy);
    float v=evidence.Load(int3(p,0));
    int n=0;
    [unroll] for(int j=-1;j<=1;j++) [unroll] for(int i=-1;i<=1;i++)
        n+=evidence.Load(int3(p+int2(i,j),0))>=3?1:0;
    outputTex[id.xy]=((v>=3 && (n>=2 || v>=10))?1.0:0.0)+frac(v)*.5;
}
bool enclosedSide(int2 p,int2 dir) {
    int2 side=dir.yx;
    [loop] for(int i=1;i<=15;i++) {
        int2 t=p+i*dir;
        if(max(evidence.Load(int3(t,0)),max(evidence.Load(int3(t-side,0)),evidence.Load(int3(t+side,0))))>=1) return true;
    }
    return false;
}
[numthreads(8,8,1)]
void resolve(uint3 id:SV_DispatchThreadID) {
    if(any(id.xy>=tiles)) return;
    if(!peripheral(id.xy)) { outputTex[id.xy]=0; return; }
    int2 p=int2(id.xy);
    float n=0;
    [unroll] for(int j=-1;j<=1;j++) [unroll] for(int i=-1;i<=1;i++)
        n+=floor(evidence.Load(int3(p+int2(i,j),0)));
    float tile=evidence.Load(int3(p,0));
    bool core=n>=4 && tile>=1;
    if(!core) {
        int sides=enclosedSide(p,int2(1,0))?1:0;
        sides+=enclosedSide(p,int2(-1,0))?1:0;
        sides+=enclosedSide(p,int2(0,1))?1:0;
        sides+=enclosedSide(p,int2(0,-1))?1:0;
        core=sides==4 || (sides==3 && frac(tile)>.1);
    }
    outputTex[id.xy]=core?1:(n>0 ? .5 : 0);
}
