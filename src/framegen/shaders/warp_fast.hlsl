// Shared grid for all phases. No per-pixel affine fit or global flow search.
Texture2D<float4> previous : register(t0);
Texture2D<float4> current : register(t1);
Texture2D<float4> motionGrid : register(t2);
Texture2D<float4> hudGrid : register(t3);
Texture2D<float4> rawForwardField : register(t4);
Texture2D<float4> rawReverseField : register(t5);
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

float Luma(float3 c)
{
    return dot(c, float3(0.25,0.625,0.125));
}

// A bright screen-space stroke needs a darker, stable shoulder on BOTH sides.
bool StableStrokeAcross(int2 p, int2 offset, float centerA, float centerB)
{
    int2 lo = p - offset, hi = p + offset;
    if (any(lo < 0) || any(hi >= int2(sourceSize))) return false;

    float3 loA = previous.Load(int3(lo,0)).rgb;
    float3 hiA = previous.Load(int3(hi,0)).rgb;
    if (centerA - max(Luma(loA),Luma(hiA)) <= 0.07) return false;

    float3 loB = current.Load(int3(lo,0)).rgb;
    float3 hiB = current.Load(int3(hi,0)).rgb;
    return centerB - max(Luma(loB),Luma(hiB)) > 0.07 &&
           Difference(loA,loB) < 0.045 && Difference(hiA,hiB) < 0.045;
}

// A/B: one discrete B-to-A trajectory per warp group, with majority
// photometric evidence on both sides. The regular entry does not call it.
float4 FindContourMotion(float2 s)
{
    float2 texel=1.0/float2(sourceSize);
    float4 centerMotion=motionGrid.SampleLevel(linearClamp,s,0);
    if (centerMotion.z < 0.26 || centerMotion.w >= 0.96*centerMotion.z)
        return 0.0;
    uint gw,gh;
    motionGrid.GetDimensions(gw,gh);
    float2 sz = float2(gw,gh);
    // Same discrete hypotheses on both sides of this contour, rather
    // than accepting a different low-error RGB match at every pixel.
    int2 g0 = int2(floor(s*sz - 0.5));
    float2 localCoord = s*sz - (float2(g0)+0.5);
    float4 winner = 0.0;
    float best = -1.0;
    [unroll] for (int j=0;j<4;++j)
    {
        int2 ij = int2(j%2,j/2);
        int2 q = g0+ij;
        if (any(q < 0) || any(q >= int2(gw,gh))) continue;
        float4 c = motionGrid.Load(int3(q,0));
        if (c.z < 0.60 || c.w < .82*c.z || dot(c.xy,c.xy)<4.0*c.z*c.z) continue;
        float2 d = c.xy/c.z;
        float2 o = d*texel;
        float2 ap = s+t*o, bp = s-(1.0-t)*o;
        float2 ax = float2(2.0*texel.x,0.0), ay = float2(0,2.0*texel.y);
        if (any(min(ap,bp)<ax+ay) || any(max(ap,bp)>1.0-ax-ay)) continue;
        float e = Difference(previous.SampleLevel(linearClamp,ap,0).rgb,current.SampleLevel(linearClamp,bp,0).rgb);
        float e1 = Difference(previous.SampleLevel(linearClamp,ap+ax,0).rgb,current.SampleLevel(linearClamp,bp+ax,0).rgb);
        float e2 = Difference(previous.SampleLevel(linearClamp,ap+ay,0).rgb,current.SampleLevel(linearClamp,bp+ay,0).rgb);
        float fit = (e+e1+e2)/3.0;
        if (fit>.08) continue;
        float2 shift = localCoord-float2(ij);
        float rank = -fit + 0.02*c.w - 0.005*dot(shift,shift);
        if (rank>best) { best=rank; winner=c; }
    }
    if (winner.z > 0.0)
    {
        const float2 shift = winner.xy/winner.z*texel;
        const float2 ap=s+t*shift, bp=s-(1.0-t)*shift;
        const float2 dx=float2(2.0*texel.x,0.0), dy=float2(0,2.0*texel.y);
        float fit=0.0,still=0.0,worst=0.0;
        int gains=0;
        [unroll] for (int j=0;j<5;++j)
        {
            float2 d = j==0 ? float2(0.0,0.0) : (j<3 ? (j==1 ? dx : -dx) : (j==3 ? dy : -dy));
            float e=Difference(previous.SampleLevel(linearClamp,ap+d,0).rgb,
                               current.SampleLevel(linearClamp,bp+d,0).rgb);
            float zero=Difference(previous.SampleLevel(linearClamp,s+d,0).rgb,
                                  current.SampleLevel(linearClamp,s+d,0).rgb);
            fit+=e;still+=zero;worst=max(worst,e);
            gains+=e+0.006 < zero ? 1 : 0;
        }
        if (fit>0.26 || worst>0.11 || fit*1.35+0.025>=still || gains<2)
            return 0.0;
    }
    return winner;
}

// Pair-local tangent strip. Units below are source pixels; vectors run B -> A.
struct LocalSurface
{
    float2 pos, normal, fg, bg;
    float frontSign;
};

float3 LayerA(float2 p) { return previous.SampleLevel(linearClamp,p/float2(sourceSize),0).rgb; }
float3 LayerB(float2 p) { return current.SampleLevel(linearClamp,p/float2(sourceSize),0).rgb; }
bool LayerInside(float2 a, float2 b, float margin)
{
    return all(min(a,b)>=margin) && all(max(a,b)<=float2(sourceSize)-margin);
}

bool SurfaceSeed(int2 q, int2 size, out float2 offset, out float confidence)
{
    offset=0.0; confidence=0.0;
    if (any(q<0) || any(q>=size)) return false;
    float4 v=motionGrid.Load(int3(q,0));
    if (v.z<.17) return false;
    offset=v.xy/v.z;
    confidence=.7*v.w+.3*v.z;
    return dot(offset,offset)<=4096.0;
}

// Bracket a step independently in each endpoint. Edge contrasts, not
// absolute RGB, define its orientation; each surface can carry texture.
bool LocateStep(float2 pb, float2 d, float2 n, out float2 displacement)
{
    displacement=0.0;
    float2 pa=pb+d;
    if (!LayerInside(pa,pb,3.5)) return false;
    float3 l=LayerB(pb-2.5*n), r=LayerB(pb+2.5*n);
    float3 ll=LayerA(pa-2.5*n), rr=LayerA(pa+2.5*n);
    float3 db=r-l, da=rr-ll;
    float u=dot(db,db), v=dot(da,da), p=dot(db,da);
    if (min(u,v)<.0049 || p<.85*sqrt(u*v) || max(u,v)>4.0*min(u,v)) return false;
    float2 lower=-2.5, upper=2.5;
    [unroll] for (int i=0;i<3;++i)
    {
        float2 mid=(lower+upper)*.5;
        bool ha=dot(LayerA(pa+mid.x*n)-ll,da)>.5*v;
        bool hb=dot(LayerB(pb+mid.y*n)-l,db)>.5*u;
        lower=float2(ha?lower.x:mid.x,hb?lower.y:mid.y);
        upper=float2(ha?mid.x:upper.x,hb?mid.y:upper.y);
    }
    displacement=(lower+upper)*.5;
    if (abs(displacement.x-displacement.y)>3.75) return false;
    return true;
}

// Prove each side against its own motion using separated taps, and
// require useful evidence the alternatives really describe different surfaces.
bool SurfaceShoulder(float2 qB, float2 good, float2 wrong, float2 tangent,
                     out float gain)
{
    gain=0.0;
    if (!LayerInside(qB+good,qB+wrong,3.5) || !LayerInside(qB,qB+good-wrong,3.5)) return false;
    float worst=0.0, rival=0.0;
    [unroll] for (int i=-1;i<=1;i+=2)
    {
        float2 b=qB+2.5*float(i)*tangent;
        float3 x=LayerB(b), y=LayerA(b+good);
        float fit=Difference(x,y);
        worst=max(worst,fit);
        rival+=.5*(Difference(x,LayerA(b+wrong))+Difference(y,LayerB(b+good-wrong)));
    }
    gain=rival*.5-worst;
    return worst<.036;
}

// Exact prerequisite of every hypothesis on this endpoint: same test as
// the serial reference, evaluated once per endpoint in the fast kernel.
uint SurfaceEdgeEvidence(float2 p, bool atA, out float strength)
{
    float2 hx=float2(3.0,0.0),hy=float2(0.0,3.0);
    float3 dx=atA?LayerA(p+hx)-LayerA(p-hx):LayerB(p+hx)-LayerB(p-hx);
    float3 dy=atA?LayerA(p+hy)-LayerA(p-hy):LayerB(p+hy)-LayerB(p-hy);
    float gx=dot(dx,dx),gy=dot(dy,dy);
    strength=max(gx,gy);
    if(strength<.0036) return 0u;
    return gx>=gy ? 1u : 2u;
}

uint SurfaceEdgeAxis(float2 p, bool atA)
{
    float strength;
    return SurfaceEdgeEvidence(p,atA,strength);
}

LocalSurface TryEndpointSurface(float2 p, float2 f, float2 bg0, float2 bg1, bool atA,
                                uint knownAxis)
{
    LocalSurface reject={float2(0,0),float2(0,0),float2(0,0),float2(0,0),0.0};
    float2 qb=p-(atA?f:float2(0,0));
    if(!LayerInside(qb,qb+f,10.5)) return reject;
    uint edgeAxis=knownAxis;
    [branch] if(edgeAxis==0u) edgeAxis=SurfaceEdgeAxis(p,atA);
    if(edgeAxis==0u) return reject;
    float2 n=edgeAxis==1u?float2(1,0):float2(0,1);
    float2 axis=float2(-n.y,n.x);
    [loop] for(int k=0;k<3;++k)
    {
        float shift=k==0?0.0:(k==1?-3.0:3.0);
        float2 b=qb+shift*n;
        float2 e0,e1,e2;
        if(!LocateStep(b,f,n,e0)) continue;
        if(!LocateStep(b-3.0*axis,f,n,e1) || !LocateStep(b+3.0*axis,f,n,e2) ||
           any(abs(.5*(e1+e2)-e0)>1.15) || any(abs(e2-e1)>3.0))
            continue;
        float refine=e0.x-e0.y;
        if(max(abs((e1.x-e1.y)-refine),abs((e2.x-e2.y)-refine))>.65) continue;
        float2 nf=f+refine*n;
        float2 nn=n-axis*(lerp(e2.x-e1.x,e2.y-e1.y,t)/6.0);
        nn=nn/length(nn);
        float2 contour=b+e0.y*n;
        LocalSurface answer=reject;
        [loop] for (int j=0;j<3;++j)
        {
            float2 g=j==0?bg0:(j==1?bg1:float2(0,0));
            if(dot(g-nf,g-nf)<16.0) continue;
            if(j==1 && dot(g-bg0,g-bg0)<1.0) continue;
            if(j==2 && min(dot(bg0,bg0),dot(bg1,bg1))<1.0) continue;
            float relative=dot(g-nf,nn);
            float preferred=0.0;
            [unroll] for(int side=-1;side<=1;side+=2)
            {
                float j0,j1;
                float sig=float(side);
                float farSide=4.5+max(0.0,sig*relative);
                // Verify the visible shoulder of each layer independently,
                // using two samples tangentially separated along the edge.
                if (SurfaceShoulder(contour+sig*3.5*nn,nf,g,axis,j0) &&
                    SurfaceShoulder(contour-sig*farSide*nn,g,nf,axis,j1) && min(j0,j1)>.014)
                    preferred+=sig;
            }
            if(preferred==0.0) continue;
            if(answer.frontSign!=0.0) return reject;
            answer.pos=contour+(1.0-t)*nf;
            answer.normal=nn;answer.fg=nf;answer.bg=g;answer.frontSign=preferred;
        }
        if(answer.frontSign!=0.0) return answer;
    }
    return reject;
}

bool SurfaceTileHint(float2 p, out float2 pred)
{
    pred=0.0;
    float2 size=float2(sourceSize);
    float4 hint=motionGrid.SampleLevel(linearClamp,p/size,0);
    if (hint.z>.89 && hint.w>.96*hint.z) return false;
    if (!LayerInside(p,p,10.5)) return false;
    if (Difference(LayerA(p),LayerB(p))<.025 &&
        Difference(LayerA(p+float2(3,3)),LayerB(p+float2(3,3)))<.025)
        return false;
    pred=hint.xy/max(hint.z,.001);
    return true;
}

bool FindSurfaceSeeds(float2 p, float2 pred, out float2 first, out float2 second)
{
    uint gw,gh;
    motionGrid.GetDimensions(gw,gh);
    int2 dim=int2(gw,gh);
    int2 c=int2(saturate((p-.5*pred)/float2(sourceSize))*float2(dim));
    first=0.0; second=0.0;
    float f0=0.0,f1=0.0;
    [unroll] for(int j=0;j<9;++j)
    {
        float2 d; float confidence;
        if (SurfaceSeed(c+int2(j%3-1,j/3-1),dim,d,confidence) && confidence>f0)
        { first=d;f0=confidence; }
    }
    if(f0<=0.0) return false;
    [unroll] for(int j=0;j<9;++j)
    {
        float2 d; float confidence;
        if(SurfaceSeed(c+int2(j%3-1,j/3-1),dim,d,confidence) &&
           confidence>f1 && dot(d-first,d-first)>=16.0)
        { second=d; f1=confidence; }
    }
    return true;
}

LocalSurface NoLocalSurface()
{
    LocalSurface s={float2(0,0),float2(0,0),float2(0,0),float2(0,0),0.0};
    return s;
}

LocalSurface SurfaceHypothesis(float2 p, float2 pred, float2 first, float2 second,
                               uint k, uint knownAxis)
{
    uint i=k%3u;
    float2 f=i==0u?pred:(i==1u?first:second);
    float2 g=i==1u?second:first;
    float2 alt=i==0u?second:pred;
    if(dot(f,f)<9.0 || dot(f,f)>4096.0) return NoLocalSurface();
    if(i!=0u && dot(f-pred,f-pred)<1.0) return NoLocalSurface();
    return TryEndpointSurface(p,f,g,alt,k<3u,knownAxis);
}

bool AccumulateSurface(inout LocalSurface best, LocalSurface s)
{
    if(s.frontSign==0.0) return true;
    if(best.frontSign==0.0)
    {
        best=s;
        return true;
    }
    return !(dot(s.fg-best.fg,s.fg-best.fg)>4.0 ||
             dot(s.bg-best.bg,s.bg-best.bg)>4.0 ||
             s.frontSign*best.frontSign*dot(s.normal,best.normal)<.85 ||
             abs(dot(s.pos-best.pos,s.normal))>1.5);
}

LocalSurface FindLocalSurface(float2 p)
{
    LocalSurface best=NoLocalSurface();
    float2 pred,first,second;
    if(!SurfaceTileHint(p,pred)) return best;
    if(!FindSurfaceSeeds(p,pred,first,second)) return best;
    [loop] for(uint k=0u;k<6u;++k)
        if(!AccumulateSurface(best,SurfaceHypothesis(p,pred,first,second,k,0u)))
            return NoLocalSurface();
    return best;
}

bool TransportSurface(LocalSurface s,float2 p,float signedD,bool fg,out float3 color)
{
    color=0.0;
    float2 d=fg?s.fg:s.bg;
    float2 a=p+t*d, b=p-(1.0-t)*d;
    if(!LayerInside(a,b,1.0)) return false;
    float relative=dot(d-s.fg,s.normal)*s.frontSign;
    float sideA=signedD+t*relative, sideB=signedD-(1.0-t)*relative;
    bool visA=fg||sideA< -1.05, visB=fg||sideB< -1.05;
    if (!visA && (!visB || sideA<1.05)) return false;
    if (!visB && (!visA || sideB<1.05)) return false;
    if (visA && visB)
    {
        float3 x=LayerA(a),y=LayerB(b);
        if(Difference(x,y)>.037) return false;
        color=lerp(x,y,t); return true;
    }
    color=visA?LayerA(a):LayerB(b);
    return true;
}

float SurfaceCoverage(float2 n, float sd)
{
    float l=max(abs(n.x),abs(n.y)), w=min(abs(n.x),abs(n.y));
    if(w<.001) return saturate(.5+sd/l);
    float s=sd+.5*(l+w);
    if(s<=0.0) return 0.0;
    if(s>=l+w) return 1.0;
    float p=max(0.0,s-l), q=max(0.0,s-w);
    return saturate((s*s-p*p-q*q)/(2.0*l*w));
}

bool ReconstructLocalSurface(LocalSurface s,float2 p,float change,out float3 color)
{
    color=0.0;
    if(s.frontSign==0.0 || change<.026) return false;
    float2 n=s.normal*s.frontSign;
    float sd=dot(p-s.pos,n);
    float nMove=dot(s.fg,n);
    if(sd<min(t*nMove,-(1.0-t)*nMove)-1.0 ||
       sd>max(t*nMove,-(1.0-t)*nMove)+1.0) return false;
    float alpha=SurfaceCoverage(n,sd);
    // Antialias the projected *phase boundary*, not an old endpoint
    // shadow. Each layer still samples only its own valid source side.
    float3 front=0.0, back=0.0;
    if (alpha>0.0)
    {
        float offset=max(0.0,1.05-sd);
        if(!TransportSurface(s,p+offset*n,sd+offset,true,front)) return false;
    }
    if (alpha<1.0)
    {
        float offset=max(0.0,1.05+sd);
        if(!TransportSurface(s,p-offset*n,sd-offset,false,back)) return false;
    }
    color=lerp(back,front,alpha);
    return true;
}



// Clean an edge-adjacent one-sided sample against AA/bloom bleed by stepping
// 1.5 px deeper into the unoccluded interior when a sharp gradient toward the
// occluder colour indicates boundary mixing.
float3 CleanBoundarySample(Texture2D<float4> tex, float2 baseUv, float2 awayDir,
                           float2 texel, float3 occluderColor)
{
    float3 c0 = tex.SampleLevel(linearClamp, baseUv, 0).rgb;
    float2 interiorUv = baseUv + 1.5 * awayDir * texel;
    if (any(interiorUv < 0.5 * texel) || any(interiorUv > 1.0 - 0.5 * texel))
        return c0;
    float3 cIn = tex.SampleLevel(linearClamp, interiorUv, 0).rgb;
    float grad = Difference(c0, cIn);
    if (grad > 0.055 && Difference(c0, occluderColor) < Difference(cIn, occluderColor))
        return cIn;
    return c0;
}

// Symmetric RGB-only surface separation (conservative, patch-verified):
// Runs ONLY when normal warp failed (weight <= 0.05) on a high-contrast change.
bool ResolveSymmetricOcclusion(float2 uv, float2 texel, float2 primaryFlow,
                               bool primaryValid, float change, out float3 resolved)
{
    resolved = 0.0;
    if (bidirectional == 0 || change <= 0.055) return false;

    float2 vFg = primaryFlow;
    float3 fgColor = 0.0;
    bool hasFg = primaryValid && dot(vFg, vFg) >= 9.0;
    if (hasFg)
    {
        float2 fa = uv + t * vFg * texel;
        float2 fb = uv - (1.0 - t) * vFg * texel;
        if (any(min(fa, fb) < 2.0 * texel) || any(max(fa, fb) > 1.0 - 2.0 * texel))
        {
            hasFg = false;
        }
        else
        {
            float3 caFg = previous.SampleLevel(linearClamp, fa, 0).rgb;
            float3 cbFg = current.SampleLevel(linearClamp, fb, 0).rgb;
            if (Difference(caFg, cbFg) > 0.040) hasFg = false;
            else fgColor = lerp(caFg, cbFg, t);
        }
    }

    uint gw, gh;
    motionGrid.GetDimensions(gw, gh);
    float2 grid = float2(gw, gh);
    float2 cellStep = 1.0 / grid;

    if (!hasFg)
    {
        [loop] for (int k = 0; k < 5; ++k)
        {
            float2 off = k == 0 ? float2(0, 0) :
                (k < 3 ? float2(k == 1 ? -1.0 : 1.0, 0.0) : float2(0.0, k == 3 ? -1.0 : 1.0));
            float2 uvFg = saturate(uv + off * cellStep);
            float4 c = motionGrid.SampleLevel(linearClamp, uvFg, 0);
            if (c.z < 0.35 || c.w < 0.65 * c.z) continue;
            float2 v = c.xy / c.z;
            if (dot(v, v) < 9.0) continue;
            // Verify v_fg at its own neighbour coordinate uvFg, not at the occluded uv.
            float2 fa = uvFg + t * v * texel;
            float2 fb = uvFg - (1.0 - t) * v * texel;
            if (any(min(fa, fb) < 2.0 * texel) || any(max(fa, fb) > 1.0 - 2.0 * texel)) continue;
            float3 caFg = previous.SampleLevel(linearClamp, fa, 0).rgb;
            float3 cbFg = current.SampleLevel(linearClamp, fb, 0).rgb;
            if (Difference(caFg, cbFg) < 0.042)
            {
                vFg = v;
                fgColor = lerp(caFg, cbFg, t);
                hasFg = true;
                break;
            }
        }
    }
    if (!hasFg) return false;

    float2 fgDir = normalize(vFg);
    float2 fgPerp = float2(-fgDir.y, fgDir.x) * 1.5 * texel;
    float2 fgStep = fgDir * cellStep;

    // Collect up to 6 distinct background candidates without FB-consistency filtering.
    float2 cands[6];
    int nCands = 1;
    cands[0] = float2(0.0, 0.0);

    [loop] for (int r = 1; r <= 2; ++r)
    {
        float scale = float(r);
        float2 uvBehind = saturate(uv - scale * fgStep);
        float2 uvAhead  = saturate(uv + scale * fgStep);
        float4 fRaw = rawForwardField.SampleLevel(linearClamp, uvBehind, 0);
        float4 rRaw = rawReverseField.SampleLevel(linearClamp, uvAhead, 0);
        [unroll] for (int s = 0; s < 2; ++s)
        {
            float2 cand = (s == 0) ? fRaw.xy : -rRaw.xy;
            if (!all(isfinite(cand)) || dot(cand, cand) > maxFlow * maxFlow) continue;
            if (dot(cand - vFg, cand - vFg) < 16.0) continue;
            bool dup = false;
            [loop] for (int m = 0; m < nCands; ++m)
            {
                if (dot(cand - cands[m], cand - cands[m]) < 4.0) { dup = true; break; }
            }
            if (!dup && nCands < 6) cands[nCands++] = cand;
        }
    }

    float bestScore = 1e9;
    float3 bestColor = 0.0;
    bool found = false;
    float2 fgShiftUv = vFg * texel;

    [loop] for (int i = 0; i < nCands; ++i)
    {
        float2 vBg = cands[i];
        float2 pa = uv + t * vBg * texel;
        float2 pb = uv - (1.0 - t) * vBg * texel;
        if (any(min(pa, pb) < 3.0 * texel) || any(max(pa, pb) > 1.0 - 3.0 * texel)) continue;

        float3 ca = previous.SampleLevel(linearClamp, pa, 0).rgb;
        float3 cb = current.SampleLevel(linearClamp, pb, 0).rgb;
        float pairErr = Difference(ca, cb);

        // 2-sided match: require flanking agreement so 1-pixel coincidences never pass.
        if (pairErr < 0.032 && pairErr + 0.020 < change)
        {
            float flank1 = Difference(previous.SampleLevel(linearClamp, pa + fgPerp, 0).rgb,
                                      current.SampleLevel(linearClamp, pb + fgPerp, 0).rgb);
            float flank2 = Difference(previous.SampleLevel(linearClamp, pa - fgPerp, 0).rgb,
                                      current.SampleLevel(linearClamp, pb - fgPerp, 0).rgb);
            float meanErr = (pairErr + flank1 + flank2) / 3.0;
            if (max(flank1, flank2) < 0.048 && meanErr < bestScore)
            {
                bestScore = meanErr;
                bestColor = lerp(ca, cb, t);
                found = true;
            }
            continue;
        }

        if (pairErr < 0.060) continue;

        // Check if pa in A or pb in B is occupied by foreground v_fg (with flank check).
        float2 paToB = pa - fgShiftUv;
        float2 pbToA = pb + fgShiftUv;
        if (any(min(paToB, pbToA) < 2.0 * texel) || any(max(paToB, pbToA) > 1.0 - 2.0 * texel))
            continue;

        float occAErr = Difference(ca, current.SampleLevel(linearClamp, paToB, 0).rgb);
        float occBErr = Difference(cb, previous.SampleLevel(linearClamp, pbToA, 0).rgb);
        bool occA = occAErr < 0.036 && pairErr > occAErr + 0.025;
        bool occB = occBErr < 0.036 && pairErr > occBErr + 0.025;

        if (occA && occB)
        {
            float simFgA = Difference(ca, fgColor);
            float simFgB = Difference(cb, fgColor);
            if (simFgA + 0.030 < simFgB) occB = false;
            else if (simFgB + 0.030 < simFgA) occA = false;
        }

        if (occA != occB)
        {
            float2 rel = vFg - vBg;
            float2 awayDir = dot(rel, rel) > 1e-4 ? normalize(rel) : fgDir;
            float2 cleanAway = occA ? -awayDir : awayDir;
            float2 tangent = float2(-cleanAway.y, cleanAway.x) * texel;

            // Tangential check: prevent isolated 1-px speckles on AA edges.
            float occNeighbor = occA
                ? Difference(previous.SampleLevel(linearClamp, pa + tangent, 0).rgb,
                             current.SampleLevel(linearClamp, paToB + tangent, 0).rgb)
                : Difference(current.SampleLevel(linearClamp, pb + tangent, 0).rgb,
                             previous.SampleLevel(linearClamp, pbToA + tangent, 0).rgb);
            if (occNeighbor > 0.055) continue;

            // Verify vBg actually agrees 2 px deeper into the unoccluded background.
            float2 verifyOff = 2.0 * cleanAway * texel;
            float2 va = pa + verifyOff;
            float2 vb = pb + verifyOff;
            if (any(min(va, vb) < texel) || any(max(va, vb) > 1.0 - texel)) continue;
            float verifyErr = Difference(previous.SampleLevel(linearClamp, va, 0).rgb,
                                         current.SampleLevel(linearClamp, vb, 0).rgb);
            if (verifyErr > 0.045) continue;

            float score = 0.020 + 0.5 * (min(occAErr, occBErr) + verifyErr);
            if (score < bestScore)
            {
                bestScore = score;
                bestColor = occA
                    ? CleanBoundarySample(current, pb, -awayDir, texel, ca)
                    : CleanBoundarySample(previous, pa, awayDir, texel, cb);
                found = true;
            }
        }
    }
    if (found) resolved = bestColor;
    return found;
}

void RenderPixel(uint3 id, float4 contourMotion, LocalSurface surface)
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
    float change = Difference(a,b);
    float3 wa = a, wb = b;
    bool preSampled = false;
    float preError = 1.0;

    // Avoid bilinearly blending two different motion layers across a 16x16 cell
    // boundary: only use bilinear SampleLevel when the 4 corners agree within 3 px.
    {
        uint gw, gh;
        motionGrid.GetDimensions(gw, gh);
        int2 gMax = int2(gw, gh) - 1;
        int2 g0 = int2(floor(saturate(anchor) * float2(gw, gh) - 0.5));
        float4 c0 = motionGrid.Load(int3(clamp(g0, int2(0,0), gMax), 0));
        float4 c1 = motionGrid.Load(int3(clamp(g0 + int2(1,0), int2(0,0), gMax), 0));
        float4 c2 = motionGrid.Load(int3(clamp(g0 + int2(0,1), int2(0,0), gMax), 0));
        float4 c3 = motionGrid.Load(int3(clamp(g0 + int2(1,1), int2(0,0), gMax), 0));
        float2 v0 = c0.z >= 0.06 ? c0.xy / c0.z : float2(0.0, 0.0);
        float2 v1 = c1.z >= 0.06 ? c1.xy / c1.z : float2(0.0, 0.0);
        float2 v2 = c2.z >= 0.06 ? c2.xy / c2.z : float2(0.0, 0.0);
        float2 v3 = c3.z >= 0.06 ? c3.xy / c3.z : float2(0.0, 0.0);
        float maxDiff2 = max(max(dot(v1 - v0, v1 - v0), dot(v2 - v0, v2 - v0)),
                             max(dot(v3 - v0, v3 - v0), dot(v3 - v1, v3 - v1)));
        bool mixedSupport = (min(min(c0.z, c1.z), min(c2.z, c3.z)) < 0.06) &&
                            (max(max(c0.z, c1.z), max(c2.z, c3.z)) >= 0.25);

        [branch] if (maxDiff2 <= 9.0 && !mixedSupport)
        {
            field = motionGrid.SampleLevel(linearClamp,anchor,0);
            delta = field.xy / max(field.z,0.001) * texel;
        }
        else
        {
            float4 corners[4] = { c0, c1, c2, c3 };
            float2 vecs[4] = { v0, v1, v2, v3 };
            float bestRank = 1e9;
            float4 bestC = c0;
            float2 bestV = v0;
            [unroll] for (int k = 0; k < 4; ++k)
            {
                if (corners[k].z < 0.06) continue;
                float2 dUv = vecs[k] * texel;
                float2 ca = uv + t * dUv;
                float2 cb = uv - (1.0 - t) * dUv;
                if (any(min(ca, cb) < 0.0) || any(max(ca, cb) > 1.0)) continue;
                float3 sa = previous.SampleLevel(linearClamp, ca, 0).rgb;
                float3 sb = current.SampleLevel(linearClamp, cb, 0).rgb;
                float e = Difference(sa, sb);
                float agr = corners[k].w / max(corners[k].z, 0.001);
                float rank = e - 0.004 * agr;
                if (rank < bestRank)
                {
                    bestRank = rank;
                    bestC = corners[k];
                    bestV = vecs[k];
                    wa = sa;
                    wb = sb;
                    preError = e;
                    preSampled = true;
                }
            }
            field = bestC;
            delta = bestV * texel;
        }
    }
    float2 pa = uv+t*delta;
    float2 pb = uv-(1.0-t)*delta;
    bool visibleA = all(pa >= 0.0) && all(pa <= 1.0);
    bool visibleB = all(pb >= 0.0) && all(pb <= 1.0);
    bool valid = field.z >= 0.06 && visibleA && visibleB;
    float agreement = field.w / max(field.z,0.001);
    // The grid already carries the forward/backward check from preparation.
    bool disputed = bidirectional != 0 && agreement < 0.65;
    float3 result = lerp(a,b,t);
    float weight = 0.0, photo = 0.0;
    bool canWarp = valid && dot(field.xy,field.xy) > 0.0001;
    if (canWarp && !preSampled)
    {
        wa = previous.SampleLevel(linearClamp,pa,0).rgb;
        wb = current.SampleLevel(linearClamp,pb,0).rgb;
    }
    float error = (canWarp && preSampled) ? preError : Difference(wa,wb);
    bool coherentEdge = false;
    [branch] if (contourMotion.z > 0.0 && field.z >= 0.30 && agreement < .94)
    {
        float4 winner=contourMotion;
        if (winner.z > 0.0)
        {
            const float2 shift = winner.xy/winner.z*texel;
            const float2 ap = uv+t*shift, bp=uv-(1.0-t)*shift;
            if (all(min(ap,bp)>=0.0) && all(max(ap,bp)<=1.0))
            {
                float3 aa=previous.SampleLevel(linearClamp,ap,0).rgb;
                float3 bb=current.SampleLevel(linearClamp,bp,0).rgb;
                float resid=Difference(aa,bb);
                if (resid < .14)
                {
                    field=winner;wa=aa;wb=bb;error=resid;
                    canWarp=true;
                    coherentEdge=true;
                }
            }
        }
    }
    bool rescued = false;
    bool alternative = false;
    bool oneSided = false;
    // At a motion boundary the filtered estimate can be missing entirely.
    [branch] if (!coherentEdge && error > 0.065 && change > 0.035)
    {
        uint gw, gh;
        motionGrid.GetDimensions(gw,gh);
        int2 size = int2(gw,gh);
        int2 cell = clamp(int2(saturate(anchor)*float2(gw,gh)),int2(0,0),size-1);
        int attempts = !canWarp || disputed ? 3 : 1;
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
            alternative = true;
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
        // If the pixel itself strongly confirms the warp over static (low error &
        // clear gain over |a-b|), do not dilute it with stationary lerp(a,b,t)
        // just because the 16x16 cell's coarse agreement/support was penalized.
        if (!rescued && error < 0.045 && error + 0.025 < change)
            weight = max(weight, smoothstep(0.050, 0.020, error));
        if (rescued) weight *= 0.75;
        if (coherentEdge) weight=1.0;
        result = lerp(result,lerp(wa,wb,t),weight);
    }
    // Only use a single source when the other projection is off screen.
    // Agreement alone does not tell us which side of an occlusion is visible.
    [branch] if (!canWarp && !rescued && bidirectional != 0 &&
                 visibleA != visibleB && field.z > 0.45 && agreement > 0.75 &&
                 change > 0.06)
    {
        float3 visible = visibleA ? previous.SampleLevel(linearClamp,pa,0).rgb
                                  : current.SampleLevel(linearClamp,pb,0).rgb;
        float3 endpoint = visibleA ? a : b;
        float evidence = 1.0-smoothstep(0.045,0.12,Difference(visible,endpoint));
        weight = 0.8 * evidence * smoothstep(0.45,0.8,field.z);
        result = lerp(result,visible,weight);
        oneSided = weight > 0.0;
    }
    // Balanced: recover only *uncompensated* changes. The first rescue
    // skips lower-contrast changes, diagonals and the far side of the cell.
    // Probe at most three projected pairs, then verify only the best fit.
    bool holeRecovered = false;
    [branch] if (bidirectional != 0 && weight <= 0.0 && change > 0.035)
    {
        uint gw, gh;
        motionGrid.GetDimensions(gw,gh);
        float2 grid = float2(gw,gh);
        int2 center = int2(uv*grid);
        float2 side = frac(uv*grid)-0.5;
        int sx = side.x < 0 ? -1 : 1;
        int sy = side.y < 0 ? -1 : 1;
        float2 last = 0.0;
        int tested = 0;
        float bestError = 1.0;
        float4 bestField = 0.0;
        float3 bestColor = 0.0;
        float2 bestA = 0.0, bestB = 0.0, bestStep = 0.0;
        [loop] for (int j = 0; j < 9 && tested < 3; ++j)
        {
            // Centre and its three bilinear neighbours, then the far side.
            int ix = j < 4 ? j%2 : (j < 6 ? -1 : j-7);
            int iy = j < 4 ? j/2 : (j < 6 ? j-4 : -1);
            int2 q = center + int2(ix*sx,iy*sy);
            if (any(q < 0) || any(q >= int2(gw,gh))) continue;
            float4 candidate = motionGrid.Load(int3(q,0));
            if (candidate.z <= 0.45 || candidate.w < 0.65*candidate.z) continue;
            float2 d = candidate.xy/candidate.z;
            if (dot(d,d) < 1.0 || dot(d-last,d-last) < 0.0625) continue;
            float2 ca = uv + t*d*texel;
            float2 cb = uv - (1.0-t)*d*texel;
            // Keep the B-anchored hypothesis local. Both projected points
            // and the two flanking taps must be in bounds, without clamp.
            if (any(abs(cb*grid-(float2(q)+0.5)) > 1.5)) continue;
            float2 stepUV = abs(d.x) >= abs(d.y) ? float2(2.0*texel.x,0)
                                                  : float2(0,2.0*texel.y);
            float2 pad = stepUV + 0.5*texel;
            if (any(min(ca,cb) < pad) || any(max(ca,cb) > 1.0-pad)) continue;
            ++tested;
            last = d;
            float3 altA = previous.SampleLevel(linearClamp,ca,0).rgb;
            float3 altB = current.SampleLevel(linearClamp,cb,0).rgb;
            float e = Difference(altA,altB);
            if (e >= bestError || e + 0.025 >= change || e > min(0.035,0.35*change)) continue;
            bestError = e;
            bestField = candidate;
            bestColor = lerp(altA,altB,t);
            bestA = ca;
            bestB = cb;
            bestStep = stepUV;
            if (e == 0.0) break;
        }
        // One coincident colour is not evidence of a match at a
        // disocclusion. Check both shoulders before reusing this flow.
        [branch] if (bestField.z > 0.0)
        {
            float lo = Difference(previous.SampleLevel(linearClamp,bestA-bestStep,0).rgb,
                                  current.SampleLevel(linearClamp,bestB-bestStep,0).rgb);
            float hi = Difference(previous.SampleLevel(linearClamp,bestA+bestStep,0).rgb,
                                  current.SampleLevel(linearClamp,bestB+bestStep,0).rgb);
            if (max(lo,hi) <= 0.055)
            {
                field = bestField;
                photo = 1.0;
                weight = lerp(0.75,1.0,smoothstep(0.65,0.80,field.w/field.z));
                result = lerp(result,bestColor,weight);
                holeRecovered = true;
            }
        }
    }
    // Reconstruct only a supported moving/static boundary. A poor colour
    // match by itself is not evidence that either endpoint was occluded.
    bool visibilityReconstructed = false;
    [branch] if (!coherentEdge && bidirectional != 0 && !oneSided && !holeRecovered &&
                 change > 0.055)
    {
        uint visW, visH;
        motionGrid.GetDimensions(visW,visH);
        int2 visSize = int2(visW,visH);
        int2 visCell = int2(uv * float2(visSize));
        float2 motion = 0.0;
        float rank = 0.0;
        // Don't bilinearly average a valid moving cell with the static
        // anchors: that magnitude need not describe either visible layer.
        [loop] for (int k = 0; k < 5; ++k)
        {
            int2 q = visCell + (k == 0 ? int2(0,0) :
                (k < 3 ? int2(k == 1 ? -1 : 1,0) : int2(0,k == 3 ? -1 : 1)));
            if (any(q < 0) || any(q >= visSize)) continue;
            float4 c = motionGrid.Load(int3(q,0));
            if (c.z <= 0.32 || c.w < 0.78*c.z) continue;
            float2 candidate = c.xy/c.z;
            float len2 = dot(candidate,candidate);
            if (len2 < 16.0 || len2 > 2304.0) continue;
            float score = c.w - (k == 0 ? 0.0 : 0.10);
            if (score > rank)
            {
                motion = candidate;
                rank = score;
            }
        }
        [branch] if (rank > 0.0)
        {
            float2 d = motion * texel;
            float2 qa = uv + d, qb = uv - d;
            float2 axis = abs(motion.x) >= abs(motion.y) ?
                float2(motion.x < 0.0 ? -texel.x : texel.x, 0.0) :
                float2(0.0, motion.y < 0.0 ? -texel.y : texel.y);
            float2 flank = 1.5 * axis;
            float2 pad = abs(flank) + 0.5*texel;
            [branch] if (all(min(qa,qb) >= pad) && all(max(qa,qb) <= 1.0-pad))
            {
                float matchA = Difference(a,current.SampleLevel(linearClamp,qb,0).rgb);
                float matchB = Difference(b,previous.SampleLevel(linearClamp,qa,0).rgb);
                float agreeA = 1.0-smoothstep(0.009,min(0.040,0.38*change),matchA);
                float agreeB = 1.0-smoothstep(0.009,min(0.040,0.38*change),matchB);
                bool movesA = agreeA > 0.0 && matchB > 0.046;
                bool movesB = agreeB > 0.0 && matchA > 0.046;
                [branch] if (movesA || movesB)
                {
                    float3 trackA = movesA ? previous.SampleLevel(linearClamp,uv+flank,0).rgb :
                                             previous.SampleLevel(linearClamp,qa-flank,0).rgb;
                    float3 trackB = movesA ? current.SampleLevel(linearClamp,qb+flank,0).rgb :
                                             current.SampleLevel(linearClamp,uv-flank,0).rgb;
                    float flankAgreement = 1.0-smoothstep(0.012,0.052,Difference(trackA,trackB));
                    float grade = (movesA ? agreeA : agreeB)*flankAgreement *
                                  smoothstep(0.055,0.110,change) *
                                  smoothstep(0.046,0.110,movesA ? matchB : matchA);
                    [branch] if (grade > 0.03)
                    {
                        float2 at = uv + t*d, bt = uv - (1.0-t)*d;
                        float3 ar = previous.SampleLevel(linearClamp,at,0).rgb;
                        float3 br = current.SampleLevel(linearClamp,bt,0).rgb;
                        float3 front = movesA ? a : b;
                        float3 back = movesA ? b : a;
                        float pairAgreement = 1.0-smoothstep(0.011,0.032,Difference(ar,br));
                        float layerSeparation = smoothstep(0.048,0.112,
                            min(Difference(ar,back),Difference(br,back)));
                        if (pairAgreement*layerSeparation > 0.03)
                        {
                            float g = 0.63 * grade * pairAgreement * layerSeparation;
                            result = lerp(result,lerp(ar,br,t),g);
                            weight = lerp(weight,1.0,g);
                            visibilityReconstructed = g > 0.02;
                        }
                        else if (max(Difference(ar,back),Difference(br,back)) < 0.069 &&
                                 min(Difference(ar,front),Difference(br,front)) > 0.076)
                        {
                            // A zero-motion background is safe only when
                            // the pair also agrees outside the swept edge.
                            float2 witness = uv + (movesA ? d : -d)*0.55;
                            if (all(witness >= 0.5*texel) && all(witness <= 1.0-0.5*texel))
                            {
                                float3 sa = previous.SampleLevel(linearClamp,witness,0).rgb;
                                float3 sb = current.SampleLevel(linearClamp,witness,0).rgb;
                                if (Difference(sa,sb) < 0.021 &&
                                    max(Difference(sa,back),Difference(sb,back)) < 0.056)
                                {
                                    float g = 0.62*grade *
                                        (1.0-smoothstep(0.035,0.069,max(Difference(ar,back),Difference(br,back))));
                                    result = lerp(result,back,g);
                                    weight = lerp(weight,1.0,g);
                                    visibilityReconstructed = g > 0.02;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    bool localSurfaceUsed=false;
    [branch] if (surface.frontSign!=0.0 && !oneSided && !holeRecovered && !visibilityReconstructed &&
                 (weight<.92 || disputed))
    {
        float3 resolved;
        if (ReconstructLocalSurface(surface,float2(p)+.5,change,resolved))
        {
            result=resolved;
            weight=1.0; photo=1.0;
            localSurfaceUsed=true;
        }
    }
    [branch] if (!localSurfaceUsed && !oneSided && !holeRecovered && !visibilityReconstructed &&
                 !coherentEdge && bidirectional != 0 && (weight <= 0.05 || (weight < 0.70 && error > 0.085)) && change > 0.055)
    {
        float3 symResolved;
        if (ResolveSymmetricOcclusion(uv, texel, field.xy / max(field.z, 0.001), canWarp, change, symResolved))
        {
            result = symResolved;
            weight = 1.0; photo = 1.0;
            visibilityReconstructed = true;
        }
    }
    // Keep stationary, saturated glyphs when the warp replaces them with
    // a different colour. Avoid locking monochrome repeating scenery.
    float chroma = max(a.r,max(a.g,a.b)) - min(a.r,min(a.g,a.b));
    bool protect = chroma > 0.24 && change < 0.025 && Difference(result,a) > 0.06;
    bool temporalHud = false;
    [branch] if (!protect && bidirectional != 0 && change < 0.025 && Difference(result,a) > 0.06)
    {
        temporalHud = hudGrid.SampleLevel(linearClamp,uv,0).x >= 0.65;
        protect = temporalHud;
    }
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
    temporalHud = temporalHud && protect;

    // Balanced only: recover a pale fixed overlay stroke if the warp darkens
    // it. Keep this fallback near the edges; similar motifs in scenery can
    // look stationary across one pair even when they are not.
    float2 edgeDistance = min(uv, 1.0 - uv);
    [branch] if (!protect && bidirectional != 0 && weight > 0.0 &&
                 min(edgeDistance.x, edgeDistance.y) < 0.125)
    {
        float3 rgbJitter = abs(a-b);
        [branch] if (max(rgbJitter.r,max(rgbJitter.g,rgbJitter.b)) <= 4.0/255.0)
        {
            float centerA = Luma(a), centerB = Luma(b);
            [branch] if (min(centerA,centerB) > 180.0/255.0 &&
                         centerA - Luma(result) > 0.06)
            {
                protect = StableStrokeAcross(int2(p),int2(2,0),centerA,centerB);
                [branch] if (!protect)
                    protect = StableStrokeAcross(int2(p),int2(0,2),centerA,centerB);
            }
        }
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
        if (protect) reason = temporalHud ? 22u : 18u;
        else if (localSurfaceUsed) reason = 26u;
        else if (coherentEdge) reason = 25u;
        else if (oneSided) reason = 21u;
        else if (holeRecovered) reason = 23u;
        else if (visibilityReconstructed) reason = 24u;
        else if (alternative && weight > 0.0) reason = 19u;
        else if (canWarp && weight <= 0.0) reason = 20u;
        bool flowValid = valid || rescued || oneSided || holeRecovered || visibilityReconstructed || localSurfaceUsed;
        masks[p] = float4(flowValid ? 1.0 : 0.0,(localSurfaceUsed || field.w >= 0.5*field.z) && flowValid ? 1.0 : 0.0,
                          weight >= 0.999 ? 1.0 : 0.0,float(reason)/255.0);
        metrics[p] = float4(field.z,field.w/max(field.z,0.001),photo,weight);
    }
}

[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RenderPixel(id,0.0,NoLocalSurface());
}

groupshared float4 tileContourMotion;
[numthreads(8,8,1)]
void mainContourAB(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (bidirectional == 0 || t >= 1.0)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    if (lane==0)
    {
        float2 tileCenter = min(float2(group.xy*8u)+4.0,float2(sourceSize)-0.5);
        tileContourMotion=FindContourMotion(tileCenter/float2(sourceSize));
    }
    // Even padded lanes on the right/bottom take part in the synchronization.
    GroupMemoryBarrierWithGroupSync();
    RenderPixel(id,tileContourMotion,NoLocalSurface());
}

groupshared LocalSurface groupSurface;
[numthreads(8,8,1)]
void mainLocalSurfaceAB(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (bidirectional == 0 || t >= 1.0)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    if (lane==0)
    {
        float2 center=min(float2(group.xy*8u)+4.0,float2(sourceSize)-0.5);
        groupSurface=FindLocalSurface(center);
    }
    GroupMemoryBarrierWithGroupSync();
    RenderPixel(id,0.0,groupSurface);
}

// The original entry remains available for capture-time A/B verification.
// Reject only a provably ineligible tile; no new quality threshold.
groupshared uint fastSurfaceReady;
groupshared uint fastSurfaceAxisA, fastSurfaceAxisB;
groupshared float2 fastSurfacePred, fastSurfaceFirst, fastSurfaceSecond;
groupshared LocalSurface fastSurfaceResults[6];

[numthreads(8,8,1)]
void mainLocalSurfaceFast(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (bidirectional == 0 || t >= 1.0)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    float2 center=min(float2(group.xy*8u)+4.0,float2(sourceSize)-0.5);
    if (lane==0u)
    {
        fastSurfaceReady=0u;
        float2 pred;
        [branch] if(SurfaceTileHint(center,pred))
        {
            uint a=SurfaceEdgeAxis(center,true), b=SurfaceEdgeAxis(center,false);
            [branch] if((a|b)!=0u)
            {
                float2 first,second;
                if(FindSurfaceSeeds(center,pred,first,second))
                {
                    fastSurfacePred=pred;
                    fastSurfaceFirst=first;
                    fastSurfaceSecond=second;
                    fastSurfaceAxisA=a;
                    fastSurfaceAxisB=b;
                    fastSurfaceReady=1u;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // Read a workgroup-uniform decision; padded lanes must also synchronize.
    [branch] if(fastSurfaceReady==0u)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    [branch] if(lane<6u)
    {
        uint edgeAxis=lane<3u ? fastSurfaceAxisA : fastSurfaceAxisB;
        LocalSurface candidate=NoLocalSurface();
        [branch] if(edgeAxis!=0u)
            candidate=SurfaceHypothesis(center,fastSurfacePred,fastSurfaceFirst,fastSurfaceSecond,lane,edgeAxis);
        fastSurfaceResults[lane]=candidate;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0u)
    {
        LocalSurface best=NoLocalSurface();
        // Keep the serial candidate order and reject conflicting certificates.
        [loop] for(uint k=0u;k<6u;++k)
        {
            if(!AccumulateSurface(best,fastSurfaceResults[k]))
            {
                best=NoLocalSurface();
                break;
            }
        }
        groupSurface=best;
    }
    GroupMemoryBarrierWithGroupSync();
    RenderPixel(id,0.0,groupSurface);
}

// One surface search per 2x2 array of incumbent 8x8 tiles. Neighbours
// borrow the same two motions and the same phase plane only after verifying
// that the contour and both visible shoulders continue into that tile.
float2 SharedTileCenter(uint2 origin, uint tile)
{
    uint2 offset=uint2(tile&1u,tile>>1u)*8u;
    return min(float2(origin+offset)+4.0,float2(sourceSize)-0.5);
}

bool SharedContourContinues(LocalSurface s,float2 center)
{
    float2 n=s.normal*s.frontSign;
    float2 tangent=float2(-n.y,n.x);
    float sd=dot(center-s.pos,n), ms=dot(s.fg,n);
    // Whole 8x8 tile outside the sweep used by ReconstructLocalSurface.
    float extent=4.0*(abs(n.x)+abs(n.y))+1.0;
    if(sd<min(t*ms,-(1.0-t)*ms)-extent ||
       sd>max(t*ms,-(1.0-t)*ms)+extent) return false;
    float2 qB=s.pos+dot(center-s.pos,tangent)*tangent-(1.0-t)*s.fg;
    float2 brackets;
    if(!LocateStep(qB,s.fg,n,brackets)) return false;
    if(max(abs(brackets.x),abs(brackets.y))>1.25 || abs(brackets.x-brackets.y)>.75)
        return false;
    // The rear shoulder must be visible in both endpoints for verification.
    float farSide=4.5+max(0.0,dot(s.bg-s.fg,n));
    float gainF,gainB;
    return SurfaceShoulder(qB+3.5*n,s.fg,s.bg,tangent,gainF) &&
           SurfaceShoulder(qB-farSide*n,s.bg,s.fg,tangent,gainB) &&
           min(gainF,gainB)>.014;
}

groupshared float reuseScores[4];
groupshared float2 reusePreds[4];
groupshared uint2 reuseAxes[4];
groupshared uint reuseAnchor;
groupshared float2 reuseFirst,reuseSecond;
groupshared LocalSurface reuseCandidates[6],reuseSurface;
groupshared uint reuseValid[4];

[numthreads(16,16,1)]
void mainLocalSurfaceShared(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID,
                            uint3 lid : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    if(bidirectional==0 || t>=1.0)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    uint2 origin=group.xy*16u;
    [branch] if(lane<4u)
    {
        reuseScores[lane]=0.0;
        uint2 offset=uint2(lane&1u,lane>>1u)*8u;
        float2 center=SharedTileCenter(origin,lane);
        float2 pred;
        [branch] if(all(origin+offset<sourceSize) && SurfaceTileHint(center,pred))
        {
            float scoreA,scoreB;
            uint a=SurfaceEdgeEvidence(center,true,scoreA);
            uint b=SurfaceEdgeEvidence(center,false,scoreB);
            if((a|b)!=0u)
            {
                reusePreds[lane]=pred;
                reuseAxes[lane]=uint2(a,b);
                reuseScores[lane]=(a!=0u?scoreA:0.0)+(b!=0u?scoreB:0.0);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0u)
    {
        uint anchor=4u;
        float score=0.0;
        [unroll] for(uint j=0u;j<4u;++j)
        {
            if(reuseScores[j]>score)
            {
                score=reuseScores[j];
                anchor=j;
            }
        }
        reuseAnchor=4u;
        [branch] if(anchor<4u)
        {
            float2 first,second;
            if(FindSurfaceSeeds(SharedTileCenter(origin,anchor),reusePreds[anchor],first,second))
            {
                reuseFirst=first;
                reuseSecond=second;
                reuseAnchor=anchor;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint anchor= reuseAnchor;
    [branch] if(anchor>=4u)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    [branch] if(lane<6u)
    {
        uint2 axes=reuseAxes[anchor];
        uint edgeAxis=lane<3u?axes.x:axes.y;
        LocalSurface candidate=NoLocalSurface();
        [branch] if(edgeAxis!=0u)
            candidate=SurfaceHypothesis(SharedTileCenter(origin,anchor),reusePreds[anchor],
                reuseFirst,reuseSecond,lane,edgeAxis);
        reuseCandidates[lane]=candidate;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0u)
    {
        LocalSurface best=NoLocalSurface();
        [loop] for(uint k=0u;k<6u;++k)
        {
            if(!AccumulateSurface(best,reuseCandidates[k]))
            {
                best=NoLocalSurface();
                break;
            }
        }
        reuseSurface=best;
    }
    GroupMemoryBarrierWithGroupSync();
    [branch] if(reuseSurface.frontSign==0.0)
    {
        RenderPixel(id,0.0,NoLocalSurface());
        return;
    }
    [branch] if(lane<4u)
    {
        uint2 offset=uint2(lane&1u,lane>>1u)*8u;
        reuseValid[lane]=0u;
        if(lane==anchor)
            reuseValid[lane]=1u;
        else
        {
            [branch] if(all(origin+offset<sourceSize) &&
                        SharedContourContinues(reuseSurface,SharedTileCenter(origin,lane)))
                reuseValid[lane]=1u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint tile=(lid.x>>3u)+2u*(lid.y>>3u);
    LocalSurface chosen=NoLocalSurface();
    if(reuseValid[tile]!=0u) chosen=reuseSurface;
    RenderPixel(id,0.0,chosen);
}
