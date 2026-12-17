"""Experimental, read-only x2 test for v29 FlowCorrSynth.
Place beside probe_v29.py and v29 train_triplets.py. Run python probe_v30.py.
Use --real to also check cached triplets with check_v29.py in this folder.
The test compares a hard A/B v29 reference with coarse motion selection before
one b32..b2 pass. Only the image pair and encoder are passed to the predictor.
No model writes, no RGB crossfade. This is a PyTorch prototype, not HLSL.
"""
import argparse
import math
from pathlib import Path
import torch
import torch.nn.functional as F
import probe_v29 as P
import train_triplets as T

H, W, S = P.H, P.W, P.S

def up(x, size):
    return F.interpolate(x.float(), size=size, mode='bilinear', align_corners=False)

def mov(x, offset):
    """Sample one tensor in its own pixel units."""
    return T.warp(x,offset.reshape(1,2,1,1).float())

def estimate(fa,fb,base,radius,step,local=False):
    """Pool votes of matching 8D neural descriptors. No RGB block matching."""
    h,w=fa.shape[-2:]
    v=torch.arange(-radius,radius+1,device=fa.device)
    dy,dx=torch.meshgrid(v,v,indexing='ij')
    candidates=base[None]+torch.stack([dx,dy],-1).reshape(-1,2)*step
    # Compare descriptors on the same valid interior for all nearby offsets.
    bound=candidates.abs().amax(dim=0)//step
    mx,my=int(bound[0])+2,int(bound[1])+2
    if h<=2*my+2 or w<=2*mx+2:
        return base
    x=torch.arange(mx,w-mx,device=fa.device)
    y=torch.arange(my,h-my,device=fa.device)
    rx=x[None,None,:]+(candidates[:,0,None,None]//step)
    ry=y[None,:,None]+(candidates[:,1,None,None]//step)
    a=fa[0,:,my:h-my,mx:w-mx]
    b=fb[0,:,ry,rx]
    cost=(a[:,None]-b).square().sum(0)
    # A local motion should have a coherent patch of support. At the first
    # local scale the dominant fast motion lies outside the candidate window.
    votes=F.avg_pool2d(cost[:,None],3,1) if local else cost
    score=(1.0/(0.12+votes)).flatten(1).mean(1)
    return candidates[score.argmax()]

def pair_cost(a,b,offset,step):
    a=mov(a,-offset/(2*step))
    b=mov(b, offset/(2*step))
    return (a-b).square().sum(1,keepdim=True)

def choose(sa,sb,proposal=None):
    """Estimate two reference frames. Return A-to-B shifts in network pixels."""
    a,b=sa[1],sb[1]
    g=P.global_shift(a[32],b[32]) if proposal is None else proposal
    z=torch.zeros_like(g)
    empty=a[4][:,:1]*0
    # Preserve the pretrained network on ordinary motion.
    if int(g.abs().amax())<64:
        return z,z,empty
    l=estimate(a[16],b[16],z,3,16,True)
    g=estimate(a[16],b[16],g,1,16)
    for k in (8,4):
        g=estimate(a[k],b[k],g,1,k)
        l=estimate(a[k],b[k],l,1,k,True)
    # Separate local and dominant reference frames in midpoint coordinates.
    # Each candidate is tested at its own two projections, not at screen p.
    gl=[]; ll=[]
    for k in (8,4):
        gl.append(pair_cost(a[k],b[k],g.float(),k))
        ll.append(pair_cost(a[k],b[k],l.float(),k))
    cg=.35*up(gl[0],gl[1].shape[-2:])+.65*gl[1]
    cl=.35*up(ll[0],ll[1].shape[-2:])+.65*ll[1]
    # Reject an unsupported dominant translation (e.g. scene change).
    # These are experimental fixed thresholds, independent of all GT.
    cz=(a[4]-b[4]).square().sum(1,keepdim=True)
    crop=(...,slice(16,-16),slice(42,-42))
    preferred=((cg+.04<cz)&(cg<.56))[crop].float().mean()
    if float(preferred)<.25:
        return z,z,empty
    # Require positive support to avoid static-locking a uniform wall.
    evidence=(torch.minimum(cg,torch.full_like(cg,.56))-cl-.03).clamp(-.55,.55)
    local=F.avg_pool2d(evidence,3,1,1,count_include_pad=False)>0
    return g,l,local.float()

def reindex(side,sign,g,l,mask):
    """Use cached RGB/feature levels, with one discrete reference per pixel."""
    out=({}, {})
    for k in P.LEVELS:
        ref=up(mask,side[0][k].shape[-2:])>=.5
        offset=torch.where(ref,l[None,:,None,None],g[None,:,None,None]).float()*(sign/(2*k))
        for i in (0,1):
            if k in side[i]:
                out[i][k]=T.warp(side[i][k],offset)
    return out

def hide_occluded(sa,sb,g,l,mask):
    # At midpoint p, the A tap for background G is p - G/2. The same
    # position reprojected to the secondary layer at midpoint is p + (L-G)/2.
    # In a one-sided occlusion, give the residual network the visible tap
    # for both inputs. Final output always comes from the original pair.
    for k in P.LEVELS:
        ref=up(mask,sa[0][k].shape[-2:])
        delta=(l-g).float()/(2*k)
        ha=mov(ref,delta)>.5
        hb=mov(ref,-delta)>.5
        single=(ha!=hb)&(ref<.5)
        for i in (0,1):
            if k in sa[i]:
                a,b=sa[i][k],sb[i][k]
                sa[i][k]=torch.where(single&ha,b,a)
                sb[i][k]=torch.where(single&hb,a,b)

def predict(net,sa,sb,changed,out_hw=(H,W),selection=None):
    z=torch.zeros(2,dtype=torch.long,device=sa[0][2].device)
    if changed:
        g,l,mask=selection if selection is not None else choose(sa,sb)
    else:
        g,l,mask=z,z,sa[1][4][:,:1]*0
    if bool(g.any()):
        sa,sb=reindex(sa,-1,g,l,mask),reindex(sb,1,g,l,mask)
        hide_occluded(sa,sb,g,l,mask)
    # Capture the final b2 logit for the v29 synthesis head. This executes the
    # neural pyramid exactly once for this candidate (once more for baseline).
    logits=[]
    def record(module,args,out):
        logits.append(args[0][:,16:17]+out[:,4:5])
    hook=net.b2.register_forward_hook(record)
    try:
        p=P.motion(net,sa,sb)[-1]
    finally:
        hook.remove()
    hw=sa[0][4].shape[-2:]
    f=up(p,hw)*.5
    wa=T.warp(sa[0][4],f[:,:2])
    wb=T.warp(sb[0][4],f[:,2:])
    ea=T.warp(sa[1][4],f[:,:2])
    eb=T.warp(sb[1][4],f[:,2:])
    occ=T.smoothstep_t(.03,.14,(wa-wb).abs().mean(1,keepdim=True))
    syn=net.synth(torch.cat([wa,wb,ea,eb,up(logits[0],hw).sigmoid(),occ],1))
    logit=up(logits[0]+up(syn[:,:1],p.shape[-2:]),out_hw)
    local=up(mask,out_hw)>=.5
    scale=p.new_tensor([out_hw[1]/W,out_hw[0]/H])
    g,l=g*scale,l*scale
    move=torch.where(local,l[None,:,None,None],g[None,:,None,None]).float()
    # Upsample only the residual. Keep the two large shifts separate.
    flow=up(p,out_hw)*2*scale.repeat(2)[None,:,None,None]+.5*torch.cat([-move,move],1)
    return flow,logit,local,g,l

def render(a,b,result):
    H,W=a.shape[-2:]
    flow,logit,local,g,l=result
    fa,fb=flow[:,:2],flow[:,2:]
    choose_a=logit>=0
    # If exactly one background projection lands on a detected foreground
    # point, the other projection is preferable. No GT or raw RGB test.
    if bool(g.any()):
        half=l[None,:,None,None].float()*.5
        hit_a=T.warp(local.float(),fa+half)>.5
        hit_b=T.warp(local.float(),fb-half)>.5
        choose_a=torch.where((~local)&(hit_a!=hit_b),hit_b,choose_a)
    y,x=torch.meshgrid(torch.arange(H,device=a.device),torch.arange(W,device=a.device),indexing='ij')
    xy=torch.stack([x,y],0)[None]
    def valid(vec):
        uv=xy+vec
        return ((uv>=0)&(uv<=a.new_tensor([W-1,H-1])[None,:,None,None])).all(1,keepdim=True)
    va,vb=valid(fa),valid(fb)
    choose_a=torch.where(va!=vb,va,choose_a)
    return torch.where(choose_a,T.warp(a,fa),T.warp(b,fb))

def scene(seed,bg,fg,kind,dev):
    """GT only for reporting. All shifts use whole pixels on the virtual canvas."""
    y,x=torch.meshgrid(torch.arange(H,device=dev),torch.arange(W,device=dev),indexing='ij')
    x,y=x-W//2,y-H//2
    if kind=='classic':
        tex=P.make_texture(seed,False).to(dev)*.46+.54
        obj=P.make_texture(seed+100,False).to(dev)[...,:W]*.46
        top=0
    else:
        tex=P.make_texture(seed,True).to(dev)
        obj=P.make_texture(seed+100,True).to(dev)[...,160:160+H,320:320+W]
        top=160
    d=round(bg*S)
    f=round(fg*S)
    assert d%2==0 and f%2==0
    def shape(xx):
        if kind=='classic':
            return (xx.abs()<224)&(y.abs()<144)
        if kind=='pan':
            return torch.zeros_like(xx,dtype=torch.bool)
        return (((xx-112)/211).square()+((y+70)/132).square()<1)
    def frame(t):
        delta=f*t//2
        m=shape(x-delta)
        idx=320-d*(t+1)//2
        image=torch.where(m,obj.roll(delta,-1),tex[...,top:top+H,idx:idx+W])
        return image
    def dilate(m,r):
        q=F.max_pool2d(m.float()[None,None],(2*r+1,1),1,(r,0))
        return F.max_pool2d(q,(1,2*r+1),1,(0,r))[0,0]>.5
    front=shape(x)
    if kind=='classic':
        fg_roi=(x.abs()<200)&(y.abs()<120)
        bg_roi=((x.abs()<W//2-180)&(y.abs()<H//2-80)&
                ((x.abs()>224+abs(d)//2+24)|(y.abs()>144+24)))
    else:
        fg_roi=~dilate(~front,24)
        bg_roi=(x.abs()<W//2-180)&(y.abs()<H//2-80)&(~front)
        for t in (-1,1):
            bg_roi &= ~shape(x+(d-f)*t//2)
    edge=dilate(front,8)&dilate(~front,8)
    occ=(~front)&(shape(x+(d-f)//2)^shape(x-(d-f)//2))
    clean=(x.abs()<W//2-180)&(y.abs()<H//2-80)
    return frame(-1),frame(1),frame(0),(fg_roi,bg_roi,edge,occ,clean)

def evaluate(a,b,gt,rois,bg,fg,result):
    flow,_,local,g,l=result
    fg_roi,bg_roi,edge,occ,clean=rois
    pred=render(a,b,result)
    err=(pred-gt).abs().mean(1)[0]
    def med(region,d):
        v=flow[0,:,region].reshape(2,2,-1)/S
        truth=v.new_tensor([[-d/2,0],[d/2,0]])[...,None]
        return (v-truth).norm(dim=1).median()
    def avg(reg):
        return err[reg].mean()
    return torch.stack([med(bg_roi,bg),med(fg_roi,fg),avg(edge),avg(occ),avg(clean),
                        g[0]/S,l[0]/S,local[0,0].float().mean()*100])

def real_pairs(net,dev,data,limit):
    """Match the screen fraction and grid of the synthetic probe for real pairs.
    Only source frames are resized for the encoder and residual pyramid.
    Hard source selection, RGB warping and GT errors use native cache resolution.
    """
    import numpy as np
    import check_v29 as C
    mm,count=C.read_validation(data,limit)
    print('Real pairs: virtual network input 1536x864, hard warp and metrics at native size.')
    print('Compare base and test within this run. Geometry differs from check_v29.py.')
    if mm.shape[3]*H!=mm.shape[2]*W:
        raise ValueError('This experiment expects a 16:9 cache.')
    stats=[]; used=[]; coarse=0
    for i in range(count):
        raw=torch.from_numpy(np.array(mm[i],copy=True)).to(dev)
        a,gt,b=raw.permute(0,3,1,2).flip(1).float().div_(255).split(1)
        hw=gt.shape[-2:]
        sa,sb=P.features(net,up(a,(H,W))),P.features(net,up(b,(H,W)))
        proposal=P.global_shift(sa[1][32],sb[1][32])
        coarse+=int(int(proposal.abs().amax())>=64)
        sel=choose(sa,sb,proposal)
        active=bool(sel[0].any())
        ref=render(a,b,predict(net,sa,sb,False,hw))
        pred=render(a,b,predict(net,sa,sb,True,hw,sel)) if active else ref
        gx=F.pad(gt.diff(dim=3).abs().mean(1,keepdim=True),(0,1,0,0))
        gy=F.pad(gt.diff(dim=2).abs().mean(1,keepdim=True),(0,0,0,1))
        edge=F.max_pool2d(torch.maximum(gx,gy),3,1,1).squeeze(1)>.08
        stats.append(torch.stack([C.metrics(x,gt,edge) for x in (ref,pred)]))
        used.append(active)
        if (i+1)%50==0:
            print(f'Processed {i+1}/{count}  active={sum(used)}',flush=True)
    stats=torch.stack(stats).cpu()
    if not torch.isfinite(stats).all():
        raise ValueError('Non-finite real-frame metric')
    print(f'Large b32 proposals: {coarse}/{count}. Active pairs: {sum(used)}/{count}')
    for name,subset in [('all',stats),('active',stats[torch.tensor(used)])]:
        if not len(subset):
            continue
        for tag,(err,edges,ne,npx) in zip(('base','test'),subset.sum(0).tolist()):
            e=f'{edges/ne:.6f}' if ne else 'n/a'
            print(f'{name:>6} {tag:>4}   hard_MAE={err/npx:.6f}  edge_MAE={e}')
    if any(used):
        ids=torch.tensor([i for i,u in enumerate(used) if u])
        mae=stats[ids,:,0]/stats[ids,:,3]
        diff=mae[:,1]-mae[:,0]
        print(f'Active pairs: improved={int((diff<0).sum())} worse={int((diff>0).sum())}'
              f'  p95(test-base)={torch.quantile(diff,.95):+.6f}')
        top=diff.argsort(descending=True)
        for j in top[diff[top]>0][:5]:
            print(f'  regression at cache index {int(ids[j])}: {diff[j]:+.6f}')
    else:
        print('No pairs triggered alignment. Real-data benefit is inconclusive.')


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt',type=Path,default=Path('runs/flowmask_v6_full/best.pt'))
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,11,42])
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--real',action='store_true',help='Also evaluate the v29 validation cache')
    parser.add_argument('--data',type=Path,default=Path('dataset_triplets_v6'))
    parser.add_argument('--limit',type=int,default=0,help='Limit validation pairs. 0 = full split')
    args=parser.parse_args()
    if args.limit<0:
        parser.error('--limit must be >=0')
    dev=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    torch.set_num_threads(3)
    if dev.type=='cuda':
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    net=P.load(args.ckpt,dev)
    print(f'{dev} {args.ckpt} b32={net.b32_in_ch} seeds={args.seeds}')
    print('Each consecutive pair is baseline / experimental. BG, FG are median EPE in screen px.')
    print('Gx,Lx = dominant and secondary horizontal shift. local% = area assigned to L.')
    print('RGB MAE in [0,1] on edge band, one-sided occlusion and central crop. Means across seeds.')
    print('case      bg   fg   run      BG      FG    edge     occ   frame      Gx      Lx   local%')
    cases=[('classic',320,0),('moving',350,-40)]
    if not args.quick:
        cases=[('classic',160,0),('classic',320,0),('classic',480,0),
               ('equal',350,0),('moving',350,-40),('moving',480,60),
               ('moving',300,-100),('pan',40,0),('pan',320,0),('pan',400,0)]
    for kind,bg,fg in cases:
        rows=[]
        for seed in args.seeds:
            a,b,gt,rois=scene(seed,bg,fg,kind,dev)
            sa,sb=P.features(net,a),P.features(net,b)
            rows.append(torch.stack([evaluate(a,b,gt,rois,bg,fg,predict(net,sa,sb,c))
                                     for c in (False,True)]))
        for tag,v in zip(('base','test'),torch.stack(rows).mean(0).cpu().tolist()):
            def fmt(x,i):
                if math.isnan(x) and kind=='pan' and i in (1,2,3):
                    return '     n/a'
                if not math.isfinite(x):
                    raise ValueError(f'Non-finite result in {kind} {bg} {fg} metric {i}')
                return f'{x:8.4f}' if 2<=i<=4 else f'{x:8.2f}'
            print(f'{kind:8} {bg:4} {fg:4} {tag:>5} '+''.join(fmt(x,i) for i,x in enumerate(v)),flush=True)

    if args.real:
        real_pairs(net,dev,args.data,args.limit)

if __name__=='__main__':
    main()
