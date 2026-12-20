"""Diagnostic only. CPU FP32 with FP16-rounded weights. Midpoint, 80% flow.
Isolates d4, bilinear warp and static guard. No boundary candidate selection.
All test scenes move, no HUD. Positive dx means motion to the right from A to B.
"""
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
import train_triplets as t

def resize(img, shape):
    return F.interpolate(img, size=shape, mode="bilinear", align_corners=False)

def guard(a,b,wa,wb,flow):
    static = (a-b).abs().amax(1,keepdim=True)
    disagree = torch.maximum((a-wa).abs(),(b-wb).abs()).amax(1,keepdim=True)
    mag = flow.reshape(1,2,2,*a.shape[-2:]).norm(dim=2).amax(1,keepdim=True)
    return ((1-t.smoothstep_t(.012,.045,static))*t.smoothstep_t(.035,.110,disagree)
            *t.smoothstep_t(.50,1.50,mag))

def predict(model,a,b):
    h,w=a.shape[-2:]
    shape=(h*4//5,w*4//5)
    fa=model.enc(resize(a,shape))
    fb=model.enc(resize(b,shape))
    na,nb=map(t.l2_norm_feat,(fa[-1],fb[-1]))
    def time_plane(x):
        return torch.full_like(x[:,:1],.5)
    init=[fa[-1],fb[-1]]+[t.local_corr(na,nb,d) for d in (1,2,4,8)]+[time_plane(na)]
    o=model.d32(torch.cat(init,1))
    p,z=o[:,:5],o[:,5:]
    for i,block in [(2,model.d16),(1,model.d8),(0,model.d4)]:
        size=fa[i].shape[-2:]
        p=t.flow_upsample_ratio(p,size)
        u,v=p[:,:2],p[:,2:4]
        parts=[t._warp_hlsl(fa[i],u),t._warp_hlsl(fb[i],v),resize(z,size),p,time_plane(p)]
        if i==2:
            parts.append(t.local_corr_warped_hlsl(fa[i],fb[i],u,v))
        o=block(torch.cat(parts,1))
        p,z=p+o[:,:5],o[:,5:]
    ca=t.sample_rgb_at_quarter_hlsl(a,p[:,:2])
    cb=t.sample_rgb_at_quarter_hlsl(b,p[:,2:4])
    syn=model.synth(torch.cat([ca,cb,(ca-cb).abs(),p[:,:4]*.1,p[:,4:],z],1))
    mask=resize(p[:,4:]+syn[:,:1],(h,w)).sigmoid()
    res=resize(.25*syn[:,1:].tanh(),(h,w))
    flow=resize(p[:,:4],(h,w))*5
    wa=t._warp_hlsl(a,flow[:,:2])
    wb=t._warp_hlsl(b,flow[:,2:])
    err=(wa-wb).abs().mean(1,keepdim=True)
    gate=t.smoothstep_t(.02,.10,err)*(1-t.smoothstep_t(.24,.45,err))
    out=(mask*wa+(1-mask)*wb+res*gate).clamp(0,1)
    lock=guard(a,b,wa,wb,flow)
    return flow,out,out.lerp((a+b)*.5,lock),lock

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt',type=Path,default=Path(__file__).resolve().parents[1]/'src/neural/models/best.pt')
    args=parser.parse_args()
    torch.set_num_threads(2)
    model=t.FlowFastNet().eval()
    model.load_state_dict(torch.load(args.ckpt,map_location='cpu',weights_only=True)['state'])
    model.half().float()
    h,w=360,640
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    torch.manual_seed(1223)
    def noise(s):
        return resize(torch.rand(1,3,h//s,w//s),(h,w))
    texture=.55*noise(13)+.30*noise(4)+.15*noise(1)
    tile=texture[:,:,:,:16].repeat(1,1,1,w//16)
    lines=(x-6*torch.sin(y/36)-.2*y).remainder(23)
    strand=(x-6*torch.sin(y/36)-.2*(y-h/2)-w/2).abs()<.5
    print("scene dx_AB MAE_preHUD MAE_postHUD lock_fraction oracleHUD_MAE flow_p50 flow_p95 over1.5x")
    for name,gt in [('control',texture),('weak16',.35*tile+.65*texture),
                    ('repeat16',.90*tile+.10*texture),('single1',texture.masked_fill(strand,.10))]+[
            ('line'+str(k),(.58+.27*texture).masked_fill(lines<k,.10)) for k in (1,2,4)]:
        roi=(x>=80)&(x<w-80)&(y>=60)&(y<h-60)
        if name=='single1':
            roi &= strand
        if name.startswith('line'):
            roi &= lines<int(name[4:])
        for half in (3,5,9):
            a,b=gt.roll(-half,-1),gt.roll(half,-1)
            f,out,post,lock=predict(model,a,b)
            exact=torch.zeros_like(f)
            exact[:,0],exact[:,2]=-half,half
            oracle=gt.lerp(.5*(a+b),guard(a,b,gt,gt,exact))
            def mae(o):
                return (o-gt).abs()[...,roi].mean().item()
            dx=(f[:,2]-f[:,0])[:,roi]
            print(name,2*half,*(f'{v:.4f}' for v in (mae(out),mae(post),
                  (lock[...,roi]>.5).float().mean(),mae(oracle),dx.median(),dx.quantile(.95),
                  (dx>3*half).float().mean())))
if __name__=='__main__':
    main()
