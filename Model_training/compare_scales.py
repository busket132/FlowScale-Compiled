"""Read-only scale test for FlowScale v29 (synth, 6 scales).
Keep beside probe_v29.py, train_triplets.py and extract_triplets.py.
Run python compare_scales.py for current v6. Add --b PATH to compare a pilot
and --video PATH for a held-out 16:9 video (>=1536x864, preferably 60 fps).
Does not train, write files, apply the v30 heuristic or simulate HLSL sampling.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import probe_v29 as P

SIZES = ((360,640),(576,1024),(864,1536))
SHIFTS = (40,80,120,160,240,320,480)

def synthetic(models,dev,seeds):
    # Generate each original pair once. Resolution changes both the apparent
    # displacement in grid cells and the spatial frequencies seen by the net.
    errors = torch.zeros(len(models),len(SHIFTS),len(SIZES),device=dev)
    for seed in seeds:
        tex = P.make_texture(seed,False).to(dev)
        for k,hw in enumerate(SIZES):
            def resize(x):
                if hw==(P.H,P.W):
                    return x
                return F.interpolate(x,size=hw,mode='bilinear',align_corners=False,antialias=True)
            a = resize(tex[...,320:])
            sides = [P.features(m,a) for m in models]
            for i,dx in enumerate(SHIFTS):
                d = round(dx*P.S)
                b = resize(tex[...,320-d:320-d+P.W])
                for j,model in enumerate(models):
                    p = P.motion(model,sides[j],P.features(model,b))[-1]
                    # Return each field to the same virtual 1536x864 canvas.
                    flow = F.interpolate(p,(P.H,P.W),mode='bilinear',align_corners=False)
                    flow = flow*(2*P.W/hw[1])
                    errors[j,i,k] += P.score(flow,flow.new_tensor([dx,0]))
    if not torch.isfinite(errors).all():
        raise ValueError('Non-finite synthetic output')
    print('Synthetic translation. Mean of central median endpoint errors, screen px.')
    print('Same three resolutions for each model. Lower is better. Seeds',seeds)
    print('model  shift' + ''.join(f'{str(w)+"x"+str(h):>12}' for h,w in SIZES))
    for label,table in zip('AB',(errors/len(seeds)).cpu().tolist()):
        for dx,row in zip(SHIFTS,table):
            print(f'{label:>5} {dx:6}'+''.join(f'{v:12.2f}' for v in row))

def get_windows(path,windows):
    from extract_triplets import is_valid_triplet
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video {path}')
        w,h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
        if w<P.W or h<P.H or w*9!=h*16:
            raise ValueError(f'Need 16:9 source >=1536x864. Got {w}x{h}.')
        print(f'Held-out source {w}x{h}, {cap.get(cv2.CAP_PROP_FPS):.2f} fps. Evaluating at 1536x864.')
        for i in range(windows):
            gap = 1 + i%3
            frames = []
            for t in range(12):
                if not cap.grab():
                    return
                if t in (0,gap,2*gap):
                    ok,fr = cap.retrieve()
                    if not ok:
                        raise ValueError('Video decode failed')
                    frames.append(cv2.resize(fr,(P.W,P.H),interpolation=cv2.INTER_AREA))
                if t==2*gap and is_valid_triplet(*frames,.008,.10*(1+.35*(gap-1))):
                    yield gap,frames
    finally:
        cap.release()

def heldout(models,dev,path,windows):
    # Same triplets, same edge mask, same source resolution for both models.
    rows = []
    gaps = []
    for gap,frames in get_windows(path,windows):
        arr = torch.from_numpy(np.stack(frames)).to(dev)
        a,gt,b = arr.permute(0,3,1,2).flip(1).float().div_(255).split(1)
        gx = F.pad(gt.diff(dim=3).abs().mean(1,keepdim=True),(0,1,0,0))
        gy = F.pad(gt.diff(dim=2).abs().mean(1,keepdim=True),(0,0,0,1))
        edge = F.max_pool2d(torch.maximum(gx,gy),3,1,1)>0.08
        scores = []
        for model in models:
            _,_,_,wa,wb,logit = model(a,b,a.new_tensor([.5]),return_aux=True)
            err = (torch.where(logit>=0,wa,wb)-gt).abs().mean(1,keepdim=True)
            scores.append(torch.stack([err.mean(),(err*edge).sum(),edge.sum().float()]))
        rows.append(torch.stack(scores))
        gaps.append(gap)
        if len(rows)%25==0:
            print(f'Accepted {len(rows)} triplets',flush=True)
    if not rows:
        raise ValueError('No valid triplets. Check the source, motion and length.')
    scores = torch.stack(rows).double().cpu()
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite validation output')
    print('Held-out hard source selection, no RGB residual. GT edges use threshold 0.08.')
    for gap in (0,1,2,3):
        data = scores if gap==0 else scores[torch.tensor(gaps)==gap]
        if len(data)==0:
            continue
        tag = f'gap={gap}' if gap else 'all  '
        for label,s in zip('AB',data.transpose(0,1)):
            e = float(s[:,1].sum()/s[:,2].sum()) if s[:,2].sum()>0 else float('nan')
            print(f'{tag} n={len(data):3d} {label} hard_MAE={s[:,0].mean():.6f}  edge_MAE={e:.6f}')
        if len(models)==2:
            delta = data[:,1,0]-data[:,0,0]
            print(f'  B improved={int((delta<0).sum())} worse={int((delta>0).sum())} p95(B-A)={torch.quantile(delta,.95):+.6f}')

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a',type=Path,default=Path('runs/flowmask_v6_full/best.pt'))
    parser.add_argument('--b',type=Path)
    parser.add_argument('--video',type=Path,help='A separate 16:9 gameplay clip not used by either checkpoint')
    parser.add_argument('--windows',type=int,default=120,help='Test up to this many windows of 12 frames from the start')
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,11,42])
    parser.add_argument('--cpu',action='store_true')
    args = parser.parse_args()
    if args.windows<1:
        parser.error('Use --windows >=1')
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    dev = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    if dev.type=='cuda':
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    models = []
    for name,p in zip('AB',[args.a,args.b]):
        if p is not None:
            models.append(P.load(p,dev))
            print(f'{name} {p} b32={models[-1].b32_in_ch} {dev}',flush=True)
    synthetic(models,dev,args.seeds)
    if args.video:
        heldout(models,dev,args.video,args.windows)

if __name__=='__main__':
    main()
