"""Read-only movement probe for 6-scale v29 FlowCorrSynth (28, 37 or 46 inputs).

Put this file next to v29 train_triplets.py. Run python probe_v29.py.
No dataset, training, file writes or use of the target shift in inference.
The full-screen translation experiment tests the neural motion field only.
It does not test HLSL, the final renderer, scene changes or local occlusions.
"""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import train_triplets as T

H, W, S = 864, 1536, 0.60
LEVELS = (32, 16, 8, 4, 2)

def load(ckpt, dev):
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["state"]
    n = state["b32.net.0.weight"].shape[1]
    if n not in (28, 37, 46):
        raise ValueError(f"Unexpected b32 width {n}")
    net = T.FlowCorrSynth(state["b32.net.0.bias"].numel(), 6,
                          state["b2.net.0.bias"].numel(), b32_in_ch=n)
    net.load_state_dict(state, strict=True)
    return net.eval().to(dev)

def make_texture(seed, extra):
    """Match check_v29.py exactly in the standard suite."""
    rng = torch.Generator().manual_seed(seed)
    h, w = (H+320, W+640) if extra else (H, W+320)
    x = sum(amp*F.interpolate(torch.randn(1,3,h//k,w//k,generator=rng),
                              size=(h,w), mode="bilinear", align_corners=False)
            for k,amp in ((1,.04),(3,.08),(9,.1),(27,.12),(81,.16)))
    return (x+.45).clamp(0,1)

def features(net, im):
    rgb, enc = {}, {}
    for step in reversed(LEVELS):
        im = F.avg_pool2d(im,2)
        rgb[step] = im
        if step >= 4:
            enc[step] = net.enc(im)
    return rgb, enc

def global_shift(fa, fb, radius=10):
    """Mean correlation of trained encoder features on valid overlap.
    Integer b32 displacement only. No known motion or RGB search is used.
    """
    a,b = fa[:,:,2:-2,2:-2],fb[:,:,2:-2,2:-2]
    h,w = a.shape[-2:]
    offsets = torch.arange(-radius, radius+1, device=a.device)
    area = (h-offsets.abs())[:,None] * (w-offsets.abs())[None,:]
    # Kernel A at location (dy,dx) compares A(p) with B(p+delta).
    score = F.conv2d(b.contiguous(), a.contiguous(), padding=radius)[0,0] / area
    idx = score.argmax()
    return torch.stack([offsets[idx % len(offsets)],offsets[idx // len(offsets)]])*32

def translated(im, offset):
    x = (torch.arange(W,device=im.device)+offset[0]).clamp(0,W-1)
    y = (torch.arange(H,device=im.device)+offset[1]).clamp(0,H-1)
    return im.index_select(2,y).index_select(3,x)

def motion(net, side_a, side_b, mode="normal", global_xy=None):
    """v29 through b2, stopping before synth. All offsets are backward."""
    a, ea = side_a
    b, eb = side_b
    def time_map(x):
        return torch.full_like(x[:,:1],.5)
    x = [a[32], b[32], (a[32]-b[32]).abs(),time_map(a[32])]
    dilations = {28: (1,2), 37: (1,2,4), 46: (1,2,4,8)}
    for d in dilations[net.b32_in_ch]:
        c = T.local_corr(ea[32],eb[32],d)
        if mode=="no_far" and d>=4:
            c = torch.zeros_like(c)
        x.append(c)
    p = net.b32(torch.cat(x,dim=1))
    if mode=="prior":
        # Diagnostic. Keep the network's visibility logit but replace coarse motion.
        m = global_xy.to(p.dtype)/64.
        p[:,:4] = torch.cat([-m,m])[None,:,None,None]
    fields = [p[:,:4]]
    for k in (16,8,4,2):
        u = T.flow_upsample_ratio(p, a[k].shape[-2:])
        fa,fb = u[:,:2],u[:,2:4]
        inp = [a[k],b[k],T.warp(a[k],fa),T.warp(b[k],fb),u,time_map(a[k])]
        if k>2:
            inp.append(T.local_corr_warped(ea[k],eb[k],fa,fb))
        p = u + getattr(net, "b"+str(k))(torch.cat(inp,dim=1))
        fields.append(p[:,:4])
    return fields

def full(field):
    return F.interpolate(field, (H,W), mode="bilinear", align_corners=False)*2

def score(field, truth):
    vec = field[0,:,160:-160,240:-240].reshape(2,2,-1)/S
    ref = torch.stack([-truth,truth])[:,:,None]/2
    return (vec-ref).norm(dim=1).median()

def summarize(fields):
    # Median horizontal A->B motion in the same central region at each level.
    med = []
    for k,p in zip(LEVELS,fields):
        y,x = round(160/k),round(240/k)
        med.append((p[0,2,y:-y,x:-x]-p[0,0,y:-y,x:-x]).median()*k/S)
    return med

def aligned_prediction(net, a, b, g, native):
    # Integer input offsets. Original coordinates are restored once per source.
    half = g//2
    if not bool(g.any()):
        return native
    aa,bb = translated(a,-half),translated(b,half)
    result = full(motion(net,features(net,aa),features(net,bb))[-1])
    return result + torch.cat([-half,half])[None,:,None,None]

def layered(net,dev,seeds):
    # Static central object, bright moving background. Exclude an edge band
    # and all background points that would be occluded at either endpoint.
    y,x = torch.meshgrid(torch.arange(H,device=dev),torch.arange(W,device=dev),indexing="ij")
    x,y = x - W//2, y - H//2
    rect = (x.abs()<224)&(y.abs()<144)
    fg = (x.abs()<200)&(y.abs()<120)
    samples = []
    for seed in seeds:
        texture = make_texture(seed,False).to(dev)
        obj = make_texture(seed+100,False).to(dev)[...,:W]*.46
        samples.append((obj,texture*.46+.54))
    print("Stationary foreground, moving background. Median EPE averaged over seeds")
    print("   dx      gX   BG_base BG_aligned   FG_base FG_aligned")
    for dx in (160,320,480):
        d = round(dx*S)
        bg = ((x.abs()<W//2-180)&(y.abs()<H//2-80)&
              ((x.abs()>224+d//2+24)|(y.abs()>144+24)))
        rows = []
        for obj,texture in samples:
            a = torch.where(rect,obj,texture[...,320:])
            b = torch.where(rect,obj,texture[...,320-d:320-d+W])
            sa,sb = features(net,a),features(net,b)
            g = global_shift(sa[1][32],sb[1][32])
            pred = full(motion(net,sa,sb)[-1])
            aligned = aligned_prediction(net,a,b,g,pred)
            def median(field,mask,distance):
                vec = field[0,:,mask].reshape(2,2,-1)/S
                truth = vec.new_tensor([[-distance/2,0],[distance/2,0]])[...,None]
                return (vec-truth).norm(dim=1).median()
            rows.append(torch.stack([g[0]/S,median(pred,bg,dx),median(aligned,bg,dx),
                                     median(pred,fg,0),median(aligned,fg,0)]))
        values = torch.stack(rows).mean(0).cpu().tolist()
        print(f"{dx:5d} {values[0]:7.2f} {values[1]:9.2f} {values[2]:10.2f} {values[3]:9.2f} {values[4]:10.2f}",flush=True)

def point(net, a, b, sa, sb, truth, verify):
    g = global_shift(sa[1][32],sb[1][32])
    base = motion(net,sa,sb)
    pred = full(base[-1])
    if verify:
        _,fa,fb,*_ = net(a,b,a.new_tensor([.5]),return_aux=True)
        reference = torch.cat([fa,fb],dim=1)
        torch.testing.assert_close(pred,reference,atol=.002,rtol=1e-4)
    native = score(pred,truth)
    if net.b32_in_ch >= 37:
        ablate = score(full(motion(net,sa,sb,"no_far")[-1]),truth)
    else:
        ablate = native
    prior = score(full(motion(net,sa,sb,"prior",g)[-1]),truth)
    aligned = aligned_prediction(net,a,b,g,pred)
    return torch.stack([native,ablate,prior,score(aligned,truth),
                        g[0]/S,g[1]/S,*summarize(base)])

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt",type=Path,default=Path("runs/flowmask_v6_full/best.pt"))
    parser.add_argument("--extra",action="store_true",help="Additional off-grid, leftward and diagonal trials")
    parser.add_argument("--seeds",type=int,nargs="+",default=[7,11,42])
    parser.add_argument("--layers",action="store_true",help="Include static foreground stress test")
    parser.add_argument("--cpu",action="store_true")
    args = parser.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if dev.type=="cpu":
        torch.set_num_threads(3)
    else:
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
    net = load(args.ckpt,dev)
    print(f"v29 {args.ckpt}  b32={net.b32_in_ch}, device={dev}, seeds={args.seeds}",flush=True)
    print("All metrics in screen px. Mean of per-seed median endpoint errors.")
    print("base = v29 | noFar = b32 inputs 28+ zeroed | prior = global estimate replaces b32 flow")
    print("aligned = offset inputs first, predict residual movement, restore global offsets")
    print("gX,gY = rounded global motion from encoder. b32..b2 = native horizontal motion.")
    for extra in ([False,True] if args.extra else [False]):
        cases = ([(0,0),(300,0),(350,0),(400,0),(460,0),(500,0),(-350,0),
                  (-480,0),(300,120),(-400,-100)] if extra else
                 [(40,0),(160,0),(320,0),(480,0)])
        textures = [make_texture(seed,extra).to(dev) for seed in args.seeds]
        top = 160 if extra else 0
        pairs = []
        for tex in textures:
            a = tex[...,top:top+H,320:320+W]
            pairs.append((a,features(net,a)))
        print("   dx    dy |   base   noFar   prior aligned |      gX      gY |     b32     b16      b8      b4      b2")
        for i,(dx,dy) in enumerate(cases):
            dx0,dy0 = round(dx*S),round(dy*S)
            results = []
            for j,(tex,(a,sa)) in enumerate(zip(textures,pairs)):
                b = tex[...,top-dy0:top-dy0+H,320-dx0:320-dx0+W]
                assert b.shape==a.shape
                results.append(point(net,a,b,sa,features(net,b),a.new_tensor([dx,dy]),
                                     verify=(i==j==0 and not extra)))
            values = torch.stack(results).mean(0).cpu().tolist()
            if not all(abs(v)<1e7 for v in values):
                raise RuntimeError("Invalid prediction")
            groups = [''.join(f'{v:8.2f}' for v in group)
                      for group in (values[:4],values[4:6],values[6:])]
            print(f"{dx:5d} {dy:5d} |"+" |".join(groups),flush=True)

    if args.layers:
        layered(net,dev,args.seeds)

if __name__ == "__main__":
    main()
