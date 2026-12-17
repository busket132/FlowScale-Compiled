"""CPU reference for neural_align.hlsl. Optional --pair path/to/segment_0001."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import probe_v29 as P
import probe_v30 as V

def choose(a,b):
    A,B=a[32],b[32]
    h,w=A.shape[-2:]
    r=min(16,max(10,(w+4)//5))
    q=torch.arange(-r,r+1)
    valid=(2*q.abs()[:,None]<=h-4)&(2*q.abs()[None,:]<=w-4)
    area=(h-4-q.abs()[:,None])*(w-4-q.abs()[None,:])
    scores=F.conv2d(B[:,:,2:-2,2:-2].contiguous(),A[:,:,2:-2,2:-2].contiguous(),padding=r)[0,0]
    idx=(scores/area.clamp_min(1)).masked_fill(~valid,-99).argmax()
    g=torch.tensor([idx%(2*r+1)-r,idx//(2*r+1)-r])*32
    if g.abs().max()<64: return [0,0],0.,False
    for k in (16,8,4):
        g=V.estimate(a[k],b[k],g,1,k)
    y,x=torch.meshgrid(torch.arange(32),torch.arange(64),indexing='ij')
    uv=.12+.76*(torch.stack([x,y],-1)[None]+.5)/torch.tensor([64,32])
    shift=g/torch.tensor([a[4].size(3)*8,a[4].size(2)*8])
    ok=(torch.minimum(uv,1-uv)>shift.abs()).all(-1)
    def cost(k,offset):
        def sample(t,u):
            return F.grid_sample(t,u*2-1,align_corners=False,padding_mode='border')
        return (sample(a[k],uv-offset)-sample(b[k],uv+offset)).square().sum(1)
    cg=.65*cost(4,shift)+.35*cost(8,shift)
    zero=cost(4,0)
    support=float(((cg+.04<zero)&(cg<.56)&ok).sum()/ok.sum().clamp_min(1))
    return g.tolist(),support,bool(g.abs().max()>=48 and support>=.25 and ok.sum()>=1024)

def features(net,x):
    levels={}
    for k in [2,4,8,16,32]:
        x=(F.avg_pool2d(x,2)*255).round()/255
        if k>=4: levels[k]=net.enc(x).half().float()
    return levels

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pair',type=Path)
    parser.add_argument('--weights',type=Path,default=Path(__file__).resolve().parents[1]/'src/neural/models/best.pt')
    args=parser.parse_args()
    torch.set_num_threads(3)
    net=P.load(args.weights,'cpu')
    tex=P.make_texture(7,True)
    a=features(net,tex[...,256:832,320:1344])
    for dx,dy in [(0,0),(16,0),(128,0),(-128,0),(192,48)]:
        b=features(net,tex[...,256-dy:832-dy,320-dx:1344-dx])
        g,s,on=choose(a,b)
        print((dx,dy),g,s,on)
        assert on==(abs(dx)>=64)
        if on: assert max(abs(g[0]-dx),abs(g[1]-dy))<=4
    b=features(net,P.make_texture(11,True)[...,256:832,320:1344])
    print('cut',choose(a,b))
    assert not choose(a,b)[2]
    if args.pair:
        import cv2
        def read(name):
            im=cv2.imread(str(args.pair/name))
            assert im is not None
            x=torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
            assert x.shape[-2:]==(1440,2560), "reference expects 1440p"
            # mode 15: four bilinear taps along each axis for a 5x5 footprint.
            uv=F.affine_grid(torch.eye(2,3)[None],(1,3,288,512),align_corners=False)
            x=sum(F.grid_sample(x,uv+torch.tensor([i/1024,j/576]),align_corners=False,
                                padding_mode='border')
                  for j in (-1.5,-.5,.5,1.5) for i in (-1.5,-.5,.5,1.5))/16
            x=(x*255).round()/255
            levels={}
            for k in (4,8,16,32):
                x=(F.avg_pool2d(x,2)*255).round()/255
                levels[k]=net.enc(x).half().float()
            return levels
        g,s,on=choose(read('source_A.bmp'),read('source_B.bmp'))
        print('40% reference 1024x576',g,'screen 1440p', [v*2.5 for v in g], 'support',s,'active',on)
if __name__=='__main__': main()
