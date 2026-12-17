"""CPU approximation of midpoint layer selection. Requires a Guard dump, not a GT frame."""
import re
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
import cv2
import probe_v29 as P
import probe_v30 as V

@torch.inference_mode()
def check(folder, net):
    metadata = dict(re.findall(r'(\w+)=([^\s]+)', (folder/'neural_pair.txt').read_text()))
    if metadata['alignment_active'] != '1' or metadata['performance']!='0':
        raise ValueError('Expected accepted alignment, Performance off')
    def read(name):
        x=cv2.imread(str(folder/(name+'.bmp')))
        return torch.from_numpy(x[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
    a,b=read('source_A'),read('source_B')
    w2,h2=map(int,metadata['grid'].split('x'))
    V.H,V.W=2*h2,2*w2
    g=torch.tensor([round(float(metadata['proposal_x_px'])*V.W/a.shape[-1]),
                    round(float(metadata['proposal_y_px'])*V.H/a.shape[-2])])
    size=h2//2,w2//2
    sa,sb=[P.features(net,V.up(x,(V.H,V.W))) for x in (a,b)]
    old=(V.up(read('alignment')[:,:1],size)>.5).float()
    y,x=torch.meshgrid(torch.arange(size[0]),torch.arange(size[1]),indexing='ij')
    xy=torch.stack([x,y])[None]
    def ok(f):
        return ((xy+f>=0)&(xy+f<=torch.tensor([size[1]-1,size[0]-1])[None,:,None,None])).all(1,keepdim=True)
    def run(align,lean=False):
        hook=net.b2.register_forward_hook(lambda mod,inp,out: torch.zeros_like(out)) if lean else None
        try:
            r=V.predict(net,sa,sb,align,size,(g,g*0,old*0))
        finally:
            if hook: hook.remove()
        fa,fb=r[0].chunk(2,1)
        def cost(i):
            d=P.T.warp(sa[i][4],fa)-P.T.warp(sb[i][4],fb)
            return d.square().sum(1,keepdim=True) if i else d.abs().mean(1,keepdim=True)
        rgb=cost(0)
        return cost(1).clamp(max=.65)+2*rgb.clamp(max=.18),rgb,ok(fa)&ok(fb)
    cg,rg,both=run(True)
    for lean in [False,True]:
        cn,rn,valid=run(False,lean)
        vote=torch.where(both,torch.where(valid,cg-cn,-.25),0.)
        new=old*(F.avg_pool2d(F.pad(vote,[4]*4,mode='replicate'),9,1)>.055).float()
        def metric(m):
            return round(float((m*rn+(1-m)*rg)[both].mean()*255),3)
        print(folder,'lean',lean,'local %',round(float(old.mean()*100),2),round(float(new.mean()*100),2),
              'b4 disagreement /255',metric(old),metric(new))
if __name__=='__main__':
    torch.set_num_threads(3)
    model=P.load(Path(__file__).resolve().parents[1]/'src/neural/models/best.pt','cpu')
    for folder in sys.argv[1:]:
        check(Path(folder),model)
