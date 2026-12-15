"""Portable midpoint replay of wide_motion, prepare_motion and warp_fast, using captured
forward/reverse seeds. Tests motion recovery, not the new pyramid or GPU time.
Requires numpy, scipy, Pillow. Without arguments runs synthetic checks.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image

def smooth(a,b,x):
    t = np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

def length(x):
    return np.linalg.norm(x,axis=-1)

def positions(h,w):
    return (np.indices((h,w),dtype='f')[::-1].transpose(1,2,0)+.5)/[w,h]

def lookup(img,uv):
    h,w=img.shape[:2]
    xy=(uv*[w,h]-.5).transpose(2,0,1)[::-1]
    return np.stack([map_coordinates(c,xy,order=1,mode='nearest')
                     for c in img.transpose(2,0,1)],axis=2)

def quarter(im):
    x=im@np.array([.2126,.7152,.0722],dtype='f')
    for _ in range(2):
        h,w=x.shape
        x=np.rint(x[:h//2*2,:w//2*2].reshape(h//2,2,w//2,2).mean((1,3))*255)/255
    return x[:,:,None]

def wide_motion(a,b,h,w):
    # Grid shared between 4x4 blocks. Wider patches disambiguate small details.
    uv=positions((h+3)//4,(w+3)//4)
    def chain(im):
        y=im@np.array([.2126,.7152,.0722],dtype='f')
        levels=[]
        for _ in range(4):
            m,n=y.shape
            y=np.rint(y[:m//2*2,:n//2*2].reshape(m//2,2,n//2,2).mean((1,3))*255)/255
            levels.append(y)
        return levels
    motion=np.zeros_like(uv)
    for k,(old,new) in reversed(list(enumerate(zip(chain(a),chain(b))))):
        radius=8 if k==3 else 1
        scale=2**(k+1)
        m,n=old.shape
        xy=np.rint(uv*[n,m]-.5).astype(int)
        x,y=xy.transpose(2,0,1)
        base=np.rint(motion/scale).astype(int)
        best=np.full_like(x,1e4,dtype=float)
        bestd=np.zeros_like(base)
        def patch(image,xx,yy):
            return np.stack([image[(yy+j).clip(0,m-1),(xx+i).clip(0,n-1)]
                 for j in range(-2,3) for i in range(-2,3)])
        ref=patch(new,x,y)
        for j in range(-radius,radius+1):
            for i in range(-radius,radius+1):
                d=base+[i,j]
                u,v=x+d[:,:,0],y+d[:,:,1]
                err=abs(ref-patch(old,u,v)).mean(0)+.00003*(i*i+j*j)
                ok=(u>=0)&(u<n)&(v>=0)&(v<m)&(err<best)
                best[ok]=err[ok]
                bestd[ok]=d[ok]
        motion=bestd*scale
    return motion.astype('f')

def prepare(a,b,f,r,step):
    old,new=quarter(a),quarter(b)
    size=np.array(a.shape[:2][::-1])
    h,w=f.shape[:2]
    uv=positions(h,w)
    patch=[uv+.30*step*np.array([x,y])/size for y in range(-1,2) for x in range(-1,2)]
    cur=[lookup(new,p) for p in patch]
    def sad(d):
        return np.mean([abs(c-lookup(old,p+d))[:,:,0] for p,c in zip(patch,cur)],axis=0)
    still=sad(0)
    best=still.copy()
    field=np.zeros((h,w,3),dtype='f')
    field[:,:,2]=(still<=.008)
    wide=wide_motion(a,b,h,w)
    for i in range(10):
        x,y=i%3-1,i//3-1
        seed=np.roll(f,(-y,-x),axis=(0,1))
        if i==9:
            x=y=0
            seed[:,:,:2]=lookup(wide,uv)
            seed[:,:,2]=1
            seed[:,:,3]=0
        v=seed[:,:,:2]
        pos=uv+v/size
        valid=((pos>=0)&(pos<=1)).all(2)&(seed[:,:,3]<=1)&(still>.002)&(length(v)<=160)
        if x: valid[:,-1 if x>0 else 0]=False
        if y: valid[-1 if y>0 else 0]=False
        error=sad(v/size)
        lim=np.maximum(3,.22*length(v))
        fb=1-smooth(lim,2.5*lim,length(v+lookup(r,pos)[:,:,:2])) if r is not None else 1
        score=error+.008*(1-fb)+.003*(1-seed[:,:,2])+(.0015 if i not in (4,9) else 0)
        use=valid&(score<best)
        best[use]=score[use]
        confidence=(1-smooth(.035,.16,error))*smooth(0,.25,(still-score)/np.maximum(still,.02))*(.45+.55*fb)
        field[use,:2]=v[use]*confidence[use,None]
        field[use,2]=np.where(confidence>0,confidence,still<=.008)[use]
    return field

def render(a,b,grid,t,balanced=True,suppression=.5):
    h,w=a.shape[:2]
    size=np.array([w,h])
    output=np.empty_like(a)
    weights=np.empty((h,w),dtype='f')
    def diff(x,y):return abs(x-y)@np.array([.25,.625,.125],dtype='f')
    for start in range(0,h,96):
        sl=slice(start,min(h,start+96))
        uv=positions(sl.stop-start,w)
        uv[:,:,1]=(uv[:,:,1]*(sl.stop-start)+start)/h
        def get(pos):
            f=lookup(grid,pos)
            return f,f[:,:,:2]/np.maximum(.001,f[:,:,2:])/size
        f,d=get(uv)
        f,d=get(uv-(1-t)*d)
        pa,pb=uv+t*d,uv-(1-t)*d
        change=diff(a[sl],b[sl])
        valid=(f[:,:,2]>=.06)&(np.minimum(pa,pb)>=0).all(2)&(np.maximum(pa,pb)<=1).all(2)
        wa,wb=lookup(a,pa),lookup(b,pb)
        err=diff(wa,wb)
        gain=1-smooth(.06,.22,err-change)
        weight=smooth(.06,.40,f[:,:,2])*(1-smooth(.055,.30-.16*suppression,err))*gain
        weight*=valid&(length(f[:,:,:2])>.01)
        weights[sl]=weight
        output[sl]=(1-weight[:,:,None])*((1-t)*a[sl]+t*b[sl])+weight[:,:,None]*((1-t)*wa+t*wb)
    return output,weights

def tests():
    a=np.random.default_rng(42).random((192,384,3),dtype='f')
    b=np.roll(a,16,axis=1)
    f=np.zeros((8,16,4),dtype='f')
    f[:,:,0]=-16
    f[:,:,2]=1
    r=f.copy()
    r[:,:,0]=16
    for reverse in [None,r]:
        g=prepare(a,b,f,reverse,24)
        for t in (.25,.5,.75):
            result,_=render(a,b,g,t,reverse is not None)
            expected=np.roll(a,int(t*16),axis=1)
            assert abs(result[:,48:-48]-expected[:,48:-48]).mean()<.001
        static,_=render(a,a,prepare(a,a,f,reverse,24),.5,reverse is not None)
        assert np.allclose(static,a)
    # All local seeds intentionally empty. The new pass must recover
    # large motion from the source pair alone, including intermediate phases.
    scene=np.random.default_rng(23).random((64,160,3),dtype='f')
    scene=scene.repeat(4,0).repeat(4,1)
    shifted=np.roll(scene,96,axis=1)
    blank=np.zeros((16,40,4),dtype='f')
    field=prepare(scene,shifted,blank,None,16)
    for t in (.25,.5,.75):
        est,_=render(scene,shifted,field,t,False)
        error=abs(est[:,192:-128]-np.roll(scene,int(t*96),axis=1)[:,192:-128]).mean()
        print('96px shift, phase',t,'mean absolute error',error)
        assert error<.01
    print('Synthetic translation and static tests passed')

def phase(a,b):
    win=np.hanning(len(a))
    def transform(img):
        g=img.mean(2)
        return np.fft.rfft2((g-g.mean())*win*win[:,None])
    z=transform(b)*transform(a).conj()
    corr=np.fft.irfft2(z/(abs(z)+1e-10))
    y,x=np.unravel_index(corr.argmax(),corr.shape)
    return (int((x+256)%512-256),int((y+256)%512-256),round(float(corr.max()),3))

if __name__=='__main__':
    tests()
    for path in map(Path,sys.argv[1:]):
        def read(name):return np.asarray(Image.open(path/name).convert('RGB'),dtype='f')/255
        a,b=read('source_A.bmp'),read('source_B.bmp')
        def vectors(name):
            raw=np.loadtxt(path/name,delimiter=',',skiprows=1)
            w,h=raw[:,:2].max(0).astype(int)+1
            return raw[:,2:6].astype('f').reshape(h,w,4)
        f=vectors('flow_vectors.csv')
        r=vectors('reverse_flow_vectors.csv') if (path/'reverse_flow_vectors.csv').exists() else None
        cfg=dict(line.strip().split('=',1) for line in (path/'segment_info.txt').read_text().splitlines() if '=' in line)
        grid=prepare(a,b,f,r,int(cfg['flow_grid_step_source_px']))
        result,weight=render(a,b,grid,.5,r is not None,float(cfg['artifact_suppression']))
        assert np.isfinite(result).all()
        result=np.rint(result*255)/255
        before=read('generated_01_t_0.500.bmp')
        for label,est in [('captured',before),('replay',result)]:
            print(label,'mean RGB within half level of crossfade:',(abs((est-(a+b)*.5).mean(2)*255)<=.501).mean())
            for y,x in [(y,x) for y in (0,440,900) for x in range(0,2560,512) if x+512<=a.shape[1] and y+512<=a.shape[0]]:
                sl=np.s_[y:y+512,x:x+512]
                print(x,y,*[phase(a[sl],im[sl]) for im in (b,est)])
