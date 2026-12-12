"""Approximate CPU replay for raw, bidirectional Balanced dumps at t=.5.
Run with Python, Pillow, numpy, scipy and a compiled replay_flow.cpp executable.
Reconstructs global acceptance from the original fitted models.
"""
import io, sys, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

root=Path(sys.argv[1])
def image(name):
    return np.asarray(Image.open(root/name).convert('RGB'),dtype=np.float32)/255
a,b=image('source_A.bmp'), image('source_B.bmp')
h,w=a.shape[:2]
luma=np.array([.2126,.7152,.0722],dtype='f')
reason=np.rint(image('t_0.500_fallback_reason.bmp')*255)
old_global=(reason==[20,190,220]).all(2)
old_local=(reason==[40,210,40]).all(2)

def grid(prefix,img):
    raw=np.loadtxt(root/(prefix+'flow_vectors.csv'),delimiter=',',skiprows=1)
    if raw[:,-1].any(): raise ValueError('Need a dump without pre-propagated vectors')
    gw,gh=(raw[:,:2].max(0)+1).astype(int)
    lum=img@luma
    for _ in range(2):
        m,n=lum.shape
        lum=np.rint(lum.reshape(m//2,2,n//2,2).mean((1,3))*255)/255
    x,y=np.rint((raw[:,:2]+.5)*[w/4/gw,h/4/gh]-.5).astype(int).T
    if not prefix:
        global details
        details=raw[:,[7,9]].reshape(gh,gw,2).astype('f')
    stream=io.StringIO()
    print(gw,gh,file=stream)
    np.savetxt(stream,np.c_[raw[:,2:10],lum[y,x]])
    data=subprocess.check_output([sys.argv[2]],input=stream.getvalue(),text=True)
    out=np.loadtxt(io.StringIO(data))
    print(prefix+'propagated',int(out[:,3].sum()),'of',len(out))
    return (raw[:,2:5].astype('f').reshape(gh,gw,3),out[:,:3].astype('f').reshape(gh,gw,3))
f=grid('',b)
r=grid('reverse_',a)
def sample(img,p):
    m,n=img.shape[:2]
    coords=(p*[n/w,m/h]-.5)[...,::-1].transpose(2,0,1)
    return np.stack([map_coordinates(c,coords,order=1,mode='nearest')
                     for c in img.transpose(2,0,1)],axis=2)
def smooth(t):
    x=t.clip(0,1)
    return x*x*(3-2*x)
def norm(v): return np.linalg.norm(v,axis=2)
def replay(new):
    fw,rv=f[new].copy(),r[new].copy()
    if new:
        for v in (fw,rv): v[:,:,:2]*=v[:,:,2:]
    def flow(grid,p):
        v=sample(grid,p)
        if new: v[:,:,:2]/=np.maximum(v[:,:,2:],1e-6)
        return v[:,:,:2],v[:,:,2]
    totals=np.zeros(11)
    models=np.loadtxt(root/'global_motion_models.csv',skiprows=1,usecols=range(1,13),delimiter=',')
    eligible=((models[:,6]>=.1)&(models[:,7]>=16)&(models[:,10]>.5)&(models[:,11]>=.75)).all()
    models=models[:,:6].reshape(2,2,3).astype('f')
    def affine(m,q):return m[:,0]+(q/[w,h]*2-1).astype('f')@m[:,1:].T
    for y in range(0,h,96):
        sl=slice(y,min(h,y+96))
        p=np.mgrid[sl,0:w][::-1].transpose(1,2,0).astype('f')+.5
        v,c=flow(fw,p-flow(fw,p)[0]*.5)
        pa,pb=p+v*.5,p-v*.5
        back,rc=flow(rv,pa)
        con=1-smooth(norm(v+back)/np.maximum(2.5,norm(v)*.2)-.5)
        mc=np.sqrt(c*rc)*con
        ca,cb=sample(a,pa),sample(b,pb)
        photo=np.exp(-np.abs((ca-cb)@luma)*1.1/.2)
        pred=photo*mc
        valid=(c>=.12)&(rc>=.12)&(con>=.12)&(mc>=.12)
        weak=(c>=.05)&(rc>=.05)&(mc>.08)
        if new:
            for q in (pa,pb):
                weak&=((q>=0)&(q<=[w,h])).all(2)
                valid&=((q>=0)&(q<=[w,h])).all(2)
        local=valid&(pred>=.2)
        gain=(abs(a[sl]-b[sl])-abs(ca-cb))@luma
        vf=affine(models[0],p-.5*affine(models[0],p))
        vr=affine(models[1],p+.5*vf)
        ap,bp=p+vf*.5,p-vf*.5
        detail=sample(details,bp)
        target=eligible&(detail[:,:,0]<.25)&(detail[:,:,1]<.35)
        for q in (ap,bp): target&=((q>=0)&(q<=[w,h])).all(2)
        fb=1-smooth(norm(vf+vr)/np.maximum(2.5,norm(vf)*.2)-.5)
        gp=np.exp(-np.abs((sample(a,ap)-sample(b,bp))@luma)*1.1/.2)
        global_ok=target&(fb>=.25)&(gp>=.2)&(gp*fb>=.18)
        partial=weak&~local&~global_ok&(con>=.7)&(photo>=.55)&(norm(v)>=.5)&(
            smooth((pred-.08)/.12)*smooth(gain/.035)>.05)&bool(new)
        full=local|global_ok
        sym=(vf-vr)*.5
        ga,gb=p+.5*sym,p-.5*sym
        err=norm(vf+vr)
        gdiff=abs(sample(a,ga)-sample(b,gb))@luma
        gg=abs(a[sl]-b[sl])@luma-gdiff
        gw=.75*(1-smooth((err-3)/3))*smooth(gg/.035)
        extra=target&(fb<.25)&~local&~partial&(norm(sym)>.5)&(
            (vf*vr).sum(2)<0)&(gdiff<.06)&(gw>.05)&bool(new)
        detail=sample(details,gb)
        extra&=(detail[:,:,0]<.25)&(detail[:,:,1]<.35)&(norm(sym)<=321)
        for q in (ga,gb): extra&=((q>=0)&(q<=[w,h])).all(2)
        totals+=[local.sum(),full.sum(),partial.sum(),(local!=old_local[sl]).sum(),
                 (local&(gain>0)).sum(), (local&(gain<-.035)).sum(), extra.sum(),(partial&~valid).sum(),((full|partial|extra)&(np.rint(abs(a[sl]-b[sl]).max(2)*255)>=40)).sum(),
                 ((global_ok&~local)!=old_global[sl]).sum(), (np.rint(abs(a[sl]-b[sl]).max(2)*255)>=40).sum()]
    print('new' if new else 'baseline')
    for label,count in zip(('local','full','partial local','local mask difference',
            'local improved','local worse by >.035','partial symmetric','weak local',
            'high-change compensated','global mask difference','high-change'), totals):
        print(f'{label}: {count*100/w/h:.4f}% of frame')
    print(f'all compensated: {(totals[1]+totals[2]+totals[6])*100/w/h:.4f}%')
    if totals[10]: print(f'compensated within high-change: {totals[8]*100/totals[10]:.4f}%')
replay(0)
replay(1)
