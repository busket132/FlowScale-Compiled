"""CPU mask reference for a 2560x1440 segment. No endpoint reconstruction."""
import numpy as np, cv2,sys
def run(path):
 def read(n):return cv2.imread(path+'/'+n+'.bmp')
 a,b=(read(n).astype('float32') for n in ('source_A','source_B'))
 h,w=a.shape[:2]
 assert (h,w)==(1440,2560)
 A,B=a[1::2,1::2],b[1::2,1::2]
 def norm(x):return np.abs(x).max(-1)
 def sat(x):return np.ptp(x,axis=-1)
 def votes(x,y):
  dx=A-x;dy=B-y
  return (np.minimum(norm(dx),norm(dy))>16)&(norm(dx-dy)<.42*np.maximum(norm(dx),norm(dy))+5)
 edge=votes(a[::2,1::2],b[::2,1::2])|votes(a[1::2,::2],b[1::2,::2])
 color=(np.minimum(sat(A),sat(B))>45)&(norm((A-A.mean(-1,keepdims=True))-(B-B.mean(-1,keepdims=True)))<32)
 y,x=np.mgrid[:h//16,:w//16]
 band=(abs((x+.5)*16/w-.5)>.27)|(abs((y+.5)*16/h-.5)>.30)
 def tiles(x):return x.reshape(h//16,8,w//16,8).sum((1,3))
 score=tiles(edge&((norm(A-B)<24)|color))+tiles(edge&color)
 seed=(score>=3)&band
 dil=lambda a:cv2.dilate(a.astype('uint8'),np.ones((3,3),'uint8'))
 count=lambda a,n:cv2.boxFilter(a.astype('float32'),-1,(n,n),normalize=False,borderType=0)
 keep=seed&((count(seed,3)>=2)|(score>=10))
 mask=dil(keep)
 def shift(x,y):return np.roll(np.pad(keep,20),(-y,-x),(0,1))[20:-20,20:-20]
 rays=[np.logical_or.reduce([shift(i*dx+dy*j,i*dy+dx*j) for i in range(1,16) for j in [-1,0,1]]) for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]]
 panel=((np.sum(rays,axis=0)>=3)&((tiles((norm(A-B)<36)|color)>=16)|(np.sum(rays,axis=0)==4)))&band
 core=panel|(keep&(count(keep,3)>=4))
 mask=np.maximum(mask,panel)
 v=cv2.resize((core.astype('float32')+.5*((mask>0)&~core&band)),(w,h))
 print(path,seed.mean(),mask.mean())
 chrom=(np.minimum(sat(a),sat(b))>32)
 ca=a-a.mean(-1,keepdims=True);cb=b-b.mean(-1,keepdims=True)
 chrom=chrom&(norm(ca-cb)<.55*np.maximum(norm(ca),norm(cb))+12)
 mask=(v>.75)|((v>.25)&((norm(a-b)<28)|chrom))
 print("actual",mask.mean())
 from pathlib import Path
 ref=Path(path)/'hud_guard.bmp'
 if ref.exists():
  actual=cv2.imread(str(ref),0)>127
  print("GPU coverage",actual.mean(),"mask disagreement",np.mean(actual!=mask))
 else:
  print("No GPU guard dump in this segment")
if __name__=="__main__":run(sys.argv[1])
