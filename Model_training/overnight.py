"""Fresh FSNW v6 training from local clips. Run python overnight.py --help."""
import argparse
import contextlib
import gc
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import train_triplets as T
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from night_data import collect, save_json
from export_hlsl_weights import export_checkpoint


def atomic_save(path, obj):
    tmp = path.with_suffix('.pt.tmp')
    with tmp.open('wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class Triplets(Dataset):
    """Deterministic augmentation per sample, independent of worker count."""
    def __init__(self, path, shape, ids, epoch):
        self.path, self.shape, self.ids, self.epoch = path, shape, ids, epoch
        self.cache = np.memmap(path, mode="r", shape=shape, dtype=np.uint8)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, n):
        i = self.ids[n]
        v = self.cache[i]
        if self.epoch is not None:
            rng = random.Random((self.epoch<<32)+i)
            if rng.random()<.5:
                v = v[::-1]
            if rng.random()<.5:
                v = v[:,:,::-1]
            if rng.random()<.15:
                v = v[:,::-1]
        return torch.from_numpy(v.copy())


def loader(args, shape, ids, epoch, batch, workers):
    ds = Triplets(args.out/'triplets.bgr',shape,ids,epoch)
    # Bounded read-ahead without forking Python or copying CUDA libraries
    # into additional Windows processes. One shared read-only mapping.
    def read_batch(offset):
        return torch.stack([ds[i] for i in range(offset,min(offset+batch,len(ds)))])
    def pin(raw):
        return raw if args.cpu else raw.pin_memory()
    indexes = iter(range(0,len(ids),batch))
    if not workers:
        for i in indexes:
            yield pin(read_batch(i))
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for _ in range(workers):
            i = next(indexes,None)
            if i is not None:
                queue.append(pool.submit(read_batch,i))
        while queue:
            raw = queue.popleft().result()
            i = next(indexes,None)
            if i is not None:
                queue.append(pool.submit(read_batch,i))
            yield pin(raw)


def prepare(raw, dev, hw):
    # Decode BGR exactly once. Keep the memmap and PCIe transfer at uint8.
    b = raw.size(0)
    x = raw.to(dev,non_blocking=True).flatten(0,1).permute(0,3,1,2).flip(1)
    x = x.float().mul_(1./255)
    if x.shape[-2:] != hw:
        x = F.interpolate(x,size=hw,mode='bilinear',align_corners=False,antialias=True)
    a,gt,z = x.reshape(b,3,3,*hw).unbind(1)
    return a,z,gt,a.new_full((b,),.5)


def translated(gt, rng, progress):
    # Synthetic target is the unshifted middle. For rightward motion A(p-d)
    # and B(p+d) return GT(p). Periodic extension avoids solid padding cues.
    h,w = gt.shape[-2:]
    limit = min(int(w*.105),int(18+145*min(1.,progress*2.5)))
    shifts,first,last = [],[],[]
    for im in gt:
        dx = rng.randint(-limit,limit)
        dy = rng.randint(-min(limit,h//9),min(limit,h//9))
        if rng.random()<.65:
            dy = rng.randint(-3,3)
        first.append(im.roll((-dy,-dx),(-2,-1)))
        last.append(im.roll((dy,dx),(-2,-1)))
        shifts.append((-dx,-dy,dx,dy))
    return torch.stack(first),torch.stack(last),gt.new_tensor(shifts)[:,:,None,None]


def motion_loss(field, target, hw):
    # Coordinates are native grid cells. Score only the two-sided overlap.
    h,w = field.shape[-2:]
    sy,sx = h/hw[0],w/hw[1]
    ref = target * target.new_tensor([sx,sy,sx,sy])[None,:,None,None]
    x = torch.arange(w,device=target.device)[None,None,None,:]+.5
    y = torch.arange(h,device=target.device)[None,None,:,None]+.5
    valid = (torch.minimum(x,w-x)>ref[:,0:1].abs()) & (torch.minimum(y,h-y)>ref[:,1:2].abs())
    d = F.smooth_l1_loss(field.float(),ref.expand_as(field),reduction='none').mean(1,keepdim=True)
    return (d*valid).sum()/valid.sum().clamp_min(1)


def compute_loss(model, batch, step, seed, progress, every, amp):
    a,b,gt,t = batch
    target = None
    if every and step%every==every-1:
        a,b,target = translated(gt,random.Random(seed+step),progress)
    with torch.amp.autocast('cuda',enabled=amp):
        pred,fa,fb,wa,wb,logit,coarse = model(a,b,t,return_coarse=True)
    # Two independent penalties keep both backward fields trainable even when
    # a hard gate initially selects only one endpoint. No averaging of frames.
    loss = T.charbonnier_edge_loss(pred,gt)+T.visibility_warp_loss(wa,wb,logit,gt)
    loss = loss + (.10-.07*progress)*((wa-gt).abs().mean()+(wb-gt).abs().mean())
    if target is not None:
        loss = loss + .05*motion_loss(coarse[:,:4],target,gt.shape[-2:])
        loss = loss + .0015*motion_loss(torch.cat((fa,fb),1),target,gt.shape[-2:])
    return loss


@torch.inference_mode()
def validate(model, args, shape, val, dev, epoch, batch):
    model.eval()
    totals = torch.zeros(5, device=dev,dtype=torch.float64)
    for i,raw in enumerate(loader(args,shape,val,None,min(2,batch),0)):
        a,b,gt,t = prepare(raw,dev,shape[2:4])
        pred = model(a,b,t)
        delta = (pred-gt).abs()
        mae = delta.mean(1,keepdim=True)
        dx = F.pad(gt.diff(dim=3).abs().mean(1,keepdim=True),(0,1,0,0))
        dy = F.pad(gt.diff(dim=2).abs().mean(1,keepdim=True),(0,0,0,1))
        edge = F.max_pool2d(torch.maximum(dx,dy),3,1,1)>.08
        totals += torch.stack((mae.sum(),(mae*edge).sum(),edge.sum().float(),
                               delta.square().mean(1).sum(),mae.new_tensor(mae.numel())))
        if i==0:
            try:
                T.save_preview(a,pred,gt,b,args.out/'preview.png')
            except OSError as err:
                print('Preview skipped:',err)
    diff,edges,count,sq,n = totals.tolist()
    result = dict(epoch=epoch,hard_mae=diff/n,edge_mae=edges/max(1,count),
                  psnr=-10*math.log10(max(sq/n,1e-12)))
    result['score']=result['hard_mae']+.25*result['edge_mae']
    if not all(math.isfinite(x) for x in result.values()):
        raise FloatingPointError('Non-finite validation result')
    return result


def schedule(ep,frac,args):
    early = ep < args.warm_epochs
    count = args.warm_epochs if early else args.epochs-args.warm_epochs
    phase = (ep if early else ep-args.warm_epochs)+frac
    peak = args.lr if (early or not args.warm_epochs) else args.lr*.40
    warm = min(1.,.08+phase*2) if ep==0 else 1.
    return peak*warm*(.06+.94*(1+math.cos(math.pi*min(1.,phase/count)))*.5)


def run_train(args,state,bs,workers,dev):
    seed = args.seed
    torch.manual_seed(seed)
    random.seed(seed)
    rows = state['rows']
    train = [i for i,r in enumerate(rows) if r[3]=='train']
    val = [i for i,r in enumerate(rows) if r[3]=='val']
    shape = (len(rows),3,args.height,args.width,3)
    print(f'Train {len(train)}, val {len(val)}, CUDA AMP={not args.cpu}, workers={workers}')
    print('Train gaps:',{g:sum(rows[i][2]==g for i in train) for g in (1,2,3)})
    if len(train)<500:
        print('WARNING: small dataset. Add more source videos for production training.')
    run = args.out
    last = run/'last.pt'
    cfg = dict(data_id=state['id'],seed=seed,epochs=args.epochs,warm=args.warm_epochs,
               lr=args.lr,synthetic_every=args.synthetic_every,version=31)
    # No pretrained or legacy weights are consulted.
    model = T.FlowCorrSynth(16,6,8,b32_in_ch=46).to(dev)
    model.refine.requires_grad_(False)  # legacy file-layout placeholder
    with torch.no_grad():
        for param in model.refine.parameters():
            param.zero_()
        for block in (model.b32,model.b16,model.b8,model.b4,model.b2):
            block.net[-1].weight.mul_(.1)
            block.net[-1].bias.zero_()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda',enabled=not args.cpu,init_scale=4096.)
    meta = dict(arch='synth',base_ch=16,scales=6,b2_mid=8,b32_in_ch=46)
    ep=pos=step=0
    history=[]
    best=float('inf')
    best_weights=None
    if last.exists():
        snap = torch.load(last,map_location='cpu',weights_only=True)
        if snap['config']!=cfg:
            raise ValueError('Different training configuration. Use the original command or a new --out.')
        model.load_state_dict(snap['state'],strict=True)
        opt.load_state_dict(snap['optimizer'])
        if not args.cpu and snap['scaler']:
            scaler.load_state_dict(snap['scaler'])
        ep,pos,step = snap['epoch'],snap['pos'],snap['step']
        history,best,best_weights = snap['history'],snap['best'],snap['best_weights']
        bs=min(bs,snap['bs'])
        print(f'Resuming this run at epoch {ep+1}, sample {pos}, step {step}.')
        del snap
    else:
        print('NEW FSNW v6 from random initialization. No checkpoint imported.')

    def checkpoint():
        atomic_save(last,dict(**meta,config=cfg,state=model.state_dict(),optimizer=opt.state_dict(),
                              scaler=scaler.state_dict(),epoch=ep,pos=pos,step=step,bs=bs,
                              best=best,best_weights=best_weights,history=history))

    def publish():
        if best_weights is None:
            return
        atomic_save(run/'best.pt',best_weights)
        export_checkpoint(best_weights,run/'neural_hlsl_weights.bin')
        save_json(run/'metrics.json',history)

    if not last.exists():
        checkpoint()
    else:
        publish()
    if ep>=args.epochs:
        print('Run already complete. Use a new --out for another random initialization.')
        return
    while ep<args.epochs:
        start=time.perf_counter()
        order=train.copy()
        random.Random(seed+ep).shuffle(order)
        early = ep < args.warm_epochs
        hw = (576,1024) if early and args.height>576 else shape[2:4]
        batch = bs*2 if hw!=shape[2:4] and bs>1 else bs
        print(f'Epoch {ep+1}/{args.epochs} {hw[1]}x{hw[0]} bs={batch} val={args.width}x{args.height}')
        model.train()
        running = torch.zeros((),device=dev)
        first_pos = pos
        num=0
        data = loader(args,shape,order[pos:],seed+ep,batch,workers)
        for raw in data:
            progress = (ep+pos/len(train))/args.epochs
            lr = schedule(ep,pos/len(train),args)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            loss = compute_loss(model,prepare(raw,dev,hw),step,seed,progress,args.synthetic_every,not args.cpu)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            if args.cpu and not torch.isfinite(norm):
                raise FloatingPointError('Non-finite CPU gradient')
            scaler.step(opt)
            scaler.update()
            running += loss.detach()
            num+=1
            step+=1
            pos+=raw.size(0)
            if step%50==0 or pos==len(train) or step%args.save_every==0:
                value=running.item()/num
                if not math.isfinite(value):
                    raise FloatingPointError('Non-finite loss. Last finite checkpoint retained.')
                rate = (pos-first_pos)/max(1e-6,time.perf_counter()-start)
                print(f'  {pos}/{len(train)} step {step} loss={value:.5f} lr={lr:.2e} '
                      f'{rate:.2f} triplets/s, train ETA {(len(train)-pos)/rate/60:.1f} min')
                running.zero_()
                num=0
                if step%args.save_every==0 or pos==len(train):
                    checkpoint()
        del data
        opt.zero_grad(set_to_none=True)
        metrics=validate(model,args,shape,val,dev,ep+1,bs)
        ep+=1
        pos=0
        improved=metrics['score']<best
        history.append(metrics)
        if improved:
            best=metrics['score']
            best_weights=dict(**meta,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                              metrics=metrics,epoch=ep)
        checkpoint()
        if improved:
            publish()
        else:
            save_json(run/'metrics.json',history)
        print(f"Epoch {ep} ({time.perf_counter()-start:.1f}s) hard={metrics['hard_mae']:.6f} "
              f"edge={metrics['edge_mae']:.6f} PSNR={metrics['psnr']:.2f} dB "
              f"best epoch={best_weights['epoch']}")
    print('Finished. Best FSNW v6:',run/'neural_hlsl_weights.bin')

@contextlib.contextmanager
def run_lock(folder):
    # OS file lock is released even when Windows kills the process.
    with (folder/'run.lock').open('a+b') as f:
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as err:
            raise RuntimeError('Another process owns this run. Close it or choose --out.') from err
        yield


@contextlib.contextmanager
def awake():
    if os.name=='nt':
        import ctypes
        set_state=ctypes.windll.kernel32.SetThreadExecutionState
        if not set_state(0x80000001):
            print('Windows sleep request failed. Check power settings.')
    try:
        yield
    finally:
        if os.name=='nt':
            set_state(0x80000000)


class Tee:
    def __init__(self,stream,file):
        self.stream,self.file=stream,file
    def write(self,s):
        self.stream.write(s)
        self.file.write(s)
        self.flush()
        return len(s)
    def flush(self):
        self.stream.flush()
        self.file.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos',type=Path,default=Path('videos'))
    parser.add_argument('--out',type=Path,default=Path('runs/night_v31'))
    parser.add_argument('--download',action='store_true',help='Use included video downloader before first extraction')
    parser.add_argument('--limit',type=int,default=6000)
    parser.add_argument('--reserve-gib',type=float,default=10)
    parser.add_argument('--width',type=int,default=1536)
    parser.add_argument('--height',type=int,default=864)
    parser.add_argument('--stride',type=int,default=12)
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--warm-epochs',type=int,default=None)
    parser.add_argument('--bs',type=int,default=4,help='Full-size batch. Warmup can use twice this.')
    parser.add_argument('--lr',type=float,default=.00045)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--save-every',type=int,default=200)
    parser.add_argument('--synthetic-every',type=int,default=5,help='Every Nth training step uses a known translation. 0 disables.')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--cpu',action='store_true',help='For small smoke tests only')
    parser.add_argument('--extract-only',action='store_true')
    args=parser.parse_args()
    if args.warm_epochs is None:
        args.warm_epochs=min(8,args.epochs//3)
    if (args.limit<8 or args.stride<7 or min(args.width,args.height)<64 or args.width%32 or args.height%32
            or min(args.epochs,args.bs,args.save_every)<1 or args.workers<0 or args.reserve_gib<0
            or not 0<=args.warm_epochs<args.epochs or args.synthetic_every<0 or not 0<args.lr<.1):
        parser.error('Invalid settings: use sizes divisible by 32, stride>=7 and 0<=warm-epochs<epochs.')
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with run_lock(args.out),awake(),(args.out/'night.log').open('a',encoding='utf8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)):
            try:
                print(time.strftime('%Y-%m-%d %H:%M:%S'),args)
                dev=torch.device('cpu' if args.cpu else 'cuda')
                if not args.cpu and not args.extract_only:
                    if not torch.cuda.is_available():
                        raise RuntimeError('CUDA unavailable. Run with the existing CUDA PyTorch virtualenv.')
                    print(torch.cuda.get_device_name(),torch.__version__)
                if args.download and not (args.out/'dataset.json').exists():
                    subprocess.run([sys.executable,str(Path(__file__).with_name('download_videos.py')),
                                    '--out',str(args.videos)],check=True)
                state=collect(args)
                if args.extract_only:
                    return
                bs,workers=args.bs,args.workers
                while True:
                    try:
                        run_train(args,state,bs,workers,dev)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if bs<=1:
                            raise
                        bs=max(1,bs//2)
                        print('CUDA OOM: resuming from the last saved step with full-size batch',bs)
                    except (RuntimeError,OSError) as exc:
                        msg=str(exc).lower()
                        if not workers or not any(k in msg for k in ('1455','worker','paging file','broken pipe')):
                            raise
                        workers=0
                        print('Worker failure. Retrying with --workers 0:',exc)
                    gc.collect()
                    if not args.cpu:
                        torch.cuda.empty_cache()
            except BaseException:
                traceback.print_exc(file=log)
                raise


if __name__=='__main__':
    main()
