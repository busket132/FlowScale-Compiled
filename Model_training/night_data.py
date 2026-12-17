"""FlowScale v31. Single-copy uint8 BGR triplets, resumable at window boundaries."""
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from extract_triplets import is_valid_triplet

GIB = 1024**3
VIDEO = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v'}


def save_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def source_list(path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO)


def inspect(path):
    cap = cv2.VideoCapture(str(path))
    try:
        w, h, count, fps = (cap.get(k) for k in (3, 4, 7, 5))
        if not cap.isOpened() or min(w,h) <= 0 or not np.isfinite(fps) or fps < 48:
            print('Skipping unreadable or <48 fps:',path)
            return
        return dict(path=str(path.resolve()),size=path.stat().st_size,mtime=path.stat().st_mtime_ns,
                    w=int(w),h=int(h),frames=int(count) if np.isfinite(count) else 0,fps=round(fps,3))
    finally:
        cap.release()


def resize(frame, w, h):
    # Crop only excess letterbox/aspect ratio. Keep a common center for A,GT,B.
    ih, iw = frame.shape[:2]
    cw, ch = min(iw,round(ih*w/h)), min(ih,round(iw*h/w))
    x, y = (iw-cw)//2, (ih-ch)//2
    return cv2.resize(frame[y:y+ch,x:x+cw], (w,h),
                      interpolation=cv2.INTER_AREA if cw>=w else cv2.INTER_LINEAR)


def windows(source, start, stride, w, h, seed):
    cap = cv2.VideoCapture(source['path'])
    rate = max(1,round(source['fps']/60))
    step = stride*rate
    try:
        if not cap.isOpened():
            raise OSError('Video cannot be reopened: '+source['path'])
        if start:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):
                cap.release()
                cap = cv2.VideoCapture(source['path'])
                for _ in range(start):
                    if not cap.grab():
                        return
        index = start
        while True:
            # One gap per distinct capture window. No shared A/GT/B across samples.
            gap = 1+((index//step+seed)%3)
            imgs = []
            for j in range(step):
                if not cap.grab():
                    return
                if j in (0, gap*rate, 2*gap*rate):
                    ok, fr = cap.retrieve()
                    if not ok:
                        return
                    imgs.append(fr)
            # Cheap scene-cut/duplicate filter. Validate at most 3 small thumbnails.
            thumbs = [cv2.resize(fr,(192,108),interpolation=cv2.INTER_AREA) for fr in imgs]
            if is_valid_triplet(*thumbs,0.005,0.115*(1+0.35*(gap-1))):
                yield index, gap, [resize(fr,w,h) for fr in imgs]
            index += step
    finally:
        cap.release()


def collect(args):
    out = args.out
    path, blob = out/'dataset.json', out/'triplets.bgr'
    unit = args.width*args.height*9
    cfg = dict(schema=2,width=args.width,height=args.height,seed=args.seed,
               stride=args.stride,limit=args.limit)
    if path.exists():
        state = load(path)
        if state['config'] != cfg:
            raise ValueError('Data settings changed. Use a new --out directory.')
        if state['complete']:
            if not blob.is_file() or blob.stat().st_size != len(state['rows'])*unit:
                raise ValueError('Incomplete data file. Use a new --out directory.')
            print('Reusing verified cache dimensions and length:',blob)
            return state
    elif blob.exists() or (out/'last.pt').exists() or (out/'best.pt').exists():
        raise ValueError('Existing run without manifest. Choose a new --out.')
    sources = [s for p in source_list(args.videos) if (s:=inspect(p))]
    if not sources:
        raise ValueError('No readable >=48 fps clips. Supply --videos DIR (60/120 fps SDR recommended) or --download.')
    random.Random(args.seed).shuffle(sources)
    if path.exists():
        if sources != state['sources']:
            raise ValueError('Sources changed since partial extraction. Use another --out.')
    else:
        capacity = (shutil.disk_usage(out).free-int(args.reserve_gib*GIB))//unit
        target = min(args.limit,capacity)
        if target < 8:
            raise OSError('Not enough SSD space above the requested reserve.')
        print(f'Cache target {target} triplets, at most {target*unit/GIB:.2f} GiB, reserve {args.reserve_gib:g} GiB')
        state = dict(config=cfg,sources=sources,target=target,complete=False,rows=[],video=0,offset=0)
        save_json(path,state)
    target = state['target']
    val_target = max(1,round(target*.06))
    # Hold out complete videos when possible. A single clip has a temporal guard.
    nval = max(1,round(len(sources)*.10)) if len(sources)>1 else 0
    rows = state['rows']
    if rows and (not blob.exists() or blob.stat().st_size < len(rows)*unit):
        raise ValueError('Partial cache is shorter than its manifest. Choose a new --out.')
    with blob.open('r+b' if blob.exists() else 'w+b') as f:
        f.truncate(len(rows)*unit)
        f.seek(0,2)

        def commit():
            f.flush()
            os.fsync(f.fileno())
            save_json(path,state)

        for i in range(state['video'], len(sources)):
            src = sources[i]
            print(f"[{i+1}/{len(sources)}] {src['path']} {src['w']}x{src['h']} {src['fps']} fps")
            if src['w']<args.width or src['h']<args.height:
                print('Warning: upscaling this clip cannot recover lost details.')
            rate = max(1,round(src['fps']/60))
            step = args.stride*rate
            if len(sources)==1:
                if src['frames'] <= 0:
                    raise ValueError('A single clip needs frame count metadata. Remux it or use multiple videos.')
                guard = min(round(src['fps']),max(step,src['frames']//20))
                cut = min(max(step,round(src['frames']*.10)),val_target*step*2)
            else:
                guard = cut = 0
            is_val = i<nval
            count_prev = sum(1 for r in rows if r[0]<i and (r[3]=='val')==is_val)
            quota = (val_target if is_val else target-val_target)-count_prev
            remaining = nval-i if is_val else len(sources)-i
            quota = max(1,(quota+remaining-1)//remaining) if len(sources)>1 else target
            have = sum(r[0]==i for r in rows)
            vc = sum(r[3]=='val' for r in rows)
            if have < quota and len(rows)<target:
                for idx,gap,frames in windows(src,state['offset'],args.stride,args.width,args.height,args.seed+i):
                    if len(sources)==1:
                        if idx+step<=cut:
                            if vc>=val_target:
                                continue
                            split='val'
                        elif idx>=cut+guard:
                            split='train'
                        else:
                            continue
                    else:
                        split='val' if is_val else 'train'
                    if len(rows)%16==0 and shutil.disk_usage(out).free < args.reserve_gib*GIB+min(16,target-len(rows))*unit:
                        commit()
                        raise OSError('SSD reserve reached. Free space and rerun the same command.')
                    for img in frames:
                        f.write(memoryview(np.ascontiguousarray(img)))
                    rows.append([i,idx,gap,split])
                    have+=1
                    vc+=int(split=='val')
                    state['offset']=idx+step
                    if len(rows)%64==0:
                        commit()
                        print(f'Cached {len(rows)}/{target}')
                    if have>=quota or len(rows)>=target:
                        break
            state.update(video=i+1,offset=0)
            commit()
    val = sum(r[3]=='val' for r in rows)
    if val==0 or len(rows)-val<2:
        # A reserved clip can be entirely static/filtered. Repartition by
        # whole source, or by time when just one video yielded valid samples.
        counts={i:sum(r[0]==i for r in rows) for i in {r[0] for r in rows}}
        if len(counts)>1:
            held=min(counts,key=counts.get)
            for r in rows:
                r[3]='val' if r[0]==held else 'train'
        elif len(rows)>=4:
            n=max(1,round(len(rows)*.06))
            first_train=rows[n-1][1]+round(sources[rows[0][0]]['fps'])
            for k,r in enumerate(rows):
                r[3]='val' if k<n else ('train' if r[1]>=first_train else 'guard')
        val=sum(r[3]=='val' for r in rows)
    nt=sum(r[3]=='train' for r in rows)
    if val<1 or nt<2:
        raise ValueError('Insufficient distinct train/validation footage. Try longer motion clips with a new --out.')
    state['id'] = hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
    state['complete']=True
    save_json(path,state)
    print(f'Cache complete: {nt} train, {val} validation, {len(rows)*unit/GIB:.2f} GiB')
    return state
