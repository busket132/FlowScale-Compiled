"""Install a verified v31 FSNW file in the source tree or beside a built v31 exe."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import struct
import tempfile


def install(run, target):
    data=(run/'neural_hlsl_weights.bin').read_bytes()
    if len(data)!=24+8450*16 or struct.unpack_from('<4s5I',data)!=(b'FSNW',6,6,16,8,8450):
        raise ValueError('Not a v31 FSNW v6 16/8 six-level payload')
    if not all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',data[24:])):
        raise ValueError('Non-finite weights')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        old=target.read_bytes()
        if old==data:
            print('Already installed:',target)
            return
        backup=run/'backups'/(hashlib.sha256(old).hexdigest()+'.bin')
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            with backup.open('xb') as f:
                f.write(old)
                f.flush()
                os.fsync(f.fileno())
        if backup.read_bytes()!=old:
            raise OSError('Backup verification failed')
        print('Previous weights backed up:',backup)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(target)
    print('Installed:',target,hashlib.sha256(data).hexdigest())


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=root/'runs/night_v31')
    ap.add_argument('--exe-dir',type=Path,help='Built v31 app directory. Default installs in src/neural/models.')
    args=ap.parse_args()
    if args.exe_dir and not (args.exe_dir/'FlowScale.exe').is_file():
        ap.error('No FlowScale.exe in --exe-dir')
    dest=args.exe_dir if args.exe_dir else root.parent/'src/neural/models'
    install(args.run,dest/'neural_hlsl_weights.bin')
