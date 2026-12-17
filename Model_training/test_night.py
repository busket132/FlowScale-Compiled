"""CPU smoke tests. Only writes in a private temporary directory."""
import struct
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import torch
import cv2
import numpy as np
import overnight as N
import night_data as D
import train_triplets as T
from export_hlsl_weights import export_checkpoint


def read_pt(file):
    return torch.load(file,map_location='cpu',weights_only=True)


def video(p,seed):
    codec=cv2.VideoWriter_fourcc(*'MJPG')
    out=cv2.VideoWriter(str(p),codec,60.,(256,192))
    if not out.isOpened():
        raise OSError('OpenCV needs MJPG support')
    rng=np.random.default_rng(seed)
    img=cv2.resize(rng.integers(10,240,(16,32,3),dtype=np.uint8),(480,192))
    for i in range(128):
        out.write(img[:,i:i+256])
    out.release()


class NightTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.args = Namespace(width=128,height=96,seed=42,limit=15,stride=8,reserve_gib=0,
                              out=self.root/'run',videos=self.root,epochs=2,lr=.00045,
                              warm_epochs=0,synthetic_every=2,cpu=True,save_every=2)
        self.args.out.mkdir()

    def test_paired_resume(self):
        for i in range(3):
            video(self.root/f'scene{i}.avi',i+42)
        cfg=self.args
        state=D.collect(cfg)
        train={r[0] for r in state['rows'] if r[3]=='train'}
        val={r[0] for r in state['rows'] if r[3]=='val'}
        self.assertFalse(train&val)
        self.assertEqual(len(state['rows']),15)
        self.assertEqual(state,D.collect(cfg))
        dev=torch.device('cpu')
        N.run_train(cfg,state,2,2,dev)
        ref=read_pt(cfg.out/'last.pt')
        out2=self.root/'interrupt'
        out2.mkdir()
        (out2/'triplets.bgr').write_bytes((cfg.out/'triplets.bgr').read_bytes())
        cfg.out=out2
        real_save=N.atomic_save
        def interrupted(path,snap):
            real_save(path,snap)
            if path.name=='last.pt' and snap['step']==2:
                raise KeyboardInterrupt
        with patch.object(N,'atomic_save',side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                N.run_train(cfg,state,2,2,dev)
        self.assertEqual(read_pt(out2/'last.pt')['pos'],4)
        N.run_train(cfg,state,2,0,dev)
        result=read_pt(out2/'last.pt')
        for k,t in ref['state'].items():
            torch.testing.assert_close(result['state'][k],t,atol=0,rtol=0)
        data=(out2/'neural_hlsl_weights.bin').read_bytes()
        self.assertEqual(struct.unpack_from('<4s5I',data),(b'FSNW',6,6,16,8,8450))
        self.assertEqual(len(data),24+8450*16)
        n=read_pt(out2/'best.pt')
        self.assertEqual(n['metrics']['score'],min(m['score'] for m in result['history']))
        export_checkpoint(n,out2/'test.bin')
        self.assertEqual((out2/'test.bin').read_bytes(),data)
        from install_best import install
        installed = out2/'app/models/neural_hlsl_weights.bin'
        installed.parent.mkdir(parents=True)
        installed.write_bytes(b'old weights')
        install(out2,installed)
        self.assertEqual(installed.read_bytes(),data)
        self.assertEqual(next((out2/'backups').glob('*.bin')).read_bytes(),b'old weights')
        n['state']['b32.net.0.weight']=n['state']['b32.net.0.weight'][:,:37]
        with self.assertRaises(ValueError):
            export_checkpoint(n,out2/'bad.bin')

    def test_short_cache(self):
        video(self.root/'one.avi',1)
        state=D.collect(self.args)
        rows=state['rows']
        self.assertLess(max(r[1]+r[2]*2 for r in rows if r[3]=='val'),
                        min(r[1] for r in rows if r[3]=='train'))
        state.update(video=0,offset=rows[3][1]+8,rows=rows[:4],complete=False)
        state.pop('id')
        D.save_json(self.args.out/'dataset.json',state)
        path=self.args.out/'triplets.bgr'
        original=path.read_bytes()
        self.assertEqual(D.collect(self.args)['rows'],rows)
        self.assertEqual(original,path.read_bytes())
        path.write_bytes(original[:-1])
        with self.assertRaises(ValueError):
            D.collect(self.args)

    def test_hard_choice_and_gradients(self):
        model=T.FlowCorrSynth(16,6,8,46)
        a,b,gt=torch.rand(3,2,3,96,128).unbind()
        t=a.new_full((2,),.5)
        pred,_,_,wa,wb,lo=model(a,b,t,return_aux=True)
        # At borders a single valid projection overrides the logit.
        self.assertTrue(((pred==wa).all(1)|(pred==wb).all(1)|(pred==b).all(1)).all())
        center=(slice(None),slice(None),slice(30,-30),slice(30,-30))
        self.assertTrue(torch.equal(pred[center],torch.where(lo>=0,wa,wb)[center]))
        loss=N.compute_loss(model,(a,b,gt,t),4,42,.5,5,False)
        loss.backward()
        for block in (model.enc,model.b32,model.b2,model.synth):
            grad=block.net[-1 if block!=model.enc else -2].weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)
        self.assertEqual(float(model.synth.net[-1].weight.grad[1:].abs().max()),0)

    def test_synthetic_sign(self):
        import random
        gt=torch.rand(1,3,96,128)
        a,b,truth=N.translated(gt,random.Random(42),1)
        mid=(slice(None),slice(None),slice(24,-24),slice(24,-24))
        for source,v in ((a,truth[:,:2]),(b,truth[:,2:])):
            torch.testing.assert_close(T.warp(source,v)[mid],gt[mid],atol=2e-5,rtol=0)


if __name__=='__main__':
    unittest.main()
