"""Train a frozen-backbone spatial FFF and evaluate family-disjoint whole maps."""
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from loss import fff_loss
from spatial_fff import SpatialFFF
from utils import torch_load, atomic_torch_save
from data import load_arrays
import config_polaris_slos_spectral as cfg

parent=Path(cfg.output_dir)/'model_fff_best.pt'
out=parent.parent.parent/'fff_polaris_spatial_joint01'


class Maps:
    def __init__(self, split, saved, device="cuda"):
        self.device=device
        x,y=load_arrays(cfg.data_splits[split],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
        self.x=x.reshape(-1,64,64,x.shape[-1])
        self.y=y.reshape(-1,64,64,y.shape[-1])
        frame=pd.read_parquet(cfg.data_splits[split],columns=['snapshot','box_id','view','family_id','pix_row','pix_col',cfg.y_col_names[0]])
        for key in ['snapshot','box_id','view','family_id']:
            grids=frame[key].to_numpy().reshape(-1,4096)
            if not (grids==grids[:,:1]).all():
                raise ValueError(f'{key} changes within map')
        for key,pattern in [('pix_row',np.arange(64)[:,None]),('pix_col',np.arange(64)[None,:])]:
            if not (frame[key].to_numpy().reshape(-1,64,64)==pattern).all():
                raise ValueError('invalid raster order')
        np.testing.assert_allclose(frame[cfg.y_col_names[0]].to_numpy()[::101],y[::101,0],rtol=1e-6)
        self.family=frame.family_id.to_numpy()[::4096].copy()
        self.saved=saved

    def tensors(self, idx, rows, cols):
        values=[]
        for a,key in [(self.x,'x_scaler'),(self.y,'y_scaler')]:
            sc=self.saved[key]
            values.append(torch.as_tensor((a[idx,rows,cols]-sc['mean'])/sc['scale'],device=self.device,dtype=torch.float32))
        return values

    def patches(self,rng):
        side=int(rng.choice([16,32,48,64]))
        b=max(1,4096//side**2)
        ids=rng.integers(len(self.x),size=(b,1,1))
        r=rng.integers(65-side,size=(b,1,1))+np.arange(side)[None,:,None]
        c=rng.integers(65-side,size=(b,1,1))+np.arange(side)[None,None,:]
        x,y=self.tensors(ids,r,c)
        turns=int(rng.integers(4))
        x,y=(v.rot90(turns,(1,2)) for v in (x,y))
        if rng.random()<.5:
            x,y=x.flip((2,)),y.flip((2,))
        return x,y

    def select(self,rng,n):
        families=rng.choice(np.unique(self.family),n,replace=False)
        return [int(rng.choice(np.flatnonzero(self.family==f))) for f in families]


@torch.no_grad()
def validation(model,maps,ids):
    rng=torch.Generator(device='cuda').manual_seed(113)
    scores=[]
    for i in ids:
        x,y=maps.tensors(i,slice(None),slice(None))
        a,b=model.sample_maps(y,4,rng).chunk(2)
        # Joint standardized map energy, paired independent draws.
        def norm(v): return v.flatten(1).square().mean(1).sqrt()
        scores.append((norm(a-x)+norm(b-x)-norm(a-b)).mean().item()/2)
    return np.mean(scores)


def train(epochs,steps):
    saved=torch_load(parent,'cpu')
    train_maps,val_maps=Maps('train',saved),Maps('val',saved)
    ids=val_maps.select(np.random.default_rng(701),20)[:8]
    torch.manual_seed(721)
    rng=np.random.default_rng(721)
    model=SpatialFFF(saved['model_settings']).cuda()
    model.backbone.load_state_dict(saved['model_state_dict'])
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00003)
    best=validation(model,val_maps,ids)
    out.mkdir(exist_ok=True)
    def save(epoch):
        atomic_torch_save(dict(backbone_settings=saved['model_settings'],model_state_dict=model.state_dict(),
                               x_scaler=saved['x_scaler'],y_scaler=saved['y_scaler'],epoch=epoch,
                               validation_energy=best,x_col_names=cfg.x_col_names,y_col_names=cfg.y_col_names,
                               channels=24,dilations=(1,2,4)),out/'best.pt')
    save(0)
    print('Baseline energy',best,'trainable parameters',sum(p.numel() for p in params),flush=True)
    with (out/'training.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['epoch','validation_energy'])
        for epoch in range(1,epochs+1):
            for _ in range(steps):
                x,y=train_maps.patches(rng)
                v=x.flatten(1)
                loss=fff_loss(model,v,y,beta=100.)['loss']/(x.shape[1]*x.shape[2])
                noise=torch.randn(2*len(x),v.shape[1],device='cuda')
                a,b=model.decode(noise,y.repeat(2,1,1,1)).chunk(2)
                def rms(t): return t.square().mean(-1).sqrt()
                es=(rms(a-v)+rms(b-v)-rms(a-b)).mean()/2
                center=model.decode(torch.zeros_like(v),y)
                total=loss+512*es+128*(center-v).square().mean()
                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            score=validation(model,val_maps,ids)
            writer.writerow([epoch,score]);f.flush()
            if score<best:
                best=score
                save(epoch)
            scheduler.step()
            print(epoch,score,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--steps',type=int,default=64)
    a=p.parse_args();train(a.epochs,a.steps)
