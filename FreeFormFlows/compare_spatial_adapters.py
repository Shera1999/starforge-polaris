"""Sequential CPU pilot comparing independent versus spatial adapters on the same 9x9 backbone."""
import argparse
import csv
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from evaluate_spatial_fff import measure, fit
from loss import fff_loss
from spatial_fff import SpatialFFF
from train_spatial_fff import Maps, cfg, out as joint_dir
from utils import atomic_torch_save, torch_load

root=Path(cfg.output_dir).parent
parent=root/'fff_polaris_slos_multiscale01/multiscale_center_variable_948.pt'
out=root/'fff_polaris_9x9_adapter_pilot01'
SEEDS=(174,293)
DRAW_COUNT=32


def ring_features(raw, backbone, top=0, left=0, side=64):
    """Summarize rings in the original map even if the training crop ends mid-map."""
    feat=backbone._pixel_features(raw)
    center=feat[top:top+side,left:left+side]
    rr=torch.arange(top,top+side,device=raw.device)
    cc=torch.arange(left,left+side,device=raw.device)
    parts=[center]
    for inner,outer in ((0,1),(1,2),(2,4)):
        signed=torch.zeros_like(center)
        absolute=torch.zeros_like(center)
        count=0
        for dr in range(-outer,outer+1):
            for dc in range(-outer,outer+1):
                if max(abs(dr),abs(dc))<=inner:
                    continue
                r,c=rr+dr,cc+dc
                valid=(r>=0)[:,None]&(r<64)[:,None]&(c>=0)[None,:]&(c<64)[None,:]
                delta=(feat[r.clamp(0,63)[:,None],c.clamp(0,63)[None,:]]-center)*valid[:,:,None]
                signed+=delta
                absolute+=delta.abs()
                count+=1
        parts.extend([signed/count,absolute/count])
    return torch.cat([*parts,torch.ones_like(center[:,:,:3])],-1)


class PreparedMaps:
    def __init__(self,raw,backbone):
        self.raw,self.backbone=raw,backbone
        self.saved,self.family=raw.saved,raw.family

    @lru_cache(maxsize=12)
    def full(self,index):
        x,y=self.raw.tensors(index,slice(None),slice(None))
        return x,ring_features(y,self.backbone)

    def tensors(self,index,r,c):
        x,y=self.full(index)
        return x[r,c],y[r,c]

    def crop(self,rng):
        side=int(rng.choice([12,16,24]))
        i=int(rng.integers(len(self.raw.x)))
        r,c=rng.integers(65-side,size=2)
        x,y=self.raw.tensors(i,slice(None),slice(None))
        v=ring_features(y,self.backbone,r,c,side)
        x=x[r:r+side,c:c+side]
        k=int(rng.integers(4))
        x,v=x.rot90(k,(0,1)),v.rot90(k,(0,1))
        if rng.random()<.5:
            x,v=x.flip((1,)),v.flip((1,))
        return x[None],v[None]


def make(state,arm):
    spatial=(arm!='A')
    m=SpatialFFF(state['model_settings'],24 if spatial else 42,kernel=3 if spatial else 1)
    m.backbone.load_state_dict(state['model_state_dict'])
    return m


def restore(path):
    s=torch_load(path,'cpu')
    m=SpatialFFF(s['backbone_settings'],s['channels'],s.get('dilations',(1,2,4)),s.get('kernel',3))
    m.load_state_dict(s['model_state_dict'])
    return m.eval()


def score(name,model,maps,ids,draws=DRAW_COUNT,factors=None):
    df,bounds=measure(model,maps,ids,3395,factors=factors,draws_per_map=draws)
    df['model']=name
    return df,bounds


def summary(df):
    s=df.groupby(['model','quantity']).mean(numeric_only=True).drop(columns=['map_id','family','rmse'])
    s['rmse']=np.sqrt(s.pop('mse'))
    return s


def train(arm,seed,state,maps,val,ids,epochs,steps):
    label=f'{arm}{seed}'
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=make(state,arm)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00003)
    history=[]
    best=float('inf')
    for epoch in range(epochs+1):
        if epoch:
            for _ in range(steps):
                x,y=maps.crop(rng)
                v=x.flatten(1)
                objective=fff_loss(model,v,y,beta=100.)['loss']/np.prod(x.shape[1:3])
                a,b=model.decode(torch.randn(2,v.shape[1]),y.repeat(2,1,1,1)).chunk(2)
                def rms(w): return w.square().mean(-1).sqrt()
                energy=(rms(a-v)+rms(b-v)-rms(a-b)).mean()/2
                center=model.decode(torch.zeros_like(v),y)
                opt.zero_grad(set_to_none=True)
                (objective+512*energy+128*(center-v).square().mean()).backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                time.sleep(.01)
            schedule.step()
        with torch.no_grad():
            ener=[]
            rng_val=torch.Generator().manual_seed(6517)
            for i in ids:
                x,y=val.full(i)
                a,b=model.sample_maps(y,2,rng_val)
                def norm(w): return w.square().mean().sqrt()
                ener.append(float((norm(a-x)+norm(b-x)-norm(a-b))/2))
        value=np.mean(ener)
        history.append([epoch,value])
        if value<best:
            best=value
            atomic_torch_save(dict(backbone_settings=state['model_settings'],model_state_dict=model.state_dict(),
                                  channels=42 if arm=='A' else 24,kernel=1 if arm=='A' else 3,epoch=epoch,
                                  seed=seed,trainable=sum(p.numel() for p in params),
                                  **{k:state[k] for k in ('x_scaler','y_scaler','x_col_names','y_col_names')}),
                              out/(label+'.pt'))
        print(label,epoch,value,flush=True)
    pd.DataFrame(history,columns=['epoch','energy']).to_csv(out/(label+'.csv'),index=False)


def main(epochs,steps):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    out.mkdir(exist_ok=True)
    state=torch_load(parent,'cpu')
    base=make(state,'B').eval()
    rawval=Maps('val',state,'cpu')
    val=PreparedMaps(rawval,base.backbone)
    # Three family-disjoint subsets: checkpoint selection, independent comparison, calibration.
    keys=rawval.select(np.random.default_rng(1872),24)
    trainval,comparison,calibration=keys[:6],keys[6:14],keys[14:]
    old=restore(joint_dir/'best.pt')
    old_scores,_=score('previous_joint',old,rawval,comparison)
    base_scores,_=score('parent',base,val,comparison)
    frames=[base_scores,old_scores]
    print('BASELINES',summary(pd.concat(frames)).to_string(),flush=True)
    trainmaps=PreparedMaps(Maps('train',state,'cpu'),base.backbone)
    for seed in SEEDS:
        for arm in ('A','B'):
            train(arm,seed,state,trainmaps,val,trainval,epochs,steps)
            name=f'{arm}{seed}'
            df,_=score(name,restore(out/(name+'.pt')),val,comparison)
            frames.append(df)
    df=pd.concat(frames)
    df.to_csv(out/'validation_maps.csv',index=False)
    tab=summary(df)
    tab.to_csv(out/'validation.csv')
    # Equal-weight relative RMSE per quantity, average across replication seeds for architecture selection.
    relative=tab.rmse.unstack().div(tab.rmse.unstack().loc['parent']).mean(axis=1)
    rank={arm:float(relative[[f'{arm}{s}' for s in SEEDS]].mean()) for arm in ('A','B')}
    rank.update({name:float(relative[name]) for name in ('parent','previous_joint')})
    winner=min(rank,key=rank.get)
    selected=min([f'{winner}{s}' for s in SEEDS],key=relative.get) if winner in ('A','B') else winner
    print('Validation relative RMSE',rank,'selected',selected,flush=True)
    # Lock selection before looking at any test maps. Compare to both existing models.
    names=list(dict.fromkeys(['parent','previous_joint',selected]))
    model_dict={'parent':base,'previous_joint':old}
    if selected not in model_dict:
        model_dict[selected]=restore(out/(selected+'.pt'))
    test=Maps('test',state,'cpu')
    used=set(test.family[test.select(np.random.default_rng(97413),16)])
    rng=np.random.default_rng(63971)
    fam=rng.choice(sorted(set(test.family)-used),12,replace=False)
    testids=[int(rng.choice(np.flatnonzero(test.family==f))) for f in fam]
    prepared=PreparedMaps(test,base.backbone)
    factors={}
    for name in dict.fromkeys([*tab.index.get_level_values('model')]):
        m=model_dict.get(name)
        if m is None: m=restore(out/(name+'.pt'))
        raw= name=='previous_joint'
        _,bounds=score(name,m,rawval if raw else val,calibration)
        factors[name]=fit(bounds)
        # Coverage and width at validation-fitted scale on independent selection-comparison families.
        calibrated,_=score(name,m,rawval if raw else val,comparison,factors=factors[name])
        calibrated.to_csv(out/(name+'_calibrated_validation.csv'),index=False)
    frames=[]
    for name in names:
        result,_=score(name,model_dict[name],test if name=='previous_joint' else prepared,testids,factors=factors[name])
        frames.append(result)
    test_df=pd.concat(frames)
    test_df.to_csv(out/'test_maps.csv',index=False)
    summary(test_df).to_csv(out/'test.csv')
    (out/'selection.json').write_text(json.dumps(dict(selected=selected,scores=rank,factors=factors,
        validation_selection=trainval,validation_comparison=comparison,validation_calibration=calibration,
        test_maps=testids,draws=DRAW_COUNT,epochs=epochs,steps=steps),indent=2))
    calibrated=pd.concat([pd.read_csv(out/(name+'_calibrated_validation.csv')) for name in factors])
    summary(calibrated).to_csv(out/'validation.csv')
    print('TEST',summary(test_df).to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',default=4,type=int)
    p.add_argument('--steps',default=80,type=int)
    a=p.parse_args()
    main(a.epochs,a.steps)
