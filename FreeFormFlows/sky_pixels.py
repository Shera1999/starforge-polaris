"""Matched POLARIS trials with central spectra and 3-by-3 sky context."""
import argparse
import numpy as np
import pandas as pd
import torch
from compare_spectral import out as spectral_out, cfg, baseline
from data import load_arrays
from train_spectral import train
from model import ConditionalFreeFormFlow
from utils import torch_load

out=spectral_out.parent/'fff_polaris_slos_sky01'
initial=spectral_out/'model_fff_best.pt'
offsets=[(0,0)]+[(r,c) for r in (-1,0,1) for c in (-1,0,1) if (r,c)!=(0,0)]


def pixels(split,n,seed,saved,exclude=None,window=3,pack=None):
    x,y=load_arrays(cfg.data_splits[split],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    pool=len(x) if exclude is None else np.setdiff1d(np.arange(len(x)),exclude)
    ids=np.random.default_rng(seed).choice(pool,n,replace=False)
    columns=['snapshot','box_id','view','family_id','pix_row','pix_col',cfg.y_col_names[0]]
    frame=pd.read_parquet(cfg.data_splits[split],columns=columns)
    def at(key,idx):
        return frame[key].to_numpy()[idx]
    r,c=at('pix_row',ids).astype(int),at('pix_col',ids).astype(int)
    ys=saved['y_scaler']
    radius=window//2
    locations=offsets if pack is None else [(dr,dc) for dr in range(-radius,radius+1) for dc in range(-radius,radius+1)]
    features=np.empty((n,len(locations),y.shape[1]),dtype=np.float32)
    for k,(dy,dx) in enumerate(locations):
        valid=(r+dy>=0)&(r+dy<64)&(c+dx>=0)&(c+dx<64)
        idx=ids+np.where(valid,dy*64+dx,0)
        for key in columns[:4]:
            np.testing.assert_array_equal(at(key,ids),at(key,idx))
        np.testing.assert_array_equal(at('pix_row',idx),r+dy*valid)
        np.testing.assert_array_equal(at('pix_col',idx),c+dx*valid)
        vals=y[idx]
        np.testing.assert_allclose(vals[:,0],at(cfg.y_col_names[0],idx),rtol=1e-6)
        features[:,k]=(vals-ys['mean'])/ys['scale']
    xs=saved['x_scaler']
    truth=torch.tensor((x[ids]-xs['mean'])/xs['scale'],device='cuda',dtype=torch.float32)
    if pack is None:
        context=torch.from_numpy(features).cuda()
    else:
        context=torch.cat([pack(torch.from_numpy(chunk).cuda().reshape(-1,window,window,y.shape[1]))
                           for chunk in np.array_split(features,max(1,int(np.ceil(n/512))))])
    return truth,context,at('family_id',ids)


def train_trials():
    saved=torch_load(initial,'cpu')
    data={key:pixels(key,n,9041,saved) for key,n in [('train',524288),('val',8192)]}
    for seed in (392,451):
        for sky in (False,True):
            name='ratios_center_sky' if sky else 'ratios_center'
            def loader(split,n,state):
                x,y,_=data[split]
                return x,y.flatten(1) if sky else y[:,0].contiguous()
            train([name],seed,initial,12,12,8e-5,524288,512,128,'',loader,out)


def fresh_test_ids():
    x,_=load_arrays(cfg.data_splits['test'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    with np.load(baseline.parent/'fff_polaris_slos_full_run01/evaluation/posterior_samples.npz') as f:
        excluded=f['test_indices']
    for seed in (2441,11527,48151):
        pool=np.setdiff1d(np.arange(len(x)),excluded)
        excluded=np.union1d(excluded,np.random.default_rng(seed).choice(pool,8192,replace=False))
    return excluded


@torch.no_grad()
def evaluate():
    saved=torch_load(initial,'cpu')
    x,y,family=pixels('test',8192,49107,saved,fresh_test_ids())
    scales=torch.tensor(saved['x_scaler']['scale'],device='cuda',dtype=torch.float32)
    rows=[]
    for name in ['original']+[f'{kind}_{seed}' for seed in (392,451) for kind in ('ratios_center','ratios_center_sky')]:
        state=torch_load(initial if name=='original' else out/(name+'.pt'),'cpu')
        model=ConditionalFreeFormFlow(**state['model_settings']).cuda().eval()
        model.load_state_dict(state['model_state_dict'])
        rng=torch.Generator(device='cuda').manual_seed(927)
        accum=[]
        for xb,patch in zip(x.split(16),y.split(16)):
            cond=patch.flatten(1) if model.sky_context else patch[:,0].contiguous()
            sample=model.sample(cond,256,rng).reshape(len(xb),256,128)
            levels=torch.tensor([.05,.16,.5,.84,.95],device='cuda')
            a,b,med,d,e=torch.quantile(sample,levels,dim=1).unbind(0)
            stats=torch.stack([((med-xb)*scales).square(),(d-b)*scales,
                               ((b<=xb)&(xb<=d)).float(),((a<=xb)&(xb<=e)).float()],dim=1)
            accum.append(stats.reshape(len(xb),4,2,64).mean(-1).cpu().numpy())
        values=np.concatenate(accum)
        for fam in ['all',*np.unique(family)]:
            selected=values if fam=='all' else values[family==fam]
            for quantity,stats in zip(('density','temperature'),selected.mean(0).T):
                mse,width,c68,c90=stats
                rows.append([name,fam,len(selected),quantity,np.sqrt(mse),width,c68,c90])
        print(f"Scored {name} on {len(x)} sightlines",flush=True)
    df=pd.DataFrame(rows,columns=['model','family','sightlines','quantity','rmse','width68','coverage68','coverage90'])
    df.to_csv(out/'test_metrics.csv',index=False)
    print(df[df.family=='all'].to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','evaluate'])
    if parser.parse_args().action=='train':
        train_trials()
    else:
        evaluate()
