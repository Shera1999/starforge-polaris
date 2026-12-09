"""Paired validation/test comparison and cross-family spectral-neighbor diagnostics."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import config_polaris_slos_spectral as cfg
from data import load_arrays
from utils import torch_load

out=Path(cfg.output_dir)
baseline=Path(cfg.parent_checkpoint).parent
spec=importlib.util.spec_from_file_location('profile_metrics',baseline/'compare_profiles.py')
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
metrics.out=out
metrics.previous=baseline


def observations(split):
    x,y=load_arrays(cfg.data_splits[split],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    if split=='val':
        excluded=np.union1d(np.random.RandomState(cfg.split_seed).permutation(len(x))[:cfg.val_size+1024],
                            np.random.default_rng(813).choice(len(x),4096,replace=False))
    else:
        with np.load(baseline.parent/'fff_polaris_slos_full_run01/evaluation/posterior_samples.npz') as f:
            excluded=f['test_indices']
    pool=np.setdiff1d(np.arange(len(x)),excluded)
    old=np.random.default_rng(2441).choice(pool,8192,replace=False)
    exclude=np.union1d(excluded,old)
    if split=='val':
        exclude=np.union1d(exclude,np.random.default_rng(9021).choice(len(x),8192,replace=False))
    ids=np.random.default_rng(11527).choice(np.setdiff1d(np.arange(len(x)),exclude),8192,replace=False)
    frame=pd.read_parquet(cfg.data_splits[split],columns=['family_id',cfg.y_col_names[0]])
    np.testing.assert_allclose(frame.iloc[ids][cfg.y_col_names[0]],y[ids,0],rtol=1e-6)
    return x[ids],y[ids],frame.iloc[ids].family_id.to_numpy()


def neighbors(data):
    truth,query,_=data
    x,y=load_arrays(cfg.data_splits['train'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    rng=np.random.default_rng(512)
    idx=rng.choice(len(x),131072,replace=False)
    saved=torch_load(cfg.parent_checkpoint,'cpu')
    sc=saved['y_scaler']
    def standard(a):
        return torch.as_tensor((a-sc['mean'])/sc['scale'],dtype=torch.float32,device='cuda')
    ref=standard(y[idx])
    neighbors=[]
    distances=[]
    for batch in standard(query).split(128):
        distance,which=torch.cdist(batch,ref).min(dim=1)
        neighbors.extend(which.cpu().tolist())
        distances.extend(distance.cpu().tolist())
    rows=[]
    near=np.asarray(x[idx[np.asarray(neighbors)]])
    for match,reference in [('nearest',near),('random',np.asarray(x[idx[:len(query)]]))]:
        for label,sl in [('density',slice(0,64)),('temperature',slice(64,128))]:
            diff=reference[:,sl]-truth[:,sl]
            coarse=diff.reshape(-1,8,8).mean(-1)
            for cohort,mask in [('all',np.ones(len(diff),bool)),('closest_quartile',distances<=np.quantile(distances,.25))]:
                mean=diff[mask].mean(-1)
                broad=coarse[mask]-mean[:,None]
                fine=diff[mask].reshape(-1,8,8)-coarse[mask,:,None]
                rows.append([match,cohort,label,*[float(np.sqrt(np.mean(v**2))) for v in (diff[mask],mean,broad,fine)]])
    pd.DataFrame(rows,columns=['match','cohort','quantity','rmse','profile_mean','broad_shape','within_8_layers']).to_csv(out/'neighbors.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    p.add_argument('names',nargs='+')
    args=p.parse_args()
    data=observations(args.split)
    for name in args.names:
        if name=='neighbors':
            neighbors(data)
        else:
            metrics.score(name,args.split,data)
