"""Fit equal-tailed interval endpoints on validation PIT ranks for a frozen POLARIS flow."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from compare_spectral import observations,out
import config_polaris_slos_spectral as cfg
from data import load_arrays
from model import ConditionalFreeFormFlow
from utils import torch_load


def calibration_data():
    x,y=load_arrays(cfg.data_splits['val'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    previous=np.union1d(np.random.RandomState(cfg.split_seed).permutation(len(x))[:cfg.val_size+1024],
                        np.random.default_rng(813).choice(len(x),4096,replace=False))
    remaining=np.setdiff1d(np.arange(len(x)),previous)
    prior_eval=np.random.default_rng(2441).choice(remaining,8192,replace=False)
    excluded=np.union1d(np.union1d(prior_eval,previous),
                        np.random.default_rng(9021).choice(len(x),8192,replace=False))
    remaining=np.setdiff1d(np.arange(len(x)),excluded)
    current_eval=np.random.default_rng(11527).choice(remaining,8192,replace=False)
    ids=np.random.default_rng(3305).choice(np.setdiff1d(remaining,current_eval),8192,replace=False)
    return x[ids],y[ids]


@torch.no_grad()
def quantities(checkpoint,split,levels=None):
    saved=torch_load(checkpoint,'cpu')
    model=ConditionalFreeFormFlow(**saved['model_settings']).cuda().eval()
    model.load_state_dict(saved['model_state_dict'])
    if split=='calibrate':
        truth,y=calibration_data()
    else:
        truth,y,_=observations(split)
    xs,ys=saved['x_scaler'],saved['y_scaler']
    x=torch.tensor((truth-xs['mean'])/xs['scale'],device='cuda',dtype=torch.float32)
    y=torch.tensor((y-ys['mean'])/ys['scale'],device='cuda',dtype=torch.float32)
    rng=torch.Generator(device='cuda').manual_seed(771 if split!='calibrate' else 525)
    ranks=[]
    metrics=[]
    for xb,yb in zip(x.split(32),y.split(32)):
        samples=model.sample(yb,256,rng).reshape(len(yb),256,-1)
        if split=='calibrate':
            ranks.append(((samples<xb[:,None,:]).sum(1).float()+.5).div(257).cpu().numpy())
        else:
            ordered=samples.sort(1).values
            q=torch.tensor(levels.T,dtype=torch.float32,device='cuda')*255
            def get(index):
                return ordered.gather(1,index.long()[None,:,:].expand(len(yb),-1,-1))
            bounds=torch.lerp(get(q.floor()),get(q.ceil()),q.frac()[None,:,:])
            lo90,lo68,hi68,hi90=bounds.unbind(1)
            metrics.append(torch.stack(((hi68-lo68),((lo68<=xb)&(xb<=hi68)).float(),
                                         ((lo90<=xb)&(xb<=hi90)).float()),dim=1).cpu().numpy())
    if split=='calibrate':
        probabilities=np.concatenate(ranks)
        levels=[]
        for i in range(128):
            first=(i//64)*64
            neighborhood=probabilities[:,max(first,i-2):min(first+64,i+3)]
            levels.append(np.quantile(neighborhood,[.05,.16,.84,.95]))
        return np.array(levels)
    result=np.concatenate(metrics)
    result[:,0,:]*=xs['scale']
    return pd.DataFrame([dict(quantity=name,width68=w,coverage68=c68,coverage90=c90)
                         for name,sl in [('density',slice(0,64)),('temperature',slice(64,128))]
                         for w,c68,c90 in [result[:,:,sl].mean(axis=(0,2))]])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('split',choices=['calibrate','val','test'])
    args=p.parse_args()
    path=Path(args.checkpoint)
    target=out/(path.stem+'_interval_levels.csv')
    if args.split=='calibrate':
        levels=quantities(path,'calibrate')
        np.savetxt(target,levels,delimiter=',',header='lower90,lower68,upper68,upper90',comments='')
    else:
        levels=np.loadtxt(target,delimiter=',',skiprows=1)
        results=quantities(path,args.split,levels)
        results.to_csv(out/(args.split+'_'+path.stem+'_calibrated.csv'),index=False)
        print(results.to_string(index=False))
