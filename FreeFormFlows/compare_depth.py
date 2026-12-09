"""Compare profile recovery and adjacent-layer contrasts on matched held-out sightlines."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from compare_spectral import out, cfg, baseline
from data import load_arrays
from model import ConditionalFreeFormFlow
from utils import torch_load


def test_rows():
    x,y=load_arrays(cfg.data_splits['test'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    with np.load(baseline.parent/'fff_polaris_slos_full_run01/evaluation/posterior_samples.npz') as archive:
        remaining=np.setdiff1d(np.arange(len(x)),archive['test_indices'])
    for seed in (2441,11527):
        old=np.random.default_rng(seed).choice(remaining,8192,replace=False)
        remaining=np.setdiff1d(remaining,old)
    ids=np.random.default_rng(48151).choice(remaining,8192,replace=False)
    frame=pd.read_parquet(cfg.data_splits['test'],columns=['family_id',cfg.y_col_names[0]]).iloc[ids]
    np.testing.assert_allclose(frame[cfg.y_col_names[0]],y[ids,0],rtol=1e-6)
    return x[ids],y[ids],frame.family_id.to_numpy()


@torch.no_grad()
def measure(name,x,y):
    state=torch_load(out/(name+'.pt'),'cpu')
    model=ConditionalFreeFormFlow(**state['model_settings']).cuda().eval()
    model.load_state_dict(state['model_state_dict'])
    sc=state['y_scaler']
    conditions=torch.as_tensor((y-sc['mean'])/sc['scale'],dtype=torch.float32,device='cuda')
    rng=torch.Generator(device='cuda').manual_seed(982)
    rows=[]
    xs=state['x_scaler']
    for start in range(0,len(x),32):
        batch=conditions[start:start+32]
        draws=model.sample(batch,256,rng).reshape(len(batch),256,128)
        med=torch.quantile(draws,.5,dim=1).cpu().numpy()*xs['scale']+xs['mean']
        residual=(med-x[start:start+len(batch)]).reshape(-1,2,64)
        rows.append(np.stack([np.mean(residual**2,-1),np.mean(np.diff(residual,axis=-1)**2,-1)],axis=1))
    return np.concatenate(rows)


if __name__=='__main__':
    x,y,family=test_rows()
    names=['model_fff_best','local_ratios_center_351','local_ratios_center_depth_351',
           'local_ratios_center_461','local_ratios_center_depth_461']
    errors={name:measure(name,x,y) for name in names}
    scores=[(name,*np.sqrt(e.mean(0)).ravel()) for name,e in errors.items()]
    cols=['density','temperature','density_contrast','temperature_contrast']
    result=pd.DataFrame(scores,columns=['checkpoint',*cols])
    print(result.to_string(index=False))
    result.to_csv(out/'depth_comparison.csv',index=False)
    families=np.unique(family)
    sizes=np.array([(family==f).sum() for f in families])
    rng=np.random.default_rng(823)
    ids=rng.integers(len(sizes),size=(5000,len(sizes)))
    def bootstrap(name):
        ss=np.array([errors[name][family==f].sum(0) for f in families])
        return np.sqrt(ss[ids].sum(1)/sizes[ids].sum(1)[:,None,None])
    records=[]
    for seed in (351,461):
        difference=bootstrap(f'local_ratios_center_depth_{seed}')-bootstrap(f'local_ratios_center_{seed}')
        for col,ci in zip(cols,np.quantile(difference,[.025,.975],axis=0).reshape(2,4).T):
            records.append((seed,col,*ci))
    pd.DataFrame(records,columns=['seed','metric','lower','upper']).to_csv(out/'depth_paired_ci.csv',index=False)
    print('test sightlines',len(x),'families',len(families))
