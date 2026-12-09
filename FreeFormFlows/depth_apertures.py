"""Matched trials of depth-specific versus shared sky aperture weights."""
import numpy as np
import pandas as pd
import torch
from multiscale_sky import aperture, out as parent
from sky_pixels import pixels, fresh_test_ids, cfg, load_arrays
from model import ConditionalFreeFormFlow
from train_spectral import train
from utils import torch_load

out=parent.parent/'fff_polaris_slos_depth_apertures01'
initial=parent/'multiscale_center_variable_948.pt'


@torch.no_grad()
def evaluate(name, model, data, scale):
    x,y,families=data
    rng=torch.Generator(device='cuda').manual_seed(342)
    errors=[]
    for xb,yb in zip(x.split(16),y.split(16)):
        draws=model.sample(yb,256,rng).reshape(len(xb),256,128)
        lo,mid,hi=torch.quantile(draws,xb.new_tensor([.16,.5,.84]),dim=1)
        errors.append(torch.stack((((mid-xb)*scale).square(),(hi-lo)*scale,
                                   ((lo<=xb)&(xb<=hi)).float()),1).cpu().numpy())
    v=np.concatenate(errors).reshape(len(x),3,2,64)
    rows=[]
    for group,series in [('all',v.mean(axis=(0,3))[None]),('layer',v.mean(0).transpose(2,0,1)),
                         ('family',np.stack([v[families==f].mean(axis=(0,3)) for f in np.unique(families)]))]:
        indices=np.unique(families) if group=='family' else range(len(series))
        for i,entry in zip(indices,series):
            for q,(mse,w,c) in zip(('density','temperature'),entry.T):
                rows.append((name,group,i,q,np.sqrt(mse),w,c))
    return rows


def main():
    state=torch_load(initial,'cpu')
    packer=ConditionalFreeFormFlow(**state['model_settings']).cuda()
    datasets={split:pixels(split,n,6712,state,window=9,pack=packer.pack_sky_patch)
              for split,n in [('train',262144),('val',8192)]}
    def loader(split,n,saved):
        x,y,_=datasets[split]
        rng=torch.Generator(device='cuda').manual_seed(881)
        widths=torch.tensor([3,5,9],device='cuda')[torch.randint(3,(len(y),),generator=rng,device='cuda')]
        return x,aperture(y,widths)
    variants=['multiscale_center_shared','multiscale_center_depth']
    for seed in (615,742):
        train(variants,seed,initial,12,12,8e-5,262144,512,128,'',loader,out)
    excluded=fresh_test_ids()
    x,_=load_arrays(cfg.data_splits['test'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    for seed in (49107,82103):
        pool=np.setdiff1d(np.arange(len(x)),excluded)
        excluded=np.union1d(excluded,np.random.default_rng(seed).choice(pool,8192,replace=False))
    test=pixels('test',8192,17821,state,excluded,window=9,pack=packer.pack_sky_patch)
    rows=[]
    for name in ['original']+[f'{v}_{s}' for s in (615,742) for v in variants]:
        saved=torch_load(initial if name=='original' else out/(name+'.pt'),'cpu')
        model=ConditionalFreeFormFlow(**saved['model_settings']).cuda().eval()
        model.load_state_dict(saved['model_state_dict'])
        rows.extend(evaluate(name,model,test,test[0].new_tensor(saved['x_scaler']['scale'])))
        if model.aperture_logits is not None:
            weights=model.aperture_weights(torch.ones(3,device='cuda')).detach().cpu().numpy()
            pd.DataFrame(weights,columns=['3x3','5x5','9x9']).to_csv(out/(name+'_weights.csv'),index_label='layer')
    scores=pd.DataFrame(rows,columns=['model','group','index','quantity','rmse','width68','coverage68'])
    scores.to_csv(out/'test.csv',index=False)
    print(scores.query("group=='all'").to_string(index=False))

if __name__=='__main__':
    main()
