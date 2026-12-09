"""Train a variable-aperture sky conditioner and compare nested areas on the same test rows."""
import argparse
import numpy as np
import pandas as pd
import torch
from sky_pixels import pixels, fresh_test_ids, out as sky_out, cfg, load_arrays
from model import ConditionalFreeFormFlow
from train_spectral import train
from utils import torch_load

out=sky_out.parent/'fff_polaris_slos_multiscale01'
initial=sky_out/'ratios_center_sky_451.pt'


def aperture(y,width):
    """Remove whole outer rings from precomputed 9x9 features."""
    result=y.clone()
    dim=(y.shape[-1]-3)//7
    for i,r in enumerate((1,2,4)):
        available=(width>=2*r+1).to(y.dtype)
        result[:,(1+2*i)*dim:(3+2*i)*dim]*=available[:,None]
        result[:,-3+i]*=available
    return result


@torch.no_grad()
def evaluate(models, data, state):
    x,y,family=data
    scale=x.new_tensor(state['x_scaler']['scale'])
    report=[]
    for name,model,width in models:
        generator=torch.Generator(device='cuda').manual_seed(831)
        cond=aperture(y,torch.full((len(y),),width,device='cuda'))
        errors=[]
        for obs,xb in zip(cond.split(32),x.split(32)):
            samples=model.sample(obs,256,generator).reshape(len(xb),256,128)
            lo,med,hi=torch.quantile(samples,xb.new_tensor([.16,.5,.84]),dim=1)
            stats=torch.stack((((med-xb)*scale).square(),(hi-lo)*scale,((lo<=xb)&(xb<=hi)).float()),dim=1)
            errors.append(stats.reshape(len(obs),3,2,64).mean(-1).cpu().numpy())
        values=np.concatenate(errors)
        for group in ['all',*np.unique(family)]:
            v=values if group=='all' else values[family==group]
            for q,(mse,w,c) in zip(('density','temperature'),v.mean(0).T):
                report.append([name,width,group,len(v),q,np.sqrt(mse),w,c])
    return pd.DataFrame(report,columns=['model','window','family','n','quantity','rmse','width68','coverage68'])


def main(seed):
    saved=torch_load(initial,'cpu')
    packer=ConditionalFreeFormFlow(**saved['model_settings']).cuda()
    data={s:pixels(s,n,5271,saved,window=9,pack=packer.pack_sky_patch)
          for s,n in [('train',262144),('val',8192)]}
    variants=['multiscale_center_fixed','multiscale_center_variable']
    models=[]
    for variant in variants:
        def loader(split,n,state):
            x,y,_=data[split]
            gen=torch.Generator(device='cuda').manual_seed(939)
            width=(torch.tensor([3,5,9],device='cuda')[torch.randint(3,(len(y),),device='cuda',generator=gen)]
                   if variant.endswith('variable') else torch.full((len(y),),3,device='cuda'))
            return x,aperture(y,width)
        train([variant],seed,initial,16,12,8e-5,262144,512,128,'',loader,out)
        s=torch_load(out/(f'{variant}_{seed}.pt'),'cpu')
        model=ConditionalFreeFormFlow(**s['model_settings']).cuda().eval()
        model.load_state_dict(s['model_state_dict'])
        models.extend((variant,model,size) for size in ([3,5,9] if variant.endswith('variable') else [3]))
    # Use the original 3x3 parameters embedded in the expanded representation as an exact reference.
    original=ConditionalFreeFormFlow(**dict(saved['model_settings'],multiscale_sky=True)).cuda().eval()
    weights=original.state_dict()
    for k,v in saved['model_state_dict'].items():
        if weights[k].shape==v.shape:
            weights[k].copy_(v)
        else:
            weights[k].zero_()
            weights[k][:,:v.shape[1]].copy_(v)
    original.load_state_dict(weights)
    models.insert(0,('original_3x3',original,3))
    excluded=fresh_test_ids()
    x,_=load_arrays(cfg.data_splits['test'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    prev=np.random.default_rng(49107).choice(np.setdiff1d(np.arange(len(x)),excluded),8192,replace=False)
    test=pixels('test',8192,82103,saved,np.union1d(excluded,prev),window=9,pack=packer.pack_sky_patch)
    for split,obs in [('val',data['val']),('test',test)]:
        scores=evaluate(models,obs,saved)
        scores.to_csv(out/f'{split}_metrics_{seed}.csv',index=False)
        print(split,scores[scores.family=='all'].to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=935)
    main(parser.parse_args().seed)
