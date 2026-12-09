"""Paired whole-map FFF evaluation with validation-only spread calibration."""
import json
import numpy as np
import pandas as pd
import torch
from spatial_fff import SpatialFFF
from train_spatial_fff import Maps, parent, out
from utils import torch_load


@torch.no_grad()
def measure(model, maps, ids, seed, factors=None, draws_per_map=128):
    if draws_per_map < 4 or draws_per_map % 4:
        raise ValueError("draws_per_map must be a positive multiple of four")
    rows=[]
    bounds=[]
    for i in ids:
        truth,y=maps.tensors(i,slice(None),slice(None))
        rng=torch.Generator(device=y.device).manual_seed(seed+i)
        subset=torch.as_tensor(np.random.default_rng(seed+i).choice(4096,256,replace=False),device=y.device)
        kept=[]
        total=torch.zeros_like(truth)
        es=0.
        lag_moments={lag:None for lag in (1,4)}
        for _ in range(draws_per_map//4):
            draws=model.sample_maps(y,4,rng)
            total+=draws.sum(0)
            kept.append(draws.flatten(1,2)[:,subset])
            a,b=draws.chunk(2)
            def norm(v): return v.flatten(1).square().mean(1).sqrt()
            es+=((norm(a-truth)+norm(b-truth)-norm(a-b)).mean()/(draws_per_map/2)).item()
            for lag in lag_moments:
                # Compare the expected square root of absolute sky increments with truth.
                moments=[(draws[:,lag:]-draws[:,:-lag]).abs().sqrt().sum(0),
                         (draws[:,:,lag:]-draws[:,:,:-lag]).abs().sqrt().sum(0)]
                if lag_moments[lag] is None:
                    lag_moments[lag]=moments
                else:
                    for t,v in zip(lag_moments[lag],moments): t.add_(v)
        mean=total/draws_per_map
        physical_scale=truth.new_tensor(maps.saved['x_scaler']['scale'])
        mse=((mean-truth)*physical_scale).square().reshape(-1,2,64).mean((0,2)).cpu().numpy()
        t=truth.flatten(0,1)[subset]
        mu=mean.flatten(0,1)[subset]
        q=torch.quantile(torch.cat(kept),truth.new_tensor([.05,.16,.84,.95]),dim=0)
        # Standardized residuals and centered interval endpoints suffice for scalar calibration.
        residual=(t-mu).reshape(-1,2,64).cpu().numpy()
        endpoints=(q-mu).reshape(4,-1,2,64).cpu().numpy()
        bounds.append((residual,endpoints))
        vg={}
        for lag,(vertical,horizontal) in lag_moments.items():
            diffs=[(vertical/draws_per_map-(truth[lag:]-truth[:-lag]).abs().sqrt()).square(),
                   (horizontal/draws_per_map-(truth[:,lag:]-truth[:,:-lag]).abs().sqrt()).square()]
            vg[lag]=torch.stack([v.reshape(-1,2,64).mean((0,2)) for v in diffs]).mean(0).cpu().numpy()
        for k,label in enumerate(('density','temperature')):
            row=dict(map_id=i,family=int(maps.family[i]),quantity=label,mse=mse[k],rmse=np.sqrt(mse[k]),
                     energy=es,variogram1=vg[1][k],variogram4=vg[4][k])
            for treatment,s in [('raw',1.),('calibrated',1. if factors is None else factors[k])]:
                lo90,lo68,hi68,hi90=endpoints[:,:,k,:]*s
                r=residual[:,k,:]
                row[treatment+'_coverage68']=np.mean((lo68<=r)&(r<=hi68))
                row[treatment+'_coverage90']=np.mean((lo90<=r)&(r<=hi90))
                row[treatment+'_width68']=np.mean((hi68-lo68)*maps.saved['x_scaler']['scale'][64*k:64*(k+1)])
            rows.append(row)
    return pd.DataFrame(rows),bounds


def fit(bounds):
    r=np.concatenate([v[0] for v in bounds])
    q=np.concatenate([v[1] for v in bounds],axis=1)
    factors=[]
    for k in range(2):
        # A grid also handles asymmetric intervals whose endpoints can lie on the same side of the mean.
        def miss(s):
            covered=(q[1,:,k]*s<=r[:,k]) & (r[:,k]<=q[2,:,k]*s)
            return abs(covered.mean()-.68)
        grid=np.linspace(.4,2.5,211)
        factors.append(float(min(grid,key=miss)))
    return factors


def main():
    state=torch_load(out/'best.pt','cpu')
    source=torch_load(parent,'cpu')
    val,test=Maps('val',source),Maps('test',source)
    calibration_ids=val.select(np.random.default_rng(701),20)[8:]
    test_ids=test.select(np.random.default_rng(97413),16)
    results=[]
    calibration={}
    for name in ['per_pixel','spatial']:
        model=SpatialFFF(state['backbone_settings'],state['channels'],state['dilations']).cuda().eval()
        if name=='spatial': model.load_state_dict(state['model_state_dict'])
        else: model.backbone.load_state_dict(source['model_state_dict'])
        _,bounds=measure(model,val,calibration_ids,6021)
        factors=fit(bounds)
        calibration[name]=factors
        scores,_=measure(model,test,test_ids,9702,factors)
        scores['model']=name
        results.append(scores)
        print(name,factors,flush=True)
    (out/'calibration.json').write_text(json.dumps(dict(order=['density','temperature'],factors=calibration,
        validation_map_ids=calibration_ids,validation_families=val.family[calibration_ids].tolist()),indent=2))
    df=pd.concat(results,ignore_index=True)
    df.to_csv(out/'test_by_map.csv',index=False)
    table=df.groupby(['model','quantity']).mean(numeric_only=True).drop(columns=['family','map_id','rmse'])
    table['rmse']=np.sqrt(table.pop('mse'))
    table.to_csv(out/'test_summary.csv')
    print(table.to_string())

if __name__=='__main__':main()
