"""Controlled SLOS depth and frozen-adapter spacing pilot, CPU only."""
import csv
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from model import ConditionalFreeFormFlow
from spatial_fff import SpatialFFF
from train_spatial_fff import Maps,parent
from evaluate_spatial_fff import measure
from loss import fff_loss
from utils import atomic_torch_save,torch_load

out=parent.parent.parent/'fff_polaris_depth_dilation01'
seeds=(3119,4521)
epochs,steps=4,64
positions=(2,4,6)


def expand(state,depth):
    settings=dict(state['model_settings'],blocks=depth)
    m=ConditionalFreeFormFlow(**settings)
    missing,unexpected=m.load_state_dict(state['model_state_dict'],strict=False)
    assert not unexpected and all('.blocks.' in k and int(k.split('.blocks.')[1].split('.')[0])>=2 for k in missing)
    for module in (m.encoder,m.decoder):
        for block in module.blocks[2:]:
            torch.nn.init.zeros_(block.linear2.weight)
            torch.nn.init.zeros_(block.linear2.bias)
    return m,settings


class PixelMaps(torch.nn.Module):
    def __init__(self,m):
        super().__init__()
        self.m=m

    def sample_maps(self,y,draws,generator=None):
        z=torch.randn(draws,*y.shape[:2],self.m.x_dim,generator=generator)
        return self.m.decode(z,y.expand(draws,*y.shape))


def data_batch(data,rng,spatial):
    if not spatial:
        ids=rng.integers(len(data.x)*4096,size=256)
        return data.tensors(ids//4096,(ids%4096)//64,ids%64)
    side=int(rng.choice([16,24,32]))
    i=int(rng.integers(len(data.x)))
    r,c=rng.integers(65-side,size=2)
    x,y=data.tensors(i,slice(r,r+side),slice(c,c+side))
    k=int(rng.integers(4))
    x,y=x.rot90(k,(0,1)),y.rot90(k,(0,1))
    if rng.random()<.5: x,y=x.flip((1,)),y.flip((1,))
    return x[None].flatten(1),y[None]


@torch.no_grad()
def validation(m,val_data,spatial,scale):
    gen=torch.Generator().manual_seed(746)
    sampler=m if spatial else PixelMaps(m)
    terms=[]
    for x,y in val_data:
        samples=sampler.sample_maps(y,8,gen)
        a,b=samples.chunk(2)
        def norm(t):return t.flatten(1).square().mean(1).sqrt()
        e=(norm(a-x)+norm(b-x)-norm(a-b)).mean()/2
        mse=((samples.mean(0)-x)*scale).square().reshape(-1,2,64).mean((0,2))
        terms.append([e.item(),*mse.tolist()])
    v=np.mean(terms,axis=0)
    return [v[0],*np.sqrt(v[1:])]


def trial(state,label,seed,data,val_data,spatial=False,depth=8,dilations=None):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    settings=dict(state['model_settings'],blocks=depth)
    if spatial:
        m=SpatialFFF(settings,dilations=dilations,after_blocks=positions)
        m.backbone.load_state_dict(state['model_state_dict'])
    else:
        m,settings=expand(state,depth)
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003 if spatial else 2e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=3e-5 if spatial else 3e-6)
    best=float('inf')
    seen=0
    elapsed=0.
    torch.manual_seed(seed)
    scale=torch.tensor(state['x_scaler']['scale'],dtype=torch.float32)
    with (out/(label+'.csv')).open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','training_seconds','sightlines','energy','density_rmse','temperature_rmse'])
        for epoch in range(epochs+1):
            if epoch:
                start=time.perf_counter()
                for _ in range(steps):
                    v,y=data_batch(data,rng,spatial)
                    count=v.numel()//128
                    seen+=count
                    obj=fff_loss(m,v,y,beta=100.)['loss']/(count/len(v))
                    double_y=torch.cat((y,y))
                    a,b=m.decode(torch.randn(2*len(v),v.shape[-1]),double_y).chunk(2)
                    def rms(t):return t.square().mean(-1).sqrt()
                    es=(rms(a-v)+rms(b-v)-rms(a-b)).mean()/2
                    center=m.decode(torch.zeros_like(v),y)
                    opt.zero_grad(set_to_none=True)
                    (obj+512*es+128*(center-v).square().mean()).backward()
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    opt.step()
                sched.step()
                elapsed+=time.perf_counter()-start
            score=validation(m,val_data,spatial,scale)
            writer.writerow([epoch,elapsed,seen,*score]);f.flush()
            # Compare trained candidates only. Epoch zero is retained as a separate baseline.
            if epoch and score[0]<best:
                best=score[0]
                s={k:state[k] for k in ('x_scaler','y_scaler','x_col_names','y_col_names','bounds')}
                s.update(model_settings=settings,model_state_dict=m.state_dict(),epoch=epoch,seed=seed,
                         validation_energy=best,trainable=sum(p.numel() for p in params),
                         dilations=dilations,after_blocks=positions if spatial else None)
                atomic_torch_save(s,out/(label+'.pt'))
            print(label,epoch,seen,round(elapsed,1),score,flush=True)
    return best


def restore(path):
    s=torch_load(path,'cpu')
    if s.get('after_blocks'):
        m=SpatialFFF(s['model_settings'],dilations=s['dilations'],after_blocks=s['after_blocks'])
        m.load_state_dict(s['model_state_dict'])
        return m.eval()
    m=ConditionalFreeFormFlow(**s['model_settings'])
    m.load_state_dict(s['model_state_dict'])
    return PixelMaps(m.eval())


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    out.mkdir(exist_ok=True)
    state=torch_load(parent,'cpu')
    data=Maps('train',state,'cpu')
    val=Maps('val',state,'cpu')
    vkeys=val.select(np.random.default_rng(28393),16)
    val_data=[val.tensors(i,slice(16,48),slice(16,48)) for i in vkeys[:8]]
    scores={}
    for seed in seeds:
        for depth in (2,8):
            label=f'd{depth}_{seed}'
            scores[label]=trial(state,label,seed,data,val_data,depth=depth)
    deep=min([k for k in scores if k.startswith('d8_')],key=scores.get)
    frozen=torch_load(out/(deep+'.pt'),'cpu')
    print('Common frozen deep checkpoint',deep,flush=True)
    for seed in seeds:
        for dil in ((1,1,1),(1,2,4)):
            label='a'+''.join(map(str,dil))+f'_{seed}'
            scores[label]=trial(frozen,label,seed,data,val_data,True,dilations=dil)
    # Lock one representative per architecture using validation energy only.
    representatives={prefix:min([k for k in scores if k.startswith(prefix+'_')],key=scores.get)
                     for prefix in ('d2','d8','a111','a124')}
    scale=torch.tensor(state['x_scaler']['scale'],dtype=torch.float32)
    independent=[val.tensors(i,slice(None),slice(None)) for i in vkeys[8:]]
    checks=[]
    for name in ['parent',*scores]:
        model=restore(parent if name=='parent' else out/(name+'.pt'))
        checks.append([name,*validation(model,independent,True,scale)])
    pd.DataFrame(checks,columns=['model','energy','density_rmse','temperature_rmse']).to_csv(out/'validation_full_maps.csv',index=False)
    test=Maps('test',state,'cpu')
    prior=root_prior=test.select(np.random.default_rng(97413),16)
    earlier=out.parent/'fff_polaris_9x9_adapter_pilot01/selection.json'
    if earlier.exists(): prior=prior+json.loads(earlier.read_text())['test_maps']
    available=np.setdiff1d(np.unique(test.family),test.family[prior])
    rng=np.random.default_rng(39017)
    ids=[int(rng.choice(np.flatnonzero(test.family==fam))) for fam in rng.choice(available,12,replace=False)]
    (out/'selection.json').write_text(json.dumps(dict(frozen=deep,representatives=representatives,
        validation_maps=vkeys,test_maps=ids,test_families=test.family[ids].tolist(),draws=32),indent=2))
    frames=[]
    for name in ['parent',*representatives.values()]:
        m=restore(parent if name=='parent' else out/(name+'.pt'))
        df,_=measure(m,test,ids,12931,draws_per_map=32)
        df=df.loc[:,~df.columns.str.startswith('calibrated')]
        df['model']=name;frames.append(df)
        print('Evaluated',name,flush=True)
    report=pd.concat(frames)
    report.to_csv(out/'test_by_map.csv',index=False)
    agg=report.groupby(['model','quantity']).mean(numeric_only=True).drop(columns=['map_id','family','rmse'])
    agg['rmse']=np.sqrt(agg.pop('mse'));agg.to_csv(out/'test.csv')
    print(agg.to_string(),flush=True)


if __name__=='__main__':main()
