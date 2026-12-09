"""Compare sky-window order in the encoder and decoder residual blocks."""
from depth_apertures import evaluate
import numpy as np
import pandas as pd
import torch
from multiscale_sky import aperture, out as parent
from sky_pixels import pixels, fresh_test_ids, cfg, load_arrays
from model import ConditionalFreeFormFlow
from train_spectral import train
from utils import torch_load

out=parent.parent/'fff_polaris_slos_block_apertures01'
initial=parent/'multiscale_center_variable_948.pt'


def main():
    state=torch_load(initial,'cpu')
    packer=ConditionalFreeFormFlow(**state['model_settings']).cuda()
    datasets={split:pixels(split,n,2871,state,window=9,pack=packer.pack_sky_patch)
              for split,n in [('train',262144),('val',8192)]}
    def loader(split,n,saved):
        x,y,_=datasets[split]
        return x,y
    variants=['block_center_9_9','block_center_3_9','block_center_9_3']
    for seed in (707,853):
        train(variants,seed,initial,8,8,8e-5,262144,512,128,'',loader,out)
    excluded=fresh_test_ids()
    x,_=load_arrays(cfg.data_splits['test'],cfg.x_col_names,cfg.y_col_names,cfg.cache_dir)
    for seed in (49107,82103,17821):
        pool=np.setdiff1d(np.arange(len(x)),excluded)
        excluded=np.union1d(excluded,np.random.default_rng(seed).choice(pool,8192,replace=False))
    test=pixels('test',8192,48167,state,excluded,window=9,pack=packer.pack_sky_patch)
    rows=[]
    for name in ['original']+[f'{v}_{s}' for s in (707,853) for v in variants]:
        saved=torch_load(initial if name=='original' else out/(name+'.pt'),'cpu')
        model=ConditionalFreeFormFlow(**saved['model_settings']).cuda().eval()
        model.load_state_dict(saved['model_state_dict'])
        rows.extend(evaluate(name,model,test,test[0].new_tensor(saved['x_scaler']['scale'])))
    scores=pd.DataFrame(rows,columns=['model','group','index','quantity','rmse','width68','coverage68'])
    scores.to_csv(out/'test.csv',index=False)
    print(scores.query("group=='all'").to_string(index=False))

if __name__=='__main__':
    main()
