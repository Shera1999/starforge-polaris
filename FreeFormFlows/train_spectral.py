"""Matched continuation trials with spectral ratios and a supervised decoder center."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import config_polaris_slos_spectral as cfg
from data import load_arrays
from model import ConditionalFreeFormFlow
from train import run_epoch
from utils import atomic_torch_save, torch_load


def dataset(split, n, saved):
    arrays = load_arrays(cfg.data_splits[split], cfg.x_col_names, cfg.y_col_names, cfg.cache_dir)
    ids = np.random.default_rng(9021).choice(len(arrays[0]), n, replace=False)
    tensors = []
    for array, key in zip(arrays, ('x_scaler', 'y_scaler')):
        scaler = saved[key]
        tensors.append(torch.as_tensor((array[ids] - scaler['mean']) / scaler['scale'],
                                       dtype=torch.float32, device='cuda'))
    return tensors


def train(variants, seed, initial, max_epochs, patience, lr, rows, batch, steps, prefix, data_loader=dataset, output_dir=None):
    saved = torch_load(initial, 'cpu')
    x, y = data_loader('train', rows, saved)
    vx, vy = data_loader('val', 8192, saved)
    out = Path(output_dir or cfg.output_dir)
    out.mkdir(exist_ok=True, parents=True)
    for variant in variants:
        torch.manual_seed(seed)
        settings = dict(saved['model_settings'])
        if variant.startswith('multiscale_center'):
            settings['multiscale_sky'] = True
        if variant.startswith('block_center_'):
            settings['block_windows'] = [int(w) for w in variant.split('_')[2:]]
        if variant in ('multiscale_center_shared','multiscale_center_depth'):
            settings['aperture_gate'] = variant.rsplit('_',1)[1]
        if variant == 'ratios_center_sky':
            settings['sky_context'] = True
        if variant == 'ratios_center_depth':
            settings['decoder_profile_channels'] = 12
        if 'ratios' in variant and 'ratio_scales' not in settings:
            scales = saved['y_scaler']['scale']
            raw = y[:131072].cpu().numpy().astype(np.float64) * scales
            settings.update(spectral_scales=scales.tolist(),
                            ratio_scales=np.diff(raw, axis=1).std(0).clip(1e-5).tolist())
        model = ConditionalFreeFormFlow(**settings)
        state = model.state_dict()
        for key, value in saved['model_state_dict'].items():
            if value.shape == state[key].shape:
                state[key] = value
            else:
                assert key in ('affine.0.weight','encoder.condition.0.weight','decoder.condition.0.weight')
                state[key].zero_()
                state[key][:, :value.shape[1]] = value
        model.load_state_dict(state)
        model.cuda()
        optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg.weight_decay)
        args = SimpleNamespace(batch_size=batch,steps_per_epoch=steps,hutchinson_samples=1,
                               reconstruction_beta=100.,energy_weight=512.,gradient_clip=1.,
                               center_weight=128. if 'center' in variant else 0.)
        gen=torch.Generator(device='cuda').manual_seed(seed)
        torch.manual_seed(seed)
        name=f'{prefix}{variant}_{seed}'
        best=float('inf')
        stale=0
        with (out/(name+'.csv')).open('w') as handle:
            writer=csv.writer(handle)
            writer.writerow(['epoch','validation_energy','learning_rate'])
            for epoch in range(max_epochs):
                run_epoch(model,x,y,args,optimizer,gen,True)
                val=run_epoch(model,vx,vy,args,None,gen,False)
                score=val['energy']
                writer.writerow([epoch+1,score,optimizer.param_groups[0]['lr']])
                handle.flush()
                if score < best - 0.00005:
                    best,stale=score,0
                    checkpoint={k:saved[k] for k in ('x_scaler','y_scaler','bounds','x_col_names','y_col_names')}
                    checkpoint.update(model_settings=settings,model_state_dict=model.state_dict(),
                                      val_metrics=val,trial_epoch=epoch+1,seed=seed,variant=variant)
                    atomic_torch_save(checkpoint,out/(name+'.pt'))
                else:
                    stale+=1
                    if stale==patience//2:
                        for group in optimizer.param_groups:
                            group['lr'] *= .35
                    if stale>=patience:
                        break
        print(name,'best validation energy',best,'epochs',epoch+1,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variants',nargs='+',choices=['control','ratios','center','ratios_center','ratios_center_depth'])
    p.add_argument('--seed',type=int,default=171)
    p.add_argument('--initial',default=cfg.parent_checkpoint)
    p.add_argument('--max-epochs',type=int,default=8)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--rows',type=int,default=1048576)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--steps',type=int,default=128)
    p.add_argument('--prefix',default='')
    train(**vars(p.parse_args()))
