"""Refine a selected spectral trial in shuffled full-data passes."""
import argparse
import csv
from itertools import count
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import torch
import config_polaris_slos_spectral as cfg
from data import build_data
from model import ConditionalFreeFormFlow
from train import run_epoch
from train_spectral import dataset
from utils import atomic_torch_save,torch_load


def refine(initial, max_passes, polish=False):
    out=Path(cfg.output_dir)
    saved=torch_load(initial,'cpu')
    settings=saved['model_settings']
    model=ConditionalFreeFormFlow(**settings)
    model.load_state_dict(saved['model_state_dict'])
    model.cuda()
    shuffle_seed = 541 if polish else 311
    torch.manual_seed(shuffle_seed)
    generator=torch.Generator(device='cuda').manual_seed(shuffle_seed)
    data=build_data(cfg)
    x,y=[tensor.cuda() for tensor in data['train']]
    for key in ('x_scaler','y_scaler'):
        for stat in ('mean','scale'):
            np.testing.assert_allclose(data[key].state_dict()[stat],saved[key][stat])
    del data
    vx,vy=dataset('val',8192,saved)
    args=SimpleNamespace(batch_size=4096,steps_per_epoch=1,full_pass=True,energy_weight=512.,
                         reconstruction_beta=100.,hutchinson_samples=1,gradient_clip=1.,
                         center_weight=128. if 'center' in saved['variant'] else 0.)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5 if polish else 8e-5,weight_decay=cfg.weight_decay)
    best=run_epoch(model,vx,vy,args,None,generator,False)['energy']
    atomic_torch_save(saved,out/'model_fff_best.pt')
    stale=0
    anchor=best
    log_name = 'polish_training.csv' if polish else 'full_training.csv'
    first_pass = 1
    if polish:
        with (out/'full_training.csv').open() as history:
            first_pass = max(int(row['pass']) for row in csv.DictReader(history)) + 1
    passes = count(first_pass) if polish else range(first_pass, max_passes + 1)
    with (out/log_name).open('w') as handle:
        writer=csv.writer(handle)
        writer.writerow(['pass','quarter','lr','validation_energy','best_energy'])
        for epoch in passes:
            order=torch.randperm(len(x),device='cuda',generator=generator)
            for quarter,ids in enumerate(order.chunk(4),1):
                run_epoch(model,x[ids],y[ids],args,opt,generator,True)
                val=run_epoch(model,vx,vy,args,None,generator,False)
                score=val['energy']
                if score<best:
                    best=score
                    saved.update(model_state_dict=model.state_dict(),val_metrics=val,
                                 full_pass=epoch,quarter=quarter)
                    atomic_torch_save(saved,out/'model_fff_best.pt')
                writer.writerow([epoch,quarter,opt.param_groups[0]['lr'],score,best])
                handle.flush()
                if score<anchor-.00025:
                    anchor,stale=score,0
                else:
                    stale+=1
                if stale in (3,6):
                    for group in opt.param_groups:
                        group['lr']*=.35
                if stale>=8 and epoch>=2:
                    print('Validation plateau',epoch,quarter,best,flush=True)
                    return
            print('Full pass',epoch,'best',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('initial')
    p.add_argument('--max-passes',type=int,default=6)
    p.add_argument('--polish',action='store_true',help='Continue at low rate until validation plateaus')
    args=p.parse_args()
    refine(args.initial,args.max_passes,args.polish)
