"""Matched local and whole-map residual conditioners for the epoch-25 per-pixel FFF."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from final_9x9 import Maps, ConditionalFreeFormFlow, ring_features, predictions, rmse
from loss import fff_loss, energy_score
from utils import atomic_torch_save, torch_load

source = Path('output/fff_polaris_final_9x9')
dest = Path('output/fff_polaris_whole_picture')
epochs, maps_per_epoch, pixels_per_map = 32, 256, 512


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Conv2d(38, 48, 4)
        self.project = nn.Linear(48, 525)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, image, local, ids, whole):
        grid = image.permute(2,0,1).unsqueeze(0)
        if whole:
            # Each coarse output sees every bin, ordered relative to its location.
            grid = F.avg_pool2d(grid, 16)
            grid = self.mix(F.pad(grid, (1,2,1,2), mode='circular'))
            grid = F.interpolate(grid, size=(64,64), mode='bilinear', align_corners=False)
        else:
            grid = F.avg_pool2d(F.pad(grid,(1,1,1,1),mode='replicate'),3,stride=1)
            grid = F.conv2d(F.pad(grid,(3,3,3,3),mode='replicate'),
                            self.mix.weight,self.mix.bias,dilation=2)
        values = grid[0].flatten(1).T[ids]
        return local + F.pad(self.project(F.silu(values)),(0,3))


def extract(maps, model, index, ids):
    x,image = maps.tensors(index,slice(None),slice(None))
    local = ring_features(image,model).reshape(4096,-1)[ids]
    return x.reshape(4096,128)[ids],image,local


def panel(maps,model,indices):
    batches = []
    for index in sorted(set(indices//4096)):
        ids = indices[indices//4096==index]%4096
        batches.append((*extract(maps,model,index,ids),ids,maps.family[index]))
    return batches


@torch.no_grad()
def evaluate(model,adapter,whole,batches,draws,scale,mean):
    x = torch.cat([b[0] for b in batches])
    y = torch.cat([adapter(image,local,ids,whole) for _,image,local,ids,_ in batches])
    truth,q,_ = predictions(model,(x,y),draws,scale,mean)
    return truth,q


def main():
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    state = torch_load(source/'best.pt','cpu')
    backbone = ConditionalFreeFormFlow(**state['model_settings']).cuda().eval()
    backbone.load_state_dict(state['model_state_dict'])
    backbone.requires_grad_(False)
    scale,mean = [torch.as_tensor(state['x_scaler'][k],device='cuda') for k in ('scale','mean')]
    indices = np.load(source/'evaluation_indices.npz')
    train = Maps('train',state)
    valid = panel(Maps('val',state),backbone,indices['selection'])
    for whole,label in [(False,'local'),(True,'whole')]:
        torch.manual_seed(1902)
        adapter = Context().cuda()
        opt = torch.optim.AdamW(adapter.parameters(),lr=1e-4)
        truth,q = evaluate(backbone,adapter,whole,valid,32,scale,mean)
        reference = rmse(truth,q[2])
        best = 1.
        path = dest/(label+'.pt')
        atomic_torch_save(dict(epoch=0,adapter=adapter.state_dict()),path)
        for epoch in range(1,epochs+1):
            rng = np.random.default_rng(77100+epoch)
            torch.manual_seed(77100+epoch)
            for index in rng.choice(len(train.x),maps_per_epoch,replace=False):
                ids = rng.choice(4096,pixels_per_map,replace=False)
                x,image,local = extract(train,backbone,index,ids)
                y = adapter(image,local,ids,whole)
                opt.zero_grad(set_to_none=True)
                loss = fff_loss(backbone,x,y,100.)['loss'] + 512*energy_score(backbone,x,y)
                loss = loss + 128*(backbone.decode(torch.zeros_like(x),y)-x).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            truth,q = evaluate(backbone,adapter,whole,valid,32,scale,mean)
            score = float(np.mean(rmse(truth,q[2])/reference))
            if score < best:
                best = score
                atomic_torch_save(dict(epoch=epoch,adapter=adapter.state_dict()),path)
            print(label,epoch,score,flush=True)
    test = panel(Maps('test',state),backbone,indices['test'])
    families = np.concatenate([np.repeat(b[-1],len(b[0])) for b in test])
    rows = []
    for label in ('parent','local','whole'):
        adapter = Context().cuda()
        if label!='parent':
            adapter.load_state_dict(torch_load(dest/(label+'.pt'),'cpu')['adapter'])
        truth,q = evaluate(backbone,adapter,label=='whole',test,256,scale,mean)
        for family in ['all',*np.unique(families)]:
            mask = slice(None) if family=='all' else families==family
            for j,name in enumerate(('density','temperature')):
                sl = slice(64*j,64*j+64)
                t = truth[mask,sl]
                a,b,m,d,e = q[:,mask,sl]
                rows.append([label,family,name,np.sqrt(np.mean((t-m)**2)),
                             np.mean(d-b),np.mean(e-a),np.mean((b<=t)&(t<=d)),np.mean((a<=t)&(t<=e))])
    pd.DataFrame(rows,columns=['model','family','quantity','rmse','width68','width90','coverage68','coverage90']).to_csv(dest/'paired_test.csv',index=False)


if __name__=='__main__':
    main()
