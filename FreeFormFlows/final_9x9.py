"""Full-pass POLARIS continuation and paired, family-stratified test evaluation."""
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_spatial_adapters import parent, ring_features
from train_spatial_fff import Maps
from train import run_epoch
from model import ConditionalFreeFormFlow
from multiscale_sky import aperture
from utils import atomic_torch_save, torch_load

out = Path("output/fff_polaris_final_9x9")
settings = SimpleNamespace(batch_size=1024, steps_per_epoch=1, full_pass=True,
                           reconstruction_beta=100., energy_weight=512., center_weight=128.,
                           gradient_clip=1., hutchinson_samples=1)
MAX_EPOCHS = 48
PATIENCE = 8


@torch.no_grad()
def packed(maps, model, index):
    x, y = maps.tensors(index, slice(None), slice(None))
    return x.flatten(0,1), ring_features(y, model).flatten(0,1)


def panel(maps, model, seed, excluded=()):
    rng = np.random.default_rng(seed)
    families = rng.permutation(np.setdiff1d(np.unique(maps.family), excluded))[:16]
    xs, ys, indices = [], [], []
    for family in families:
        i = int(rng.choice(np.flatnonzero(maps.family == family)))
        x, y = packed(maps, model, i)
        ids = rng.choice(len(x), 128, replace=False)
        xs.append(x[ids])
        ys.append(y[ids])
        indices.extend(i*4096 + ids)
    return torch.cat(xs), torch.cat(ys), families, np.asarray(indices)


@torch.no_grad()
def predictions(model, dataset, draws, scale, mean, hist=False):
    x, y = dataset[:2]
    gen = torch.Generator(device=x.device).manual_seed(18493)
    blocks = []
    examples = []
    model.eval()
    for xb, yb in zip(x.split(16), y.split(16)):
        samples = model.sample(yb, draws, gen).reshape(len(xb), draws, 128)
        q = torch.quantile(samples, xb.new_tensor([.05,.16,.5,.84,.95]), dim=1)
        blocks.append((q * scale + mean).cpu().numpy())
        if hist:
            examples.append((samples[:,::16] * scale + mean).cpu().numpy())
    return ((x*scale+mean).cpu().numpy(), np.concatenate(blocks, axis=1),
            np.concatenate(examples) if hist else None)


def grouped(a):
    return a.reshape(-1,2,64)


def rmse(truth, median):
    return np.sqrt(np.mean(grouped(median-truth)**2, axis=(0,2)))


def main():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.30)
    state = torch_load(parent, 'cpu')
    model = ConditionalFreeFormFlow(**state['model_settings']).cuda()
    model.load_state_dict(state['model_state_dict'])
    scale, mean = [torch.tensor(state['x_scaler'][k], device='cuda', dtype=torch.float32)
                   for k in ('scale','mean')]
    train = Maps('train', state)
    val = Maps('val', state)
    valid = panel(val, model, 48611)
    truth, quant, _ = predictions(model, valid, 32, scale, mean)
    reference = rmse(truth, quant[2])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-6)
    best_path = out/'best.pt'
    best, stale, first = 1., 0, 1
    if (out/'last.pt').exists():
        last = torch_load(out/'last.pt','cpu')
        model.load_state_dict(last['weights'])
        opt.load_state_dict(last['optimizer'])
        first, best, stale = last['epoch']+1, last['best'], last['stale']
        del last
    else:
        atomic_torch_save(dict(state, epoch=0), best_path)
    for epoch in range(first, MAX_EPOCHS+1):
        if stale >= PATIENCE:
            break
        torch.manual_seed(61000+epoch)
        gen = torch.Generator(device='cuda').manual_seed(61000+epoch)
        order = np.random.default_rng(61000+epoch).permutation(len(train.x))
        running = 0.
        for start in range(0,len(order),8):
            ids = order[start:start+8]
            batches = [packed(train,model,i) for i in ids]
            x,y = [torch.cat(v) for v in zip(*batches)]
            widths = y.new_tensor([3,5,9])[torch.randint(3,(len(y),),device=y.device,generator=gen)]
            metrics = run_epoch(model,x,aperture(y,widths),settings,opt,gen,True)
            running += metrics['loss']*len(ids)
            if start % 512 == 0:
                print(f'epoch {epoch}, maps {start+len(ids)}/{len(order)}',flush=True)
        truth, quant, _ = predictions(model,valid,32,scale,mean)
        errors = rmse(truth,quant[2])
        score = float(np.mean(errors/reference))
        if not np.isfinite(score):
            raise ValueError('nonfinite validation RMSE')
        if score < best-1e-4:
            best, stale = score, 0
            atomic_torch_save(dict(state,model_state_dict=model.state_dict(),epoch=epoch),best_path)
        else:
            stale += 1
            if stale in (3,6):
                for group in opt.param_groups:
                    group['lr'] = max(1e-6,group['lr']*.5)
        with (out/'history.jsonl').open('a') as f:
            print(json.dumps(dict(epoch=epoch,train_loss=running/len(order),score=score,
                                  validation_rmse=errors.tolist())),file=f)
        atomic_torch_save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),
                               epoch=epoch,best=best,stale=stale),out/'last.pt')
    test = Maps('test',state)
    assert not set(train.family)&set(test.family) and not set(val.family)&set(test.family)
    calibration = panel(val,model,67123,valid[2])
    held = panel(test,model,77091)
    assert len(calibration[0]) and not set(calibration[2])&set(valid[2])
    np.savez(out/'evaluation_indices.npz', selection=valid[3],calibration=calibration[3],test=held[3])
    rows = []
    for label, path in [('parent',parent),('final',best_path)]:
        saved = torch_load(path,'cpu')
        model.load_state_dict(saved['model_state_dict'])
        truth,q,_ = predictions(model,calibration,256,scale,mean)
        deviations = truth-q[2]
        widths = np.where(deviations>=0,q[3]-q[2],q[2]-q[1])
        factors = np.quantile(grouped(abs(deviations)/np.maximum(widths,1e-12)),.68,axis=(0,2))
        truth,q,samples = predictions(model,held,256,scale,mean,label=='final')
        for mode, multiplier in [('raw',np.ones(2)),('calibrated',factors)]:
            bounds = q[2]+(q-q[2])*np.repeat(multiplier,64)
            for j,quantity in enumerate(['density','temperature']):
                section = slice(64*j,64*j+64)
                t = truth[:,section]
                a,b,mid,d,e = bounds[:,:,section]
                rows.append(dict(model=label,intervals=mode,quantity=quantity,
                                 rmse=rmse(truth,q[2])[j],width68=(d-b).mean(),
                                 coverage68=((b<=t)&(t<=d)).mean(),
                                 coverage90=((a<=t)&(t<=e)).mean(),scale=multiplier[j]))
        if label=='final':
            np.savez_compressed(out/'predictions.npz',truth=truth,raw_quantiles=q,
                                calibrated_quantiles=bounds,raw_sample_subset=samples)
            fig,axes = plt.subplots(2,2,figsize=(10,9),constrained_layout=True)
            for j,unit in enumerate(['log dust density (dex)','POLARIS temperature (K)']):
                sl = slice(64*j,64*j+64)
                t = truth[:,sl]
                for ax,pred,title in zip(axes[j],[q[2,:,sl],samples[:,:,sl]],['Posterior median','Posterior draws']):
                    tx = t if pred.ndim==2 else np.broadcast_to(t[:,None,:],pred.shape)
                    lim = [min(t.min(),pred.min()),max(t.max(),pred.max())]
                    ax.hist2d(tx.ravel(),pred.ravel(),bins=100,range=[lim,lim],cmin=1,
                              norm=matplotlib.colors.LogNorm())
                    ax.plot(lim,lim,'w--',lw=.8)
                    ax.set(xlabel='Truth — '+unit,ylabel='Prediction — '+unit,
                           title=f'{title} | median RMSE {rmse(truth,q[2])[j]:.3g}')
            fig.savefig(out/'truth_prediction.png',dpi=150)
            plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'test_metrics.csv',index=False)
    print('Finished held-out evaluation',flush=True)


if __name__ == '__main__':
    main()
