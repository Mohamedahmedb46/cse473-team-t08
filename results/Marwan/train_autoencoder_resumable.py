"""Future runs only. Never point --output at the original official results."""
import argparse, json, math, os, subprocess, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from autoencoder import Autoencoder
from train_autoencoder_npz import RUNS, Images, get_dataset, epoch_pass, seed_all

def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)); os.replace(tmp, path)

def atomic_save(path, obj):
    tmp = path.with_suffix('.tmp'); torch.save(obj, tmp); os.replace(tmp, path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--run', choices=[r[0] for r in RUNS], required=True)
    p.add_argument('--member', required=True)
    p.add_argument('--commit', required=True, help='Actual source commit; use unknown if unavailable')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, help='Pause after this absolute epoch to test resume')
    a = p.parse_args()
    if min(a.epochs,a.batch_size) < 1: p.error('Positive epochs and batch size required')
    if a.stop_after is not None and not 1 <= a.stop_after <= a.epochs: p.error('Invalid stop-after')
    name, latent, sigma = next(r for r in RUNS if r[0] == a.run)
    out = a.output / name
    if not a.resume and out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / 'last.pth'; bestfile = out / 'best.pth'; recordpath = out / 'run.json'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hardware = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    config = dict(run=name, latent_dim=latent, noise_std=sigma, epochs=a.epochs, batch_size=a.batch_size, learning_rate=a.lr, seed=a.seed, smoke=a.smoke, optimizer='Adam', loss='MSE', scheduler=None, epoch_seed_rule='seed + epoch')
    record = dict(member=a.member, commit_hash=None if a.commit=='unknown' else a.commit, configuration=config, hardware=hardware, status='running', training_time_seconds=0.0, peak_gpu_allocated_MiB=None, final_metrics={}, history=[])
    if a.resume:
        if not last.exists() or not recordpath.exists(): raise FileNotFoundError('No resumable state')
        record = json.loads(recordpath.read_text())
        if record['configuration'] != config or record['hardware'] != hardware or record['member'] != a.member or record['commit_hash'] != (None if a.commit=='unknown' else a.commit): raise ValueError('Resume configuration, hardware, member or commit changed')
        if record['status'] == 'completed': print('Already completed'); return
        record['status']='running'
    atomic_json(recordpath, record)
    clock = None
    try:
        train, val, _ = get_dataset(a.data)
        if a.smoke:
            rng=np.random.default_rng(a.seed)
            train=Images(train.images,rng.choice(train.indices,min(128,len(train)),replace=False))
            val=Images(val.images,rng.choice(val.indices,min(64,len(val)),replace=False))
        seed_all(a.seed)
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        model=Autoencoder(latent).to(device); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
        criterion=nn.MSELoss(); history=[]; best=float('inf'); best_epoch=0; start=1; steps=0
        if a.resume:
            ck=torch.load(last,map_location=device,weights_only=True)
            model.load_state_dict(ck['model_state_dict']); opt.load_state_dict(ck['optimizer_state_dict'])
            start=ck['epoch']+1; steps=ck['step']; history=ck['history']; best=ck['best_val_mse']; best_epoch=ck['best_epoch']
            record['training_time_seconds']=max(record['training_time_seconds'],ck['training_time_seconds'])
            peaks=[x for x in [record['peak_gpu_allocated_MiB'],ck['peak_gpu_allocated_MiB']] if x is not None]
            record['peak_gpu_allocated_MiB']=max(peaks) if peaks else None
        for epoch in range(start,a.epochs+1):
            clock=time.perf_counter(); seed_all(a.seed+epoch)
            g=torch.Generator().manual_seed(a.seed+epoch)
            tl=DataLoader(train,batch_size=a.batch_size,shuffle=True,generator=g,num_workers=0)
            vl=DataLoader(val,batch_size=a.batch_size,shuffle=False,num_workers=0)
            tr=epoch_pass(model,tl,device,criterion,opt,sigma); va=epoch_pass(model,vl,device,criterion)
            if not math.isfinite(tr) or not math.isfinite(va): raise RuntimeError('Nonfinite loss')
            steps+=len(tl); history.append(dict(epoch=epoch,train_mse=tr,val_mse=va))
            if va<best:
                best,best_epoch=va,epoch
                atomic_save(bestfile,dict(model_state_dict=model.state_dict(),latent_dim=latent,run=name,epoch=epoch,val_mse=va,noise_std=sigma,seed=a.seed))
            if device.type=='cuda': torch.cuda.synchronize(device)
            record['training_time_seconds']+=time.perf_counter()-clock; clock=None
            if device.type=='cuda': record['peak_gpu_allocated_MiB']=max(record['peak_gpu_allocated_MiB'] or 0,torch.cuda.max_memory_allocated(device)/1024**2)
            record['history']=history
            record['final_metrics']=dict(best_val_mse=best,best_epoch=best_epoch,final_val_mse=va,final_train_mse=tr,parameters=sum(p.numel() for p in model.parameters()),epoch=epoch,step=steps,train_images=len(train),val_images=len(val))
            state=dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),scheduler_state_dict=None,epoch=epoch,step=steps,history=history,best_val_mse=best,best_epoch=best_epoch,training_time_seconds=record['training_time_seconds'],peak_gpu_allocated_MiB=record['peak_gpu_allocated_MiB'])
            atomic_save(last,state)
            record['status']='completed' if epoch==a.epochs else 'running'
            atomic_json(recordpath,record)
            print(f'{name} | epoch {epoch}/{a.epochs} | TRAIN {tr:.6f} | VAL {va:.6f}',flush=True)
            if a.stop_after==epoch and epoch<a.epochs:
                record['status']='paused'; atomic_json(recordpath,record); print('Paused. Use --resume.'); return
        record['status']='completed'; atomic_json(recordpath,record)
    except BaseException as e:
        if clock is not None: record['training_time_seconds']+=time.perf_counter()-clock
        record['status']='interrupted' if isinstance(e,KeyboardInterrupt) else 'failed'; record['error']=str(e); atomic_json(recordpath,record); raise
if __name__=='__main__': main()
