"""Reproducible ViT experiment; only final selected checkpoint may use TEST."""
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from vit64 import ViT64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
BASE = dict(patch_size=8, embed_dim=192, depth=6, heads=3, mlp_dim=512,
            dropout=0.1, num_classes=10)
COMMON = dict(batch_size=64, max_steps=3000, val_every=100, patience=5,
              min_delta=0.0, seed=0, optimizer="AdamW", weight_decay=0.01,
              betas=[0.9,0.999], eps=1e-8, scheduler="constant",
              precision="float32", flip_prob=0.5, shift_px=4,
              normalization="float32_div255", drop_last=False)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def sync():
    if DEVICE.type=="cuda": torch.cuda.synchronize()

def sha256(path):
    obj=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda: f.read(1024*1024),b""): obj.update(block)
    return obj.hexdigest()

def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(temp,path)

def atomic_save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(obj,temp); os.replace(temp,path)

def read_json(path):
    return json.loads(Path(path).read_text())

def load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        x=data["images"]; y=data["labels"].astype(np.int64).reshape(-1)
        splits=np.char.lower(data["split"].astype(str).reshape(-1))
    assert x.shape==(13500,64,64,3) and x.dtype==np.uint8
    assert y.shape==(13500,) and splits.shape==(13500,)
    assert set(np.unique(y))==set(range(10))
    idx={s:np.flatnonzero(splits==s) for s in ("train","val","test")}
    for s,total,per in [("train",11700,1170),("val",1300,130),("test",500,50)]:
        assert len(idx[s])==total and np.all(np.bincount(y[idx[s]],minlength=10)==per)
    assert len(np.concatenate(list(idx.values())))==len(x)
    return x,y,idx

def batch(x,y,ids,cfg,train=False):
    z=torch.from_numpy(x[ids]).permute(0,3,1,2).float()/255.0
    if train:
        p=cfg["shift_px"]
        shifted=[]
        for img in z:
            if torch.rand(()).item()<cfg["flip_prob"]: img=img.flip(-1)
            if p:
                dy,dx=torch.randint(0,2*p+1,(2,)).tolist()
                img=F.pad(img.unsqueeze(0),(p,p,p,p),mode="reflect")[0,:,dy:dy+64,dx:dx+64]
            shifted.append(img)
        z=torch.stack(shifted)
    return z.to(DEVICE),torch.from_numpy(y[ids]).to(DEVICE)

def train_ids_at_step(ids, step, cfg, cache):
    # A deterministic shuffled permutation per traversal; resume by global step.
    bs=cfg["batch_size"]
    bpe=len(ids)//bs if cfg["drop_last"] else (len(ids)+bs-1)//bs
    epoch,ib=divmod(step,bpe)
    if cache.get("epoch")!=epoch:
        rng=np.random.default_rng(cfg["seed"]+100003*epoch)
        cache.update(epoch=epoch,order=rng.permutation(ids))
    return cache["order"][ib*bs:(ib+1)*bs]

@torch.inference_mode()
def evaluate(model,data,split,cfg,measure_inference=False):
    model.eval(); x,y,idx=data
    ids=idx[split]; truth=[]; pred=[]; total_loss=0.; num=0
    total_time=0.
    # Warm-up before timing; same actual inference batch size for everyone.
    if measure_inference:
        dummy,_=batch(x,y,ids[:cfg["batch_size"]],cfg,False)
        for _ in range(5): model(dummy)
        sync()
    for i in range(0,len(ids),cfg["batch_size"]):
        xb,yb=batch(x,y,ids[i:i+cfg["batch_size"]],cfg,False)
        if measure_inference: sync(); t=time.perf_counter()
        logits=model(xb)
        if measure_inference: sync(); total_time+=time.perf_counter()-t
        total_loss+=F.cross_entropy(logits,yb,reduction="sum").item()
        num+=len(yb); truth.extend(yb.cpu().tolist()); pred.extend(logits.argmax(1).cpu().tolist())
    metrics=dict(loss=total_loss/num,accuracy=float(accuracy_score(truth,pred)),
                 macro_f1=float(f1_score(truth,pred,labels=list(range(10)),average="macro",zero_division=0)))
    if measure_inference: metrics["inference_ms_per_image"]=1000*total_time/num
    return metrics, np.array(truth), np.array(pred)

def source_hashes_at(code_dir):
    files = ("vit64.py", "vit_experiment.py")
    code_dir = Path(code_dir)
    for name in files:
        if not (code_dir/name).is_file():
            raise FileNotFoundError(f"Missing {code_dir/name}. Rerun Cell 2.")
    return {name: sha256(code_dir/name) for name in files}

def paths(out,run_id):
    out=Path(out)
    return (out/"runs"/(run_id+".json"),out/"checkpoints"/(run_id+"_last.pth"),
            out/"checkpoints"/(run_id+"_best.pth"),out/"histories"/(run_id+".csv"))

def train(run_id, arch, cfg, data, out, code_dir, member, dataset_hash):
    if DEVICE.type!="cuda": raise RuntimeError("Select a GPU runtime before official training.")
    source_hashes=source_hashes_at(code_dir)
    source_fingerprint=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
    rp,last,best,hp=paths(out,run_id)
    old=read_json(rp) if rp.exists() else None
    spec=dict(architecture=arch,training=cfg,dataset_sha256=dataset_hash,source_sha256=source_hashes,
              label_fraction=1.0)
    if old and old["config"]!=spec: raise ValueError("Run ID already exists with a different config or source; do not overwrite.")
    if old and old["status"]=="completed": return old
    seed_all(cfg["seed"])
    model=ViT64(**arch).to(DEVICE)
    if cfg["optimizer"]=="AdamW":
        opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],betas=tuple(cfg["betas"]),eps=cfg["eps"])
    elif cfg["optimizer"]=="Adam":
        opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],betas=tuple(cfg["betas"]),eps=cfg["eps"])
    else: raise ValueError("This notebook supports initial AdamW or Adam; optimizer study is separate.")
    step=0; history=[]; best_f1=-1.; stale=0; best_step=0
    elapsed=float(old.get("training_time_s",0)) if old else 0.
    peak=float(old.get("peak_memory_mib",0)) if old else 0.
    rec=dict(run_id=run_id,member=member,source_fingerprint=source_fingerprint,
             config=spec,seed=cfg["seed"],gpu=GPU,hardware_sessions=[],status="running",
             trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
             params=sum(p.numel() for p in model.parameters()),training_time_s=elapsed,peak_memory_mib=peak)
    if old: rec["hardware_sessions"]=old.get("hardware_sessions",[])
    rec["hardware_sessions"].append(dict(gpu=GPU,source_fingerprint=source_fingerprint,torch=torch.__version__,cuda=torch.version.cuda))
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=False)
        if state["spec"]!=spec: raise ValueError("Checkpoint belongs to a different configuration.")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        step=state["step"]; history=state["history"]; stale=state["stale"]; best_f1=state["best_f1"]; best_step=state["best_step"]
        elapsed=max(elapsed,state["elapsed"]); peak=max(peak,state["peak"])
        torch.set_rng_state(state["cpu_rng"]); torch.cuda.set_rng_state_all(state["cuda_rng"])
    atomic_json(rp,rec)
    cache={}; x,y,idx=data; loss_sum=0.; correct=0; seen=0
    torch.cuda.reset_peak_memory_stats(); sync()
    t=time.perf_counter()
    try:
        while step<cfg["max_steps"] and stale<cfg["patience"]:
            model.train()
            ids=train_ids_at_step(idx["train"],step,cfg,cache)
            xb,yb=batch(x,y,ids,cfg,True)
            opt.zero_grad(set_to_none=True)
            logits=model(xb); loss=F.cross_entropy(logits,yb)
            if not torch.isfinite(loss): raise FloatingPointError("Non-finite loss")
            loss.backward(); opt.step(); step+=1
            loss_sum+=loss.item()*len(yb); correct+=(logits.argmax(1)==yb).sum().item(); seen+=len(yb)
            if step%cfg["val_every"]==0 or step==cfg["max_steps"]:
                val,_,_=evaluate(model,data,"val",cfg)
                history.append(dict(step=step,train_loss=loss_sum/seen,train_accuracy=correct/seen,
                                    val_loss=val["loss"],val_accuracy=val["accuracy"],val_macro_f1=val["macro_f1"]))
                loss_sum=0.; correct=0; seen=0
                if val["macro_f1"]>best_f1+cfg["min_delta"]:
                    best_f1=val["macro_f1"]; best_step=step; stale=0
                    atomic_save(best,dict(model=model.state_dict(),architecture=arch,config=cfg,
                                          step=step,val=val,run_id=run_id,spec=spec))
                else: stale+=1
                sync(); elapsed+=time.perf_counter()-t
                peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                atomic_save(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=None,
                    spec=spec,step=step,history=history,stale=stale,best_step=best_step,best_f1=best_f1,
                    elapsed=elapsed,peak=peak,cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
                hp.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(history).to_csv(hp,index=False)
                rec.update(step=step,best_step=best_step,best_val_macro_f1=best_f1,
                           training_time_s=elapsed,peak_memory_mib=peak)
                atomic_json(rp,rec)
                print(run_id,step,"VAL F1",round(val["macro_f1"],4),"best",round(best_f1,4),flush=True)
                t=time.perf_counter()
        ck=torch.load(best,map_location="cpu",weights_only=False)
        rec.update(status="completed",step=step,best_step=best_step,best_val=ck["val"],
                   training_time_s=elapsed,peak_memory_mib=peak,best_checkpoint=str(best),
                   checkpoint_sha256=sha256(best),stop_reason="early_stopping" if stale>=cfg["patience"] else "step_budget")
        atomic_json(rp,rec); return rec
    except BaseException as e:
        sync(); elapsed+=max(0,time.perf_counter()-t)
        rec.update(status="interrupted" if isinstance(e,KeyboardInterrupt) else "failed",
                   step=step,training_time_s=elapsed,peak_memory_mib=max(peak,torch.cuda.max_memory_allocated()/2**20),
                   error=repr(e))
        atomic_json(rp,rec)
        raise

def eval_checkpoint(ckpt,data,split,measure_inference=True):
    ck=torch.load(ckpt,map_location="cpu",weights_only=False)
    model=ViT64(**ck["architecture"]).to(DEVICE); model.load_state_dict(ck["model"])
    return evaluate(model,data,split,ck["config"],measure_inference)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--npz",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--confirm-final-test",action="store_true")
    args=p.parse_args()
    if args.split=="test" and not args.confirm_final_test:
        p.error("TEST requires explicit final-evaluation confirmation. Do not tune on TEST.")
    data=load_dataset(args.npz)
    metrics,_,_=eval_checkpoint(args.checkpoint,data,args.split)
    print(json.dumps(metrics,indent=2))
if __name__=="__main__": main()
