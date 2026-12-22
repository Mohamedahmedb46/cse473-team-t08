"""Shared trainer for the three Milestone 2 classifiers (residual, efficient, vision transformer).

One script for all three, so every shared rule is literally the same code: batching,
augmentation, step budget, early stopping on VAL macro-F1, the optimiser (AdamW in step 1,
any of five in step 2), timing and the run record.
Each architecture only adds itself to MODELS below and brings its own YAML config.

    # one tuning trial (100 % labels, seed 0); re-running the same command resumes it
    python -m src.training.classifiers --config configs/classifiers/resnet.yaml --trial r1 \
        --npz /content/images.npz --ckpt-root <Drive>/checkpoints/m2

    # ONCE, after all trials: the selected trial on TEST (no training happens)
    python -m src.training.classifiers --config configs/classifiers/resnet.yaml --trial r2 \
        --npz /content/images.npz --ckpt-root <Drive>/checkpoints/m2 --eval-test

What lands where:
    results/runs/<run_id>.json          config, seed, GPU, member, commit, training time,
                                        peak GPU memory, params, VAL metrics + full history,
                                        inference time, SHA-256 of best.pt (and later TEST)
    <ckpt-root>/<run_id>/best.pt        weights with the best VAL macro-F1 (the reported model)
    <ckpt-root>/<run_id>/resume/        last two resumable checkpoints (Colab disconnects)

TEST is never touched while training. --eval-test refuses to run twice for the same run, and
refuses if best.pt does not match the hash written when training finished.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.augment import augment_batch  # noqa: E402
from src.data.dataset import Subset, load_subset  # noqa: E402
from src.evaluation.registry import register_evaluator  # noqa: E402
from src.models.efficient import MBConvNet  # noqa: E402
from src.models.resnet import ResNet, count_params  # noqa: E402
from src.training.finetune import (  # noqa: E402
    _batch_indices,
    evaluate,
    resolve_trial_config,
    run_id_for,
    to_batch,
)
from src.utils.checkpoint import resume_if_possible, save_checkpoint  # noqa: E402
from src.utils.hashing import sha256_file  # noqa: E402
from src.utils.run_record import RunRecord  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

STUDY = "classifiers"

# name -> function(cfg) -> nn.Module. Mostafa (efficient) and Diab (ViT) add theirs here.
MODELS: dict[str, Callable[[dict], nn.Module]] = {
    "resnet": lambda c: ResNet(width=c.get("width", 32), dropout=c.get("dropout", 0.0)),
    "efficient": lambda c: MBConvNet(dropout=c.get("dropout", 0.0)),
}


def build_model(name: str, cfg: dict) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, expected one of {sorted(MODELS)}")
    return MODELS[name](cfg)


# Weight decay when a config does not give one: the PyTorch default of each optimiser.
# Only AdamW decays by default; for the others 0 is the library default (Milestone 2 step 2).
DEFAULT_WEIGHT_DECAY = {"sgd": 0.0, "rmsprop": 0.0, "adam": 0.0, "nadam": 0.0, "adamw": 0.01}
OPTIMIZERS = tuple(DEFAULT_WEIGHT_DECAY)


def make_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """The optimiser named by cfg["optimizer"] (default adamw), PyTorch defaults except lr,
    weight decay and, for SGD, momentum 0.9 with Nesterov.

    Step 1 (classifiers) always uses AdamW. Step 2 (optimiser study) varies it:
      sgd     SGD, momentum 0.9, nesterov=True
      rmsprop RMSprop, alpha 0.99, eps 1e-8, no momentum
      adam    Adam, betas (0.9, 0.999), eps 1e-8
      nadam   NAdam, betas (0.9, 0.999), eps 1e-8, momentum_decay 4e-3
      adamw   AdamW, betas (0.9, 0.999), eps 1e-8, decoupled weight decay
    """
    name = cfg.get("optimizer", "adamw")
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {name!r}, expected one of {list(OPTIMIZERS)}")
    lr = cfg["lr"]
    wd = cfg.get("weight_decay", DEFAULT_WEIGHT_DECAY[name])
    params = model.parameters()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def steps_to_fraction(history: list[dict], target_acc: float, fraction: float = 0.9) -> int | None:
    """First checked step at which VAL accuracy reaches `fraction` of `target_acc`.

    `target_acc` is the run's own best VAL accuracy (the reported one). VAL is only checked
    every `eval_every` steps, so the answer is a multiple of it. None if never reached.
    """
    for h in history:
        if h["val_acc"] >= fraction * target_acc:
            return int(h["step"])
    return None


@torch.no_grad()
def measure_inference(model: nn.Module, images: np.ndarray, device: torch.device,
                      batch_size: int = 256, repeats: int = 3) -> dict:
    """Forward-pass time per image on the given images (VAL), shared timing method.

    Images are moved to the device first, so only the model is timed (not the copy). One
    warm-up pass (cuDNN picks its kernels, memory is allocated), then `repeats` timed passes;
    the median is reported. torch.cuda.synchronize() makes the clock wait for the GPU.
    """
    model.eval()
    batches = [to_batch(images[i:i + batch_size], device)
               for i in range(0, len(images), batch_size)]

    def one_pass() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for x in batches:
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - t0

    one_pass()  # warm-up, not timed
    seconds = float(np.median([one_pass() for _ in range(repeats)]))
    return {"inference_ms_per_image": 1000 * seconds / len(images),
            "inference_images_per_s": len(images) / seconds,
            "inference_batch_size": batch_size}


def train(cfg: dict, model_name: str, run_id: str, train_x, train_y, val_x, val_y,
          ckpt_dir: Path, runs_dir: Path = Path("results/runs"),
          device: torch.device | None = None, label_percent: int = 100,
          study: str = STUDY) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    model = build_model(model_name, cfg).to(device)
    optimizer = make_optimizer(model, cfg)

    record = RunRecord.open(run_id, study=study, seed=cfg["seed"], runs_dir=runs_dir,
                            config={**cfg, "model": model_name, "label_percent": label_percent,
                                    "n_train_labels": int(len(train_x)), "pretrained": False})
    resume_dir = ckpt_dir / "resume"
    state = resume_if_possible(resume_dir, model=model, optimizer=optimizer, map_location=device)
    step = state["step"] if state else 0
    extra = state["extra"] if state else {}
    best_f1 = extra.get("best_f1", -1.0)
    best_step = extra.get("best_step", 0)
    bad = extra.get("bad", 0)
    history = extra.get("history", [])
    stopped = extra.get("stopped", False)
    best_path = ckpt_dir / "best.pt"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()  # peak of THIS run, not of earlier ones
    bs, max_steps = cfg["batch_size"], cfg["max_steps"]
    with record.session():
        while step < max_steps and not stopped:
            idx = _batch_indices(len(train_x), bs, cfg["seed"], step)
            x = to_batch(train_x[idx], device)
            y = torch.from_numpy(train_y[idx]).to(device)
            if cfg["augment"]:
                x = augment_batch(x, torch.Generator().manual_seed(cfg["seed"] * 1_000_003 + step))
            model.train()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1

            if step % cfg["eval_every"] == 0 or step == max_steps:
                val = evaluate(model, val_x, val_y, device)
                train_acc = float((logits.argmax(1) == y).float().mean().item())
                history.append({"step": step, "train_loss": float(loss.item()),
                                "train_acc_batch": train_acc,
                                **{f"val_{k}": v for k, v in val.items()}})
                print(f"step {step:5d}  train_loss {loss.item():.4f}  "
                      f"val_acc {val['acc']:.4f}  val_macro_f1 {val['macro_f1']:.4f}", flush=True)
                if val["macro_f1"] > best_f1:
                    best_f1, best_step, bad = val["macro_f1"], step, 0
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": model.state_dict(), "arch": model_name, "config": cfg,
                                "step": step, "val_macro_f1": best_f1}, best_path)
                else:
                    bad += 1
                stopped = bad >= cfg["patience"]
                save_checkpoint(resume_dir, model=model, optimizer=optimizer, epoch=0, step=step,
                                extra={"best_f1": best_f1, "best_step": best_step, "bad": bad,
                                       "history": history, "stopped": stopped})
                record.record_peak_memory()

        # Report the best-on-VAL weights, not the last ones.
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        val = evaluate(model, val_x, val_y, device)
        metrics = {
            "val_acc": val["acc"], "val_macro_f1": val["macro_f1"], "val_loss": val["loss"],
            "best_step": best_step, "steps_run": step, "stopped_early": bool(stopped),
            "steps_to_90pct_val_acc": steps_to_fraction(history, val["acc"]),
            "n_params": count_params(model),
            "best_ckpt_sha256": sha256_file(best_path),
            "history": history,
            **measure_inference(model, val_x, device),
        }
        record.update_metrics(metrics)
        record.finish()
    return record.data


def evaluate_test_once(model_name: str, run_id: str, test_x, test_y, ckpt_dir: Path,
                       runs_dir: Path = Path("results/runs"),
                       device: torch.device | None = None) -> dict:
    """Evaluate the selected run's best.pt on TEST, exactly once, and add it to its record."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(runs_dir) / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no run record {path}: train this trial first")
    record = RunRecord.open(run_id, study=STUDY, runs_dir=runs_dir)
    m = record.data["metrics"]
    if "test_macro_f1" in m:
        record.data["sessions"].pop()  # this was not a training session
        record.finish()
        raise RuntimeError(f"{run_id} was already evaluated on TEST; TEST is used once")
    best_path = ckpt_dir / "best.pt"
    if sha256_file(best_path) != m.get("best_ckpt_sha256"):
        record.data["sessions"].pop()
        record.finish()
        raise RuntimeError(f"{best_path} does not match the hash written when {run_id} finished")
    ckpt = torch.load(best_path, map_location=device)
    model = build_model(model_name, ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    test = evaluate(model, test_x, test_y, device)
    record.data["sessions"].pop()  # keep training_time_s = training only
    record.update_metrics({"test_acc": test["acc"], "test_macro_f1": test["macro_f1"],
                           "test_loss": test["loss"]})
    record.finish()
    return record.data


def _evaluate_ckpt(checkpoint_path: Path, split: str, subset: Subset) -> dict:
    """Evaluator for scripts/evaluate_checkpoint.py (model types: the MODELS keys)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(ckpt["arch"], ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    x, y = subset.get(split)
    return evaluate(model, x, y, device)


for _name in MODELS:
    register_evaluator(_name)(_evaluate_ckpt)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--ckpt-root", type=Path, default=Path("checkpoints"))
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p.add_argument("--seed", type=int, default=None, help="override (repeated runs only)")
    p.add_argument("--eval-test", action="store_true",
                   help="evaluate the finished run on TEST, once; no training")
    args = p.parse_args()

    with open(args.config) as f:
        raw = yaml.safe_load(f)
    cfg = resolve_trial_config(raw, args.trial)
    if args.seed is not None:
        cfg["seed"] = args.seed
    model_name = raw["model"]
    run_id = run_id_for(args.trial, 100, cfg["seed"], raw.get("run_prefix", model_name))
    ckpt_dir = args.ckpt_root / run_id
    subset = load_subset(args.npz)

    if args.eval_test:
        test_x, test_y = subset.get("test")
        m = evaluate_test_once(model_name, run_id, test_x, test_y, ckpt_dir,
                               args.runs_dir)["metrics"]
        print(f"{run_id} TEST: acc={m['test_acc']:.4f} macro_f1={m['test_macro_f1']:.4f}")
        return

    train_x, train_y = subset.get("train")
    val_x, val_y = subset.get("val")
    print(f"run_id={run_id} model={model_name} n_train={len(train_x)} config={cfg}")
    data = train(cfg, model_name, run_id, train_x, train_y, val_x, val_y, ckpt_dir,
                 args.runs_dir, study=raw.get("study", STUDY))
    m = data["metrics"]
    print(f"status={data['status']} val_acc={m['val_acc']:.4f} "
          f"val_macro_f1={m['val_macro_f1']:.4f} best_step={m['best_step']} "
          f"steps_run={m['steps_run']} params={m['n_params']:,} "
          f"time={data['training_time_s']:.0f}s peak_mem={data['peak_gpu_memory_mb']:.0f}MB "
          f"infer={m['inference_ms_per_image']:.3f}ms/img")


if __name__ == "__main__":
    main()
