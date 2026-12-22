"""src/reporting/optimizers.py on synthetic run records (no files needed)."""
import pytest

from src.reporting.optimizers import best_per_optimizer, best_seed_run, collect, grid, seed_stats


def _rec(opt, lr, seed, f1, status="completed", steps_to_90=1000, test=None):
    trial = f"{opt}_lr{lr:g}"
    m = {"val_acc": f1 + 0.001, "val_macro_f1": f1, "best_step": 2000, "steps_run": 3000,
         "steps_to_90pct_val_acc": steps_to_90, "history": []}
    if test is not None:
        m["test_acc"], m["test_macro_f1"] = test + 0.001, test
    return {"run_id": f"op_{trial}_p100_s{seed}", "status": status, "gpu": "Tesla T4",
            "config": {"optimizer": opt, "lr": lr, "weight_decay": 0.0, "seed": seed},
            "metrics": m, "training_time_s": 240.0, "peak_gpu_memory_mb": 1678.0}


def _study():
    recs = []
    for opt, lrs in {"sgd": [0.01, 0.03, 0.1], "adam": [1e-3, 3e-3, 1e-2]}.items():
        for lr, f1 in zip(lrs, (0.70, 0.74, 0.72), strict=True):
            recs.append(_rec(opt, lr, 0, f1 + (0.01 if opt == "adam" else 0)))
    recs += [_rec("adam", 3e-3, 1, 0.73), _rec("adam", 3e-3, 2, 0.74, test=None)]
    return recs


def test_collect_keeps_only_completed_study_runs():
    recs = _study() + [_rec("sgd", 0.5, 0, 0.1, status="failed"),
                       {**_rec("adam", 1e-3, 0, 0.5), "run_id": "ef_r1_p100_s0"}]
    rows = collect(recs)
    assert len(rows) == 8
    assert all(r["run_id"].startswith("op_") and r["trial"].count("_lr") == 1 for r in rows)
    assert {r["trial"] for r in rows if r["seed"] == 1} == {"adam_lr0.003"}


def test_best_per_optimizer_sorted_and_marks_grid_edge():
    rows = collect(_study())
    best = best_per_optimizer(rows)
    assert [b["optimizer"] for b in best] == ["adam", "sgd"]  # adam 0.75 > sgd 0.74
    assert best[0]["lr"] == 3e-3 and best[0]["at_grid_edge"] is False  # middle of its grid
    rows2 = collect([_rec("sgd", 0.01, 0, 0.7), _rec("sgd", 0.03, 0, 0.72),
                     _rec("sgd", 0.1, 0, 0.74)])
    assert best_per_optimizer(rows2)[0]["at_grid_edge"] is True  # best at the largest lr
    assert grid(rows)["sgd"] == [0.01, 0.03, 0.1]


def test_seed_stats_use_sample_std():
    rows = collect(_study())
    s = seed_stats(rows, "adam_lr0.003")
    v = [0.75, 0.73, 0.74]
    assert s["seeds"] == [0, 1, 2]
    assert s["val_macro_f1_mean"] == pytest.approx(sum(v) / 3)
    assert s["val_macro_f1_std"] == pytest.approx(0.01)  # n - 1, not n
    with pytest.raises(ValueError):
        seed_stats(rows, "sgd_lr0.03")  # one seed only


def test_best_seed_run_is_the_highest_val_macro_f1():
    rows = collect(_study())
    assert best_seed_run(rows, "adam_lr0.003")["seed"] == 0
