import pytest

torch = pytest.importorskip("torch")

from src.utils.checkpoint import (  # noqa: E402
    latest_checkpoint,
    load_checkpoint,
    resume_if_possible,
    save_checkpoint,
)


def _setup():
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    return model, opt, sched


def test_save_then_resume_restores_everything(tmp_path):
    model, opt, sched = _setup()
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    sched.step()
    save_checkpoint(tmp_path, model=model, optimizer=opt, scheduler=sched, epoch=3, step=120,
                    extra={"best_val": 0.9})

    model2, opt2, sched2 = _setup()
    meta = resume_if_possible(tmp_path, model=model2, optimizer=opt2, scheduler=sched2)
    assert meta == {"epoch": 3, "step": 120, "extra": {"best_val": 0.9}}
    for a, b in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.equal(a, b)
    assert opt2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
    assert sched2.last_epoch == sched.last_epoch


def test_latest_is_highest_step_and_old_ones_pruned(tmp_path):
    model, opt, sched = _setup()
    for step in (10, 20, 30):
        save_checkpoint(tmp_path, model=model, optimizer=opt, scheduler=sched,
                        epoch=0, step=step, keep_last=2)
    assert latest_checkpoint(tmp_path).name == "step_000000030.pt"
    assert sorted(p.name for p in tmp_path.glob("step_*.pt")) == [
        "step_000000020.pt", "step_000000030.pt"]
    assert not list(tmp_path.glob("*.tmp"))


def test_resume_returns_none_when_no_checkpoint(tmp_path):
    model, opt, sched = _setup()
    assert resume_if_possible(tmp_path / "empty", model=model) is None


def test_rng_state_is_restored(tmp_path):
    model, opt, sched = _setup()
    save_checkpoint(tmp_path, model=model, epoch=0, step=1)
    expected = torch.rand(3)
    torch.rand(5)  # advance the generator
    load_checkpoint(latest_checkpoint(tmp_path), model=model)
    assert torch.equal(torch.rand(3), expected)
