"""AdamW written from scratch (Milestone 2, step 2, slide 19).

The fifteen optimiser runs use the PyTorch optimisers. This file is the team's own version of
the AdamW update rule; tests/test_optim.py and scripts/check_own_adamw.py show that it gives the
same weights as torch.optim.AdamW, step by step, up to rounding error.

For every weight w with gradient g, at step t (t = 1, 2, ...):

    w  <-  w * (1 - lr * weight_decay)                  decoupled weight decay (the "W")
    m  <-  beta1 * m + (1 - beta1) * g                  running average of the gradient
    v  <-  beta2 * v + (1 - beta2) * g * g              running average of the squared gradient
    m_hat = m / (1 - beta1**t)                          bias correction: m and v start at 0,
    v_hat = v / (1 - beta2**t)                          so early averages are too small
    w  <-  w - lr * m_hat / (sqrt(v_hat) + eps)

Plain Adam would add weight_decay * w to g instead of the first line. Then the decay would be
divided by sqrt(v_hat) like the rest of the gradient and would act weakly on weights with large
gradients. AdamW takes it out of the gradient, so every weight decays at the same rate.
"""
from __future__ import annotations

import torch
from torch.optim import Optimizer


class MyAdamW(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2) = group["lr"], group["betas"]
            eps, wd = group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t, m, v, g = state["t"], state["m"], state["v"], p.grad
                p.mul_(1 - lr * wd)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                m_hat = m / (1 - b1 ** t)
                v_hat = v / (1 - b2 ** t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))
        return loss
