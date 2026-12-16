"""Fused Metal operations for 9-action and 11-action PPO rollouts, updates, and Adam."""

import platform
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def kernels(n_act=9):
    src = f"#define NACT {int(n_act)}\n" + Path(__file__).with_name("ppo.metal").read_text()
    return torch.mps.compile_shader(src)


def _n_act(ac):
    return int(ac.log_std.numel())


def backward(ac, indices, obs, actions, logp, adv, returns, values, clip, ent):
    n_act = _n_act(ac)
    lib = kernels(n_act)
    n, width = indices.numel(), obs.shape[1]
    x = obs.new_empty(n, width)
    lib.gather_normalized(obs, indices, ac.norm.mean, ac.norm.var.sqrt() + 1e-6, x, width, threads=n * width)
    # The specialized shader maps 32 hidden units to one Apple GPU SIMD group.
    if ac.network == "shallow" and not getattr(ac, "recurrent", False) and platform.machine() == "arm64":
        return shallow_backward(ac, indices, x, actions, logp, adv, returns, values, clip, ent)
    mu = ac.actor(x)
    v = ac.critic(x).squeeze(-1)
    dmu = torch.empty_like(mu)
    dv = torch.empty_like(v)
    dstd = torch.empty_like(mu)
    stats = obs.new_empty(n, 2)
    lib.ppo(
        indices,
        mu.detach(),
        v.detach(),
        ac.log_std.detach(),
        actions,
        logp,
        adv,
        returns,
        values,
        dmu,
        dv,
        dstd,
        stats,
        float(clip),
        float(ent),
        threads=n,
    )
    torch.autograd.backward((mu, v), (dmu, dv))
    ac.log_std.grad = dstd.sum(0)
    return stats.mean(0)


@torch.no_grad()
def shallow_backward(ac, indices, x, actions, logp, adv, returns, values, clip, ent):
    n = x.shape[0]
    n_act = _n_act(ac)

    def layers(index):
        return ac.actor[index], ac.critic[index]

    def combine(index):
        a, b = layers(index)
        return torch.cat((a.weight, b.weight)), torch.cat((a.bias, b.bias))

    w, b = combine(0)
    h = torch.addmm(b, x, w.T)
    w2, b2 = combine(2)
    dh = torch.empty_like(h)
    dout = x.new_empty(n, n_act + 1)
    dstd = x.new_empty(n, n_act)
    stats = x.new_empty(n, 2)
    kernels(n_act).shallow(
        indices,
        h,
        w2,
        b2,
        ac.log_std,
        actions,
        logp,
        adv,
        returns,
        values,
        dh,
        dout,
        dstd,
        stats,
        float(clip),
        float(ent),
        threads=n * 32,
        group_size=128 if n % 4 == 0 else 32,
    )
    a, c = layers(0)
    a.weight.grad, c.weight.grad = (dh.T @ x).chunk(2)
    a.bias.grad, c.bias.grad = dh.sum(0).chunk(2)
    a, c = layers(2)
    grad = dout.T @ h
    a.weight.grad = grad[:n_act, :32].contiguous()
    c.weight.grad = grad[n_act:, 32:].contiguous()
    a.bias.grad, c.bias.grad = dout.sum(0).split([n_act, 1])
    ac.log_std.grad = dstd.sum(0)
    return stats.mean(0)


@torch.no_grad()
def rollout_cache(ac):
    """Pre-pack combined weights + normalization scale once per rollout (read-only during rollout)."""
    scale = ac.norm.var.sqrt() + 1e-6
    cache = {"mean": ac.norm.mean, "scale": scale}
    if ac.network == "shallow" and not getattr(ac, "recurrent", False) and platform.machine() == "arm64":
        cache["w1"] = torch.cat((ac.actor[0].weight, ac.critic[0].weight)).T.contiguous()
        cache["b1"] = torch.cat((ac.actor[0].bias, ac.critic[0].bias)).contiguous()
        cache["w2"] = torch.cat((ac.actor[2].weight, ac.critic[2].weight)).contiguous()
        cache["b2"] = torch.cat((ac.actor[2].bias, ac.critic[2].bias)).contiguous()
    return cache


@torch.no_grad()
def sample(ac, obs, actions, logp, cache=None):
    n_act = _n_act(ac)
    lib = kernels(n_act)
    n, width = obs.shape
    mean = cache["mean"] if cache is not None else ac.norm.mean
    scale = cache["scale"] if cache is not None else (ac.norm.var.sqrt() + 1e-6)
    x = obs.new_empty(n, width)
    lib.normalize_rows(obs, mean, scale, x, width, threads=n * width)
    if (
        ac.network == "shallow"
        and not getattr(ac, "recurrent", False)
        and platform.machine() == "arm64"
    ):
        w1 = cache["w1"] if cache is not None else torch.cat((ac.actor[0].weight, ac.critic[0].weight)).T.contiguous()
        b1 = cache["b1"] if cache is not None else torch.cat((ac.actor[0].bias, ac.critic[0].bias)).contiguous()
        w2 = cache["w2"] if cache is not None else torch.cat((ac.actor[2].weight, ac.critic[2].weight)).contiguous()
        b2 = cache["b2"] if cache is not None else torch.cat((ac.actor[2].bias, ac.critic[2].bias)).contiguous()
        h = torch.addmm(b1, x, w1)
        val = obs.new_empty(n)
        lib.shallow_sample(
            h,
            w2,
            b2,
            ac.log_std,
            torch.randn((n, n_act), device=obs.device, dtype=obs.dtype),
            actions,
            logp,
            val,
            threads=n * 32,
            group_size=128 if n % 4 == 0 else 32,
        )
        return val
    mu = ac.actor(x)
    lib.sample_actions(mu, ac.log_std, torch.randn_like(mu), actions, logp, threads=n)
    return ac.critic(x).squeeze(-1)


@torch.no_grad()
def adam_step(ac, opt, lr, max_grad_norm=1.0):
    """Fused grad-norm-clipped Adam step in Metal using torch.optim.Adam's own state tensors.
    Zero CPU synchronization per minibatch!"""
    n_act = _n_act(ac)
    lib = kernels(n_act)
    group = opt.param_groups[0]
    beta1, beta2 = group["betas"]
    eps = group["eps"]
    params = [p for p in ac.parameters() if p.grad is not None]
    if not params:
        return
    # Accumulate global squared gradient norm on GPU without host sync.
    norm_sq = torch.stack([(p.grad * p.grad).sum() for p in params]).sum().reshape(1)
    for p in params:
        state = opt.state[p]
        if not state:
            state["step"] = torch.zeros((), dtype=torch.float32)
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        elif state["step"].device.type != "cpu":
            state["step"] = state["step"].cpu()
        state["step"] += 1.0
        step_val = float(state["step"].item())
        bc1 = 1.0 - beta1 ** step_val
        bc2 = 1.0 - beta2 ** step_val
        lib.adam_step(
            p,
            p.grad.contiguous(),
            state["exp_avg"],
            state["exp_avg_sq"],
            norm_sq,
            float(lr),
            float(beta1),
            float(beta2),
            float(eps),
            float(bc1),
            float(bc2),
            float(max_grad_norm),
            threads=p.numel(),
        )
