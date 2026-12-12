"""Fused Metal operations for the nine-action PPO update."""

import platform
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def kernels():
    return torch.mps.compile_shader(Path(__file__).with_name("ppo.metal").read_text())


def backward(ac, indices, obs, actions, logp, adv, returns, values, clip, ent):
    lib = kernels()
    n, width = indices.numel(), obs.shape[1]
    x = obs.new_empty(n, width)
    lib.gather_normalized(obs, indices, ac.norm.mean, ac.norm.var.sqrt() + 1e-6, x, width, threads=n * width)
    # The specialized shader maps 32 hidden units to one Apple GPU SIMD group.
    if ac.network == "shallow" and platform.machine() == "arm64":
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

    def layers(index):
        return ac.actor[index], ac.critic[index]

    def combine(index):
        a, b = layers(index)
        return torch.cat((a.weight, b.weight)), torch.cat((a.bias, b.bias))

    w, b = combine(0)
    h = torch.addmm(b, x, w.T)
    w2, b2 = combine(2)
    dh = torch.empty_like(h)
    dout = x.new_empty(n, 10)
    dstd = x.new_empty(n, 9)
    stats = x.new_empty(n, 2)
    kernels().shallow(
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
    a.weight.grad = grad[:9, :32].contiguous()
    c.weight.grad = grad[9:, 32:].contiguous()
    a.bias.grad, c.bias.grad = dout.sum(0).split([9, 1])
    ac.log_std.grad = dstd.sum(0)
    return stats.mean(0)


@torch.no_grad()
def sample(ac, obs, actions, logp):
    x = ac.norm(obs)
    mu = ac.actor(x)
    kernels().sample_actions(mu, ac.log_std, torch.randn_like(mu), actions, logp, threads=obs.shape[0])
    return ac.critic(x).squeeze(-1)
