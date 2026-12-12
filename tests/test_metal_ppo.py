"""Numerical checks of the training shaders against the PyTorch PPO path."""

import unittest

import torch

import metal_ppo
from train import NETWORKS, ActorCritic


@unittest.skipUnless(
    torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal unavailable"
)
class MetalPPOTest(unittest.TestCase):
    def test_minibatch_gradients(self):
        # Offsets and a partial last minibatch exercise indexing into a shared permutation.
        torch.manual_seed(7)
        for network in NETWORKS:
            ac = ActorCritic(52, 9, network).to("mps")
            obs = torch.randn(101, 52, device="mps")
            with torch.no_grad():
                d, value = ac.dist(obs)
                actions = d.sample()
                old_lp = d.log_prob(actions).sum(1) + torch.randn_like(value) * 0.4
                old_v = value + torch.randn_like(value) * 0.5
                advantages = torch.randn_like(value)
                returns = torch.randn_like(value)
            for i in torch.randperm(101, device="mps").split(48):
                with self.subTest(network=network, offset=i.storage_offset()):
                    ac.zero_grad()
                    d, v = ac.dist(obs[i])
                    diff = d.log_prob(actions[i]).sum(1) - old_lp[i]
                    ratio = diff.exp()
                    clipped = old_v[i] + (v - old_v[i]).clamp(-0.2, 0.2)
                    policy = -torch.minimum(
                        advantages[i] * ratio, advantages[i] * ratio.clamp(0.8, 1.2)
                    ).mean()
                    critic = torch.maximum((v - returns[i]) ** 2, (clipped - returns[i]) ** 2).mean()
                    loss = policy + 0.5 * critic - 0.01 * d.entropy().sum(1).mean()
                    loss.backward()
                    reference = [p.grad.clone() for p in ac.parameters()]
                    ac.zero_grad()
                    metrics = metal_ppo.backward(
                        ac, i, obs, actions, old_lp, advantages, returns, old_v, 0.2, 0.01
                    )
                    expected = torch.stack(((ratio - 1 - diff).mean(), loss))
                    torch.testing.assert_close(metrics, expected, rtol=1e-4, atol=1e-5)
                    for param, grad in zip(ac.parameters(), reference):
                        torch.testing.assert_close(param.grad, grad, rtol=1e-4, atol=1e-5)

    @torch.no_grad()
    def test_sample_writes_selected_rollout_step(self):
        ac = ActorCritic(52, 9, "shallow").to("mps")
        actions = torch.zeros(3, 37, 9, device="mps")
        lp = torch.zeros(3, 37, device="mps")
        obs = torch.randn(37, 52, device="mps")
        v = metal_ppo.sample(ac, obs, actions[1], lp[1])
        d, expected = ac.dist(obs)
        torch.testing.assert_close(v, expected)
        torch.testing.assert_close(lp[1], d.log_prob(actions[1]).sum(1), atol=1e-5, rtol=1e-5)
        for j in (0, 2):
            self.assertEqual(actions[j].abs().sum().item(), 0)
            self.assertEqual(lp[j].abs().sum().item(), 0)
