import shutil
import sys
import unittest
from unittest.mock import patch

import torch

from bird_env import SPECIES, BirdEnv
from fast_flight import flight_policy
from train import ActorCritic, advantages


class NativeTest(unittest.TestCase):
    def devices(self):
        devices = []
        if sys.platform in ("darwin", "linux") and shutil.which("clang++"):
            devices.append("cpu")
        if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
            devices.append("mps")
        if not devices:
            self.skipTest("No native backend")
        return devices

    def test_reference_step(self):
        for device in self.devices():
            for physics in ("massless", "wings-v2"):
                for species in SPECIES:
                    with self.subTest(device=device, physics=physics, species=species):

                        def make(native, device=device, species=species, physics=physics):
                            torch.manual_seed(131)
                            return BirdEnv(
                                8,
                                device,
                                species=species,
                                physics=physics,
                                energy_budget=physics == "wings-v2",
                                energy_cost=0.02,
                                native=native,
                            )

                        ref, fast = make(False), make(True)
                        self.assertIsNotNone(fast.kernel)
                        torch.testing.assert_close(fast.obs(), ref.obs())
                        act = torch.randn(8, 9, device=device)
                        for env in (ref, fast):
                            # Force multiple joint stops and test exhausted muscle limits.
                            env.joints[0, :6] = env.j_hi[:6] - 0.001
                            env.qd[0].fill_(15)
                            env.energy[1] = 0
                            env.steps[2] = env.MAX_STEPS - 1
                            env.since_ring[3] = env.RING_TIMEOUT

                        # The original float32 Gauss-Jordan inverse loses precision
                        # when all six axes hit together on a 30 g bird. Compare
                        # against a double-precision inverse for this stress case.
                        def inverse(m):
                            return torch.linalg.inv(m.cpu().double()).float().to(m.device)

                        with patch("bird_env.spd_inverse", inverse):
                            a = ref.step(act)
                        b = fast.step(act)
                        for field in (
                            "pos",
                            "vel",
                            "quat",
                            "joints",
                            "omega",
                            "qd",
                            "target",
                            "work",
                            "energy",
                        ):
                            torch.testing.assert_close(
                                getattr(ref, field), getattr(fast, field), atol=0.002, rtol=0.001
                            )
                        torch.testing.assert_close(ref.obs(), fast.obs(), atol=0.001, rtol=0.001)
                        for x, y in zip(a[:3], b[:3]):
                            torch.testing.assert_close(x, y, atol=0.001, rtol=0.001)
                        for key in a[3]:
                            torch.testing.assert_close(a[3][key], b[3][key], atol=0.001, rtol=0.001)

    def test_crossing_and_masked_reset(self):
        for device in self.devices():
            env = BirdEnv(4, device, native=True)
            self.assertIsNotNone(env.kernel)
            env.ring_pos[0] = env.pos[0] + env.vel[0] * 0.005
            env.ring_n[0] = env.vel[0] / env.vel[0].norm()
            _, _, _, info = env.step(torch.zeros(4, 9, device=device))
            self.assertEqual(info["passed"].tolist(), [True, False, False, False])
            self.assertEqual(env.rings.tolist(), [1, 0, 0, 0])
            self.assertGreater(env.prev_dist[0].item(), 15)
            before = env.obs().clone()
            env.reset(info["passed"])
            self.assertEqual(env.steps.tolist(), [0, 1, 1, 1])
            self.assertEqual(env.rings.tolist(), [0, 0, 0, 0])
            self.assertEqual(info["rings"].tolist(), [1, 0, 0, 0])
            torch.testing.assert_close(env.obs()[1:], before[1:])
            torch.testing.assert_close(env.prev_dist, (env.ring_pos - env.pos).norm(dim=1))
            self.assertTrue(torch.isfinite(env.obs()).all())

    def test_checkpoint_actor(self):
        for physics in ("massless", "wings-v2"):
            env = BirdEnv(1, "cpu", physics=physics)
            model = ActorCritic(env.N_OBS, 9).eval()
            infer = flight_policy(env, model)
            for _ in range(10):
                x = torch.randn(1, env.N_OBS) * 10
                torch.testing.assert_close(infer(x), model.act_deterministic(x))

    def test_metal_advantages(self):
        if "mps" not in self.devices():
            self.skipTest("Metal unavailable")
        env = BirdEnv(37, "mps")
        rewards = torch.randn(32, 37)
        values = torch.randn_like(rewards)
        done = (torch.rand_like(values) < 0.1).float()
        last = torch.randn(37)
        data = (rewards, values, done, last)
        ref = advantages(*data, 0.99, 0.95)
        fast = advantages(*(v.to("mps") for v in data), 0.99, 0.95, env.kernel.lib)
        torch.testing.assert_close(fast.cpu(), ref, rtol=1e-5, atol=1e-5)

    def test_fallback(self):
        self.assertIsNone(BirdEnv(1, "cpu", native=False).kernel)
        self.assertIsNone(BirdEnv(1, "cpu", soaring=True).kernel)
        self.assertIsNone(BirdEnv(1, "cpu", physics="wings-v1").kernel)
