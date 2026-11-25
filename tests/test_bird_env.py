import unittest

import torch

from bird_env import SPECIES, BirdEnv


class MaskedEnvironmentTest(unittest.TestCase):
    def test_ring_radius_change_applies_to_next_transition(self):
        env = BirdEnv(1, "cpu", physics="massless")
        env.pos[:] = torch.tensor([1.0, 1.5, 40.0])
        env.ring_pos[:] = torch.tensor([0.0, 0.0, 40.0])
        env.ring_n[:] = torch.tensor([1.0, 0.0, 0.0])
        start = torch.tensor([[-1.0, 1.5, 40.0]])
        action = torch.zeros(1, BirdEnv.N_ACT)

        env.ring_radius = 1.0
        self.assertFalse(env._transition(start, action)[3]["passed"].item())
        env.ring_radius = 2.0
        self.assertTrue(env._transition(start, action)[3]["passed"].item())

    def test_fixed_shape_reset_preserves_active_birds(self):
        env = BirdEnv(3, "cpu", energy_budget=True, soaring=True)
        env.static_masks = True  # exercise the CUDA update path without requiring a GPU
        env.steps.fill_(37)
        env.since_ring.fill_(12)
        env.rings.fill_(2)
        env.energy.fill_(11)
        fields = ("pos", "vel", "quat", "joints", "ring_pos", "ring_n", "prev_dist", "steps",
                  "since_ring", "rings", "energy", "wind_ref", "wind_dir", "therm")
        before = {name: getattr(env, name).clone() for name in fields}
        done = torch.tensor([False, True, False])
        env.reset(done)

        for name, value in before.items():
            torch.testing.assert_close(getattr(env, name)[~done], value[~done])
        self.assertEqual(env.steps[1].item(), 0)
        self.assertEqual(env.since_ring[1].item(), 0)
        self.assertEqual(env.rings[1].item(), 0)
        self.assertEqual(env.energy[1].item(), env.e_max)
        self.assertGreaterEqual(env.pos[1, 2].item(), 35)
        torch.testing.assert_close(env.ring_n[1].norm(), torch.tensor(1.0))
        torch.testing.assert_close(env.prev_dist[1], (env.ring_pos[1] - env.pos[1]).norm())

    def test_fixed_shape_ring_spawn_preserves_unselected_rings(self):
        env = BirdEnv(3, "cpu")
        env.static_masks = True
        old_pos, old_normal = env.ring_pos.clone(), env.ring_n.clone()
        passed = torch.tensor([True, False, True])
        env.spawn_ring(passed, env.ring_pos, torch.zeros(3))
        torch.testing.assert_close(env.ring_pos[~passed], old_pos[~passed])
        torch.testing.assert_close(env.ring_n[~passed], old_normal[~passed])
        self.assertTrue(((env.ring_pos - old_pos)[passed, 0] > 0).all())
        torch.testing.assert_close(env.ring_n[passed].norm(dim=-1), torch.ones(2))


class PhysicsAndFeaturesTest(unittest.TestCase):
    def test_all_species_and_physics_step_cleanly(self):
        for physics in BirdEnv.PHYSICS:
            env = BirdEnv(2, "cpu", species="hawk", physics=physics)
            self.assertEqual(env.obs().shape, (2, BirdEnv.n_obs(physics)))
            for step in range(5):
                act = torch.full((2, BirdEnv.N_ACT), 1.0 if step % 2 == 0 else -1.0)
                rew, term, trunc, info = env.step(act)
                self.assertEqual(rew.shape, (2,))
                self.assertTrue(torch.isfinite(env.obs()).all())
                self.assertTrue((env.joints >= env.j_lo - 1e-6).all())
                self.assertTrue((env.joints <= env.j_hi + 1e-6).all())

        for species in SPECIES:
            env = BirdEnv(2, "cpu", species=species, physics="wings-v2")
            rew, _, _, _ = env.step(torch.zeros(2, BirdEnv.N_ACT))
            self.assertTrue(torch.isfinite(rew).all())
            self.assertTrue(torch.isfinite(env.pos).all())

    def test_energy_budget_drains_and_weakens_muscles(self):
        env = BirdEnv(2, "cpu", physics="wings-v2", energy_budget=True)
        start_energy = env.energy.clone()
        for t in range(10):
            act = torch.full((2, BirdEnv.N_ACT), 1.0 if t % 2 == 0 else -1.0)
            env.step(act)
        self.assertTrue((env.energy < start_energy).all())
        self.assertTrue((env.energy >= 0).all())

        env.energy.zero_()
        env.joints.zero_()
        env.qd.zero_()
        env.step(torch.ones(2, BirdEnv.N_ACT))
        weak_qd = env.qd.abs().max().item()

        env2 = BirdEnv(2, "cpu", physics="wings-v2", energy_budget=True)
        env2.joints.zero_()
        env2.qd.zero_()
        env2.step(torch.ones(2, BirdEnv.N_ACT))
        full_qd = env2.qd.abs().max().item()
        self.assertLess(weak_qd, full_qd * 0.5)

    def test_soaring_wind_and_thermals(self):
        env = BirdEnv(1, "cpu", physics="wings-v2", soaring=True)
        env.therm[0, 0] = torch.tensor([10.0, 20.0, 4.0, 25.0])
        env.therm[0, 1:] = torch.tensor([5000.0, 5000.0, 1.5, 15.0])
        pos = torch.tensor([[10.0, 20.0, 40.0]])
        w = env.wind_at(pos, env.wind_ref, env.wind_dir, env.therm)
        self.assertGreater(w[0, 2].item(), 3.0)
        far_pos = torch.tensor([[2000.0, 2000.0, 40.0]])
        w_far = env.wind_at(far_pos, env.wind_ref, env.wind_dir, env.therm)
        self.assertAlmostEqual(w_far[0, 2].item(), -env.SINK, places=4)
