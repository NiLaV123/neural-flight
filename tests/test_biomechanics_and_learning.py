"""Comprehensive tests for wings-v3 folding, generalist morphology, evolution,
left-right symmetry augmentation, recurrent GRU policies, domain randomization,
and fused Metal 11-action PPO/Adam."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from bird_env import BirdEnv, act_mirror_spec, obs_mirror_spec
from flight_view import bird_mesh
from train import NETWORKS, ActorCritic

ROOT = Path(__file__).resolve().parents[1]


class BiomechanicsAndMorphologyTest(unittest.TestCase):
    def test_wings_v3_folding_reduces_drag_and_inertia(self):
        # Folding the wrists tucks outer wing segments aft, reducing aerodynamic drag and spanwise reach.
        env_open = BirdEnv(1, "cpu", species="hawk", physics="wings-v3", native=False)
        env_fold = BirdEnv(1, "cpu", species="hawk", physics="wings-v3", native=False)
        for e in (env_open, env_fold):
            e.pos[:] = torch.tensor([[0.0, 0.0, 50.0]])
            e.vel[:] = torch.tensor([[20.0, 0.0, 0.0]])
            e.quat[:] = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
            e.omega.zero_()
            e.joints.zero_()
            e.joints[:, 8] = 0.5
        env_fold.joints[:, 9] = 1.1
        env_fold.joints[:, 10] = 1.1

        r_open, c_open, n_open, s_open, a_open = env_open.surfaces(env_open.joints)
        r_fold, c_fold, n_fold, s_fold, a_fold = env_fold.surfaces(env_fold.joints)
        # Outer segments move inward (smaller |y|) and aft (more negative x) with smaller exposed area.
        self.assertLess(r_fold[0, 2, 1].item(), r_open[0, 2, 1].item() * 0.75)
        self.assertLess(r_fold[0, 2, 0].item(), -0.15)
        self.assertLess(a_fold[0, 1:3].sum().item(), a_open[0, 1:3].sum().item() * 0.75)
        # Forward aerodynamic drag drops substantially when tucked for a dive.
        v_air = torch.tensor([[20.0, 0.0, 0.0]])
        z3 = torch.zeros(1, 3)
        z_rd = torch.zeros_like(r_open)
        f_open = env_open.aero(v_air, z3, r_open, c_open, n_open, s_open, a_open, z_rd, per_surface=True)
        f_fold = env_fold.aero(v_air, z3, r_fold, c_fold, n_fold, s_fold, a_fold, z_rd, per_surface=True)
        self.assertLess(abs(f_fold[0, :, 0].sum().item()), abs(f_open[0, :, 0].sum().item()) * 0.55)
        self.assertLess(
            abs(f_fold[0, [1, 2, 4, 5], 0].sum().item()),
            abs(f_open[0, [1, 2, 4, 5], 0].sum().item()) * 0.20,
        )

    def test_wings_v3_and_generalist_native_parity(self):
        devices = ["cpu"]
        if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
            devices.append("mps")
        for dev in devices:
            for species in ("hawk", "generalist"):
                with self.subTest(dev=dev, species=species):
                    torch.manual_seed(55)
                    ref = BirdEnv(
                        6, dev, species=species, physics="wings-v3",
                        energy_budget=True, soaring=True, native=False,
                    )
                    torch.manual_seed(55)
                    fast = BirdEnv(
                        6, dev, species=species, physics="wings-v3",
                        energy_budget=True, soaring=True, native=True,
                    )
                    self.assertIsNotNone(fast.kernel)
                    torch.testing.assert_close(fast.obs(), ref.obs(), atol=1e-5, rtol=1e-5)
                    act = torch.randn(6, 11, device=dev) * 0.6
                    a = ref.step(act)
                    b = fast.step(act)
                    torch.testing.assert_close(a[0], b[0], atol=3e-3, rtol=3e-3)
                    torch.testing.assert_close(ref.obs(), fast.obs(), atol=3e-3, rtol=3e-3)
                    torch.testing.assert_close(ref.joints, fast.joints, atol=3e-3, rtol=3e-3)

    def test_bird_mesh_folds_outer_feathers(self):
        meta = {
            "scale": 1.0,
            "half_span": 0.6,
            "chord": 0.2,
            "shoulder": [0.0, 0.06, 0.02],
            "tail_pos": [-0.38, 0.0, 0.0],
            "tail_area": [0.02, 0.06],
            "incidence": 0.06,
            "colors": ["#3b4a63", "#d9dde6", "#2d3a50"],
        }
        j_open = [0.0] * 11
        j_fold = [0.0] * 9 + [1.1, 1.1]
        max_y_open = max(abs(p[:, 1]).max() for p, _ in bird_mesh(meta, j_open))
        max_y_fold = max(abs(p[:, 1]).max() for p, _ in bird_mesh(meta, j_fold))
        self.assertLess(max_y_fold, max_y_open * 0.75)

    def test_exact_sagittal_symmetry(self):
        for physics in BirdEnv.PHYSICS:
            for gen in (False, True):
                with self.subTest(physics=physics, generalist=gen):
                    op, osgn = obs_mirror_spec(physics, gen)
                    ap, asgn = act_mirror_spec(physics)
                    soar = physics in ("wings-v2", "wings-v3")
                    e1 = BirdEnv(1, "cpu", species="hawk", physics=physics, soaring=soar, generalist=gen, native=False)
                    e2 = BirdEnv(1, "cpu", species="hawk", physics=physics, soaring=soar, generalist=gen, native=False)
                    e2.pos[0] = e1.pos[0] * torch.tensor([1.0, -1.0, 1.0])
                    e2.vel[0] = e1.vel[0] * torch.tensor([1.0, -1.0, 1.0])
                    e2.quat[0] = e1.quat[0] * torch.tensor([1.0, -1.0, 1.0, -1.0])
                    e2.omega[0] = e1.omega[0] * torch.tensor([-1.0, 1.0, -1.0])
                    e2.ring_pos[0] = e1.ring_pos[0] * torch.tensor([1.0, -1.0, 1.0])
                    e2.ring_n[0] = e1.ring_n[0] * torch.tensor([1.0, -1.0, 1.0])
                    e2.prev_dist.copy_(e1.prev_dist)
                    e2.joints.copy_(e1.joints)
                    e2.target.copy_(e1.target)
                    if soar:
                        e2.wind_ref.copy_(e1.wind_ref)
                        e2.wind_dir[0] = e1.wind_dir[0] * torch.tensor([1.0, -1.0])
                        e2.therm.copy_(e1.therm)
                        e2.therm[..., 1] *= -1
                    o1_m = e1.obs()[:, op] * torch.tensor(osgn)
                    torch.testing.assert_close(o1_m, e2.obs(), atol=1e-5, rtol=1e-5)
                    act = torch.randn(1, e1.N_ACT).clamp(-0.8, 0.8)
                    act_m = act[:, ap] * torch.tensor(asgn)
                    r1 = e1.step(act)[0]
                    r2 = e2.step(act_m)[0]
                    torch.testing.assert_close(r1, r2, atol=1e-4, rtol=1e-4)
                    o1_next = e1.obs()[:, op] * torch.tensor(osgn)
                    torch.testing.assert_close(o1_next, e2.obs(), atol=1e-4, rtol=1e-4)


class LearningAndEvolutionTest(unittest.TestCase):
    def run_cmd(self, cmd):
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=90, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_train_wings_v3_symmetry_domain_rand_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v3_sym"
            self.run_cmd([
                sys.executable, "train.py", "--out", str(out), "--device", "cpu", "--no-compile",
                "--species", "generalist", "--physics", "wings-v3", "--soaring", "--energy-budget",
                "--symmetry", "--domain-rand", "--network", "shallow",
                "--envs", "4", "--steps", "4", "--iters", "2", "--epochs", "1",
            ])
            ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ck["physics"], "wings-v3")
            self.assertTrue(ck["generalist"])
            self.assertTrue(ck["symmetry"])
            self.assertTrue(ck["domain_rand"])
            # Replay generalist checkpoint on a different named species (albatross)
            rep = Path(tmp) / "albatross.json"
            self.run_cmd([
                sys.executable, "replay.py", "--ckpt", str(out / "latest.pt"),
                "--species", "albatross", "--birds", "1", "--seconds", "0.4", "--out", str(rep),
            ])
            data = json.loads(rep.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["species"], "albatross")
            self.assertEqual(data["meta"]["n_act"], 11)
            self.assertEqual(len(data["birds"][0]["frames"][0]), 20)

    def test_train_recurrent_gru_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gru_run"
            self.run_cmd([
                sys.executable, "train.py", "--out", str(out), "--device", "cpu", "--no-compile",
                "--physics", "wings-v3", "--recurrent", "--symmetry", "--domain-rand",
                "--network", "compact", "--envs", "4", "--steps", "6", "--iters", "1", "--epochs", "1",
            ])
            ck = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
            self.assertTrue(ck["recurrent"])
            self.run_cmd([
                sys.executable, "train.py", "--out", str(out), "--device", "cpu", "--no-compile",
                "--resume", str(out / "latest.pt"),
                "--envs", "4", "--steps", "6", "--iters", "1", "--epochs", "1",
            ])
            ck2 = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ck2["iter"], 1)
            rep = Path(tmp) / "gru_rep.json"
            self.run_cmd([
                sys.executable, "replay.py", "--ckpt", str(out / "latest.pt"),
                "--birds", "2", "--seconds", "0.4", "--out", str(rep),
            ])
            self.assertTrue(rep.is_file())

    def test_morphology_evolution_zero_shot_and_coevolve(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Co-evolution from scratch
            evo_out = Path(tmp) / "coevo"
            self.run_cmd([
                sys.executable, "evolve.py", "--out", str(evo_out), "--device", "cpu",
                "--physics", "wings-v3", "--network", "shallow", "--objective", "efficiency",
                "--generations", "2", "--pop", "6", "--trials", "1", "--seconds", "0.5", "--train-iters", "1",
            ])
            self.assertTrue((evo_out / "morph.json").is_file())
            self.assertTrue((evo_out / "best.pt").is_file())
            morph_data = json.loads((evo_out / "morph.json").read_text(encoding="utf-8"))
            self.assertEqual(len(morph_data["history"]), 2)
            # 2. Zero-shot evolution reusing the saved generalist checkpoint
            evo2 = Path(tmp) / "zeroshot"
            self.run_cmd([
                sys.executable, "evolve.py", "--ckpt", str(evo_out / "best.pt"),
                "--out", str(evo2), "--device", "cpu", "--objective", "speed",
                "--generations", "2", "--pop", "6", "--trials", "1", "--seconds", "0.5",
            ])
            self.assertTrue((evo2 / "best.pt").is_file())
            # Ensure the evolved custom bird replays cleanly
            rep = Path(tmp) / "evolved.json"
            self.run_cmd([
                sys.executable, "replay.py", "--ckpt", str(evo2 / "best.pt"),
                "--birds", "1", "--seconds", "0.3", "--out", str(rep),
            ])
            data = json.loads(rep.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["species"], "custom")

    @unittest.skipUnless(
        torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"), "Metal unavailable"
    )
    def test_metal_11act_ppo_and_fused_adam(self):
        import metal_ppo

        torch.manual_seed(17)
        for net in NETWORKS:
            ac1 = ActorCritic(56, 11, net).to("mps")
            ac2 = ActorCritic(56, 11, net).to("mps")
            ac2.load_state_dict(ac1.state_dict())
            opt1 = torch.optim.Adam(ac1.parameters(), lr=3e-4)
            opt2 = torch.optim.Adam(ac2.parameters(), lr=3e-4)
            obs = torch.randn(48, 56, device="mps")
            act = torch.empty(48, 11, device="mps")
            lp = torch.empty(48, device="mps")
            v = metal_ppo.sample(ac1, obs, act, lp, cache=metal_ppo.rollout_cache(ac1))
            d, v_ref = ac1.dist(obs)
            torch.testing.assert_close(v, v_ref, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(lp, d.log_prob(act).sum(1), atol=1e-4, rtol=1e-4)
            old_lp, old_v = lp + 0.1, v + 0.1
            adv, ret = torch.randn(48, device="mps"), torch.randn(48, device="mps")
            idx = torch.arange(48, device="mps")

            opt1.zero_grad(set_to_none=True)
            d1, v1 = ac1.dist(obs)
            ratio = (d1.log_prob(act).sum(1) - old_lp).exp()
            pl = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            vc = old_v + (v1 - old_v).clamp(-0.2, 0.2)
            vl = torch.maximum((v1 - ret) ** 2, (vc - ret) ** 2).mean()
            (pl + 0.5 * vl - 0.01 * d1.entropy().sum(1).mean()).backward()
            torch.nn.utils.clip_grad_norm_(ac1.parameters(), 1.0)
            opt1.step()

            opt2.zero_grad(set_to_none=True)
            metal_ppo.backward(ac2, idx, obs, act, old_lp, adv, ret, old_v, 0.2, 0.01)
            metal_ppo.adam_step(ac2, opt2, 3e-4, 1.0)
            for p1, p2 in zip(ac1.parameters(), ac2.parameters()):
                torch.testing.assert_close(p1, p2, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
