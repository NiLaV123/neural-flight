import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


class TrainingSmokeTest(unittest.TestCase):
    def train(self, out, *args):
        cmd = [sys.executable, "train.py", "--out", str(out), "--device", "cpu", "--no-compile",
               "--physics", "massless", "--steps", "1", "--iters", "1", "--epochs", "1", *args]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # A one-step rollout has no episode metrics, but must still save the policy.
        self.assertNotIn("rings/ep", result.stdout)
        return torch.load(out / "latest.pt", map_location="cpu", weights_only=True)

    def assert_optimizer_steps(self, ck, expected):
        steps = {state["step"].item() for state in ck["opt"]["state"].values()}
        self.assertEqual(steps, {expected})
        self.assertTrue(all(torch.isfinite(tensor).all() for tensor in ck["model"].values()))

    def test_single_sample_updates_and_resume_advances_iteration(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            ck = self.train(out, "--envs", "1")
            self.assertEqual(ck["iter"], 0)
            self.assert_optimizer_steps(ck, 1)
            saved_lr = ck["opt"]["param_groups"][0]["lr"]

            ck = self.train(out, "--envs", "1", "--resume", str(out / "latest.pt"))
            self.assertEqual(ck["iter"], 1)
            self.assert_optimizer_steps(ck, 2)
            self.assertAlmostEqual(ck["opt"]["param_groups"][0]["lr"], 1.5 * saved_lr)

    def test_compact_resume_keeps_network(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            ck = self.train(out, "--envs", "2", "--network", "compact")
            self.assertEqual(ck["model"]["actor.0.weight"].shape[0], 64)
            resumed = self.train(out, "--envs", "2", "--resume", str(out / "latest.pt"))
            self.assertEqual(resumed["network"], "compact")
            self.assert_optimizer_steps(resumed, 2)

    def test_final_short_minibatch_updates(self):
        with tempfile.TemporaryDirectory() as temp:
            ck = self.train(Path(temp), "--envs", "3", "--mb-size", "2")
            self.assert_optimizer_steps(ck, 2)

    def test_resume_preserves_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            ck = self.train(out, "--envs", "2")
            self.assertIn("best_rings", ck)
            ck["best_rings"] = 99.0
            torch.save(ck, out / "latest.pt")
            torch.save(ck, out / "best.pt")

            # Run a long-enough step count to complete at least one episode on resume,
            # verifying best.pt (best_rings=99.0) is NOT overwritten by a worse run.
            cmd = [sys.executable, "train.py", "--out", str(out), "--device", "cpu", "--no-compile",
                   "--physics", "massless", "--envs", "2", "--steps", "20", "--iters", "1",
                   "--epochs", "1", "--resume", str(out / "latest.pt")]
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            best_after = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(best_after["best_rings"], 99.0)

    def test_replay_runs_from_external_cwd(self):
        with tempfile.TemporaryDirectory() as temp:
            out_dir = Path(temp)
            self.train(out_dir, "--envs", "1")
            replay_out = out_dir / "nested" / "replay.json"
            with tempfile.TemporaryDirectory() as external_cwd:
                cmd = [sys.executable, str(ROOT / "replay.py"),
                       "--ckpt", str(out_dir / "latest.pt"),
                       "--birds", "1", "--seconds", "0.5", "--out", str(replay_out)]
                result = subprocess.run(cmd, cwd=external_cwd, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(replay_out.is_file())
            recording = json.loads(replay_out.read_text(encoding="utf-8"))
            self.assertEqual(len(recording["birds"][0]["frames"]), 25)


if __name__ == "__main__":
    unittest.main()
