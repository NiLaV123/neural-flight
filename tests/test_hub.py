import math
import tempfile
import unittest
from pathlib import Path

import jobs as hub


class HubTest(unittest.TestCase):
    def test_parse_log_supports_legacy_power_and_energy(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "train.log"
            log.write_text(
                "\n".join([
                    "it     0 | sps   100000 | ep_ret   12.34 | ep_len    200 | rings/ep  1.50 | max   4 | ring_r 4.00 | std 0.500 | lr 3.0e-04",
                    "it    10 | sps   120000 | ep_ret   25.00 | ep_len    300 | rings/ep  2.50 | max   6 | ring_r 3.80 | std 0.450 | lr 2.0e-04 | power   14.20",
                    "it    20 | sps   140000 | ep_ret   45.00 | ep_len    400 | rings/ep  4.50 | max   9 | ring_r 3.60 | std 0.400 | lr 1.5e-04 | power   12.34 W | energy 0.87 | wall 42.5s",
                ]),
                encoding="utf-8",
            )
            pts = hub.parse_log(log)
            self.assertEqual(len(pts), 3)
            self.assertIsNone(pts[0]["power"])
            self.assertIsNone(pts[0]["energy"])
            self.assertAlmostEqual(pts[1]["power"], 14.20)
            self.assertIsNone(pts[1]["energy"])
            self.assertAlmostEqual(pts[2]["power"], 12.34)
            self.assertAlmostEqual(pts[2]["energy"], 0.87)
            self.assertAlmostEqual(pts[2]["wall"], 42.5)
            self.assertGreater(pts[0]["wall"], 0.0)

    def test_safe_ckpt_rejects_outside_paths_and_non_pt(self):
        with self.assertRaises(ValueError):
            hub.safe_ckpt("../outside.pt")
        with self.assertRaises(ValueError):
            hub.safe_ckpt("README.md")

    def test_start_training_validation(self):
        with self.assertRaises(ValueError):
            hub.start_training({"run": ".hidden"})
        with self.assertRaises(ValueError):
            hub.start_training({"run": "bad/name"})
        with self.assertRaises(ValueError):
            hub.start_training({"run": "valid_name", "energy_cost": "-0.1", "physics": "wings-v2"})
        with self.assertRaises(ValueError):
            hub.start_training({"run": "valid_name", "energy_cost": str(math.nan), "physics": "wings-v2"})
        with self.assertRaises(ValueError):
            hub.start_training({"run": "valid_name", "snapshots": "10, -5"})
        with self.assertRaises(ValueError):
            hub.start_training({"run": "valid_name", "device": "tpu"})
        with self.assertRaises(ValueError):
            hub.start_evolution({"run": "valid_evo", "objective": "unknown"})


if __name__ == "__main__":
    unittest.main()
