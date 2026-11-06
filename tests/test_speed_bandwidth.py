"""Speed-bandwidth fitting must recover a synthetic first-order step."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure_speed_bandwidth import fit_tau
from record_speed_step import fit_file, parse_line, simulate


class SpeedBandwidthTests(unittest.TestCase):
    def test_fit_recovers_first_order_tau(self):
        t = np.arange(0.0, 4.0, 0.005)
        v = np.where(t < 1.0, 0.0, 1.0 - np.exp(-(t - 1.0) / 0.12)) * 0.5
        tau, rmse, v0, vf = fit_tau(t, v, 1.0)
        self.assertAlmostEqual(tau, 0.12, delta=0.01)
        self.assertAlmostEqual(v0, 0.0, delta=2e-3)
        self.assertAlmostEqual(vf, 0.5, delta=2e-3)
        self.assertLess(rmse, 5e-3)

    def test_noise_changes_estimate_only_slightly(self):
        rng = np.random.default_rng(7)
        t = np.arange(0.0, 4.0, 0.005)
        v = np.where(t < 1.0, 0.0, 1.0 - np.exp(-(t - 1.0) / 0.30)) * 0.5
        v = v + rng.normal(0.0, 0.003, v.size)
        tau, _, _, _ = fit_tau(t, v, 1.0)
        self.assertAlmostEqual(tau, 0.30, delta=0.02)

    def test_parse_line_accepts_csv_and_json(self):
        self.assertEqual(parse_line("1000,0.25,0.5"), (1.0, 0.25, 0.5))
        parsed = parse_line('{"t_ms": 500, "vx": 0.1}')
        self.assertEqual(parsed[:2], (0.5, 0.1))
        self.assertTrue(math.isnan(parsed[2]))
        self.assertIsNone(parse_line("header"))
        self.assertIsNone(parse_line(""))

    def test_simulated_capture_round_trips_through_fit(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "step.csv"
            self.assertEqual(simulate(path, tau=0.12), 1000)
            fit_file(path, None)  # 不抛异常即说明自动检测与拟合都成功


if __name__ == "__main__":
    unittest.main()
