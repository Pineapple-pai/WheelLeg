import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure_actuator_delay import fit_sine, fit_step, crossing_time


class ActuatorDelayTests(unittest.TestCase):
    def _step(self, delay=0.008, tau=0.040):
        t = np.arange(0.0, 2.0, 0.001)
        u = np.where(t >= 1.0, 3.0, 0.0)
        y = np.where(t >= 1.0 + delay, 3.0 * (1 - np.exp(-(t - 1.0 - delay) / tau)), 0.0)
        rng = np.random.default_rng(0)
        y = y + rng.normal(0, 0.02, t.size)
        return t, u, y

    def _sine(self, delay=0.010, tau=0.030, freq=2.0):
        t = np.arange(0.0, 3.0, 0.001)
        omega = 2 * np.pi * freq
        u = 0.5 * np.sin(omega * t)
        amp = 1 / np.sqrt(1 + (omega * tau) ** 2)
        phase = -omega * delay - np.arctan(omega * tau)
        y = 0.5 * amp * np.sin(omega * t + phase)
        rng = np.random.default_rng(1)
        y = y + rng.normal(0, 0.005, t.size)
        return t, u, y

    def test_step_fit_recovers_delay_and_tau(self):
        delay, tau = fit_step(*self._step(), 0.008)
        self.assertAlmostEqual(delay, 0.009, delta=0.003)
        self.assertAlmostEqual(tau, 0.040, delta=0.006)

    def test_sine_fit_recovers_delay_and_tau(self):
        delay, tau = fit_sine(*self._sine(), 2.0)
        self.assertAlmostEqual(delay, 0.010, delta=0.003)
        self.assertAlmostEqual(tau, 0.030, delta=0.006)

    def test_crossing_time_interpolates(self):
        t = np.array([0.0, 1.0, 2.0])
        values = np.array([0.0, 0.5, 2.0])
        self.assertAlmostEqual(crossing_time(t, values, 1.0), 1.3333333, places=5)


if __name__ == "__main__":
    unittest.main()
