"""实车日志 → 38 维 actor 观测：维度、重采样与 provenance 必须一致。"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from align_observation import (
    ACTOR_OBS_BLOCKS,
    assemble,
    build_actor_blocks,
    load_hardware_csv,
    resample_to_control,
)

FIELDS = [
    "host_time_s",
    "t_ms",
    "pitch_rate",
    "roll_rate",
    "yaw_rate",
    "wheel_left_pos",
    "wheel_left_speed",
    "wheel_left_torque",
    "wheel_right_pos",
    "wheel_right_speed",
    "wheel_right_torque",
    "joint_left_ahead_pos",
    "joint_left_ahead_speed",
    "joint_left_ahead_torque",
    "joint_left_back_pos",
    "joint_left_back_speed",
    "joint_left_back_torque",
    "joint_right_ahead_pos",
    "joint_right_ahead_speed",
    "joint_right_ahead_torque",
    "joint_right_back_pos",
    "joint_right_back_speed",
    "joint_right_back_torque",
]


def _write_csv(path: Path, extra: list[str] | None = None) -> None:
    extra = extra or []
    t = np.arange(0.0, 2.0, 0.004)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS + extra)
        writer.writeheader()
        for index, seconds in enumerate(t):
            row = {
                "host_time_s": seconds,
                "t_ms": seconds * 1000.0 + 147000.0,
                "pitch_rate": 0.1 * np.sin(seconds),
                "roll_rate": 0.05 * np.cos(seconds),
                "yaw_rate": 0.2,
                "wheel_left_pos": 0.0,
                "wheel_left_speed": 10.0,
                "wheel_left_torque": 0.0,
                "wheel_right_pos": 0.0,
                "wheel_right_speed": 10.0,
                "wheel_right_torque": 0.0,
            }
            for prefix in (
                "joint_left_ahead",
                "joint_left_back",
                "joint_right_ahead",
                "joint_right_back",
            ):
                row[f"{prefix}_pos"] = 0.5
                row[f"{prefix}_speed"] = 0.0
                row[f"{prefix}_torque"] = 0.0
            for name in extra:
                row[name] = 1.0 if name.startswith("command") else 0.1
            writer.writerow(row)


class AlignObservationTests(unittest.TestCase):
    def test_actor_frame_is_38_wide(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            _write_csv(path)
            columns = load_hardware_csv(path)
            grid, resampled = resample_to_control(columns, 0.008)
            blocks, provenance = build_actor_blocks(0.008, resampled)
            obs = assemble(blocks)
        self.assertEqual(obs.shape[1], 38)
        self.assertEqual(obs.shape[0], grid.size)
        self.assertEqual({name for name, _ in ACTOR_OBS_BLOCKS}, set(blocks))
        self.assertEqual(provenance["wheel_joint_vel"], "measured")
        self.assertEqual(provenance["base_height_rel"], "missing")

    def test_command_columns_switch_provenance(self):
        extra = [
            "command_vx",
            "command_vy",
            "command_yaw_rate",
            "command_height",
            "command_jump",
            "previous_action_0",
            "previous_action_1",
            "previous_action_2",
            "previous_action_3",
            "previous_action_4",
            "previous_action_5",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            _write_csv(path, extra)
            columns = load_hardware_csv(path)
            _, resampled = resample_to_control(columns, 0.008)
            blocks, provenance = build_actor_blocks(0.008, resampled)
        self.assertEqual(provenance["command"], "measured")
        self.assertEqual(provenance["previous_action"], "measured")
        np.testing.assert_allclose(blocks["command"][:, 0], 1.0)
        np.testing.assert_allclose(blocks["previous_action"][:, 5], 0.1)

    def test_resample_uses_relative_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            _write_csv(path)
            columns = load_hardware_csv(path)
            grid, resampled = resample_to_control(columns, 0.008)
        self.assertAlmostEqual(grid[0], 0.0)
        np.testing.assert_allclose(resampled["wheel_left_speed"], 10.0)


if __name__ == "__main__":
    unittest.main()
