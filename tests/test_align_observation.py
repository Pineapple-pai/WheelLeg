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
    board_a_observations,
    bind_checkpoint,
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
        np.testing.assert_allclose(blocks["base_lin_vel"][:, 0], 0.6)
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

    @staticmethod
    def board_columns():
        # 100 Hz input, with the same raw wire layout as real_pc_bridge.
        n = 21
        columns = {name: np.zeros(n) for name in (
            "host_monotonic", "seq", "status", "quat_x", "quat_y", "quat_z", "quat_w",
            "gyro_x", "gyro_y", "gyro_z", "base_vx", "wheel_left", "wheel_right",
            *[f"q{i}" for i in range(4)], *[f"qd{i}" for i in range(4)])}
        columns["host_monotonic"] = 10. + np.arange(n)*.01
        columns["seq"] = (65530 + np.arange(n)) % 65536
        columns["status"][:] = 0x8F
        columns["quat_w"][:] = 1.
        columns["gyro_y"][:] = .4
        columns["base_vx"][:] = .2
        return columns

    def test_board_actor_scaling_matches_training_encoder(self):
        from uz05.observations import ObservationEncoder
        from uz05.spec import ObservationNoise, OBS_BLOCKS
        # Use the actual shared encoder with noise disabled for the reference.
        columns = self.board_columns()
        result = board_a_observations(columns)
        self.assertEqual(result["obs"].shape[1], 38)
        np.testing.assert_allclose(result["obs"][:, :3], np.tile([0, 0, -1.], (len(result["obs"]), 1)))
        np.testing.assert_allclose(result["obs"][:, 3:6], np.tile([0, -.1, 0], (len(result["obs"]), 1)))
        np.testing.assert_allclose(result["obs"][:, 6:8], np.tile([0, 1], (len(result["obs"]), 1)))
        np.testing.assert_allclose(result["obs"][:, 8], .4)
        self.assertTrue(np.isnan(result["obs"][:, 9:]).all())
        self.assertFalse(result["ready"].any())
        np.testing.assert_array_equal(result["segment_id"], 0)
        # Missing values are filled only in this synthetic encoder reference;
        # exported hardware observations keep NaN and valid=False.
        values = {name: np.zeros(width) for name, width in OBS_BLOCKS}
        cursor = 0
        for name, width in ACTOR_OBS_BLOCKS:
            values[name] = np.nan_to_num(result["raw"][0, cursor:cursor+width])
            cursor += width
        encoder = ObservationEncoder(ObservationNoise(), 100.)
        encoder.noise = {name: 0. for name in encoder.noise}
        encoded, _, _ = encoder.encode(values, np.random.default_rng(0))
        np.testing.assert_array_equal(result["obs"][0, :9], encoded[:9])

    def test_board_causal_hold_stale_offline_and_heading_sign(self):
        columns = self.board_columns()
        # Wire yaw equals corrected yaw. No negation of env yaw-reference error.
        angle = np.linspace(0., .2, 21)
        columns["quat_z"] = np.sin(angle/2)
        columns["quat_w"] = np.cos(angle/2)
        columns["seq"][10:] += 1  # discontinuity resets the diagnostic heading anchor
        columns["status"][15] = 0x80
        result = board_a_observations(columns, dt=.008)
        self.assertTrue(np.all(columns["host_monotonic"][result["source_index"]]-10. <= result["t_s"]+1e-12))
        first_held = result["source_index"] == 0
        np.testing.assert_allclose(result["raw"][first_held, 6], 0.)
        self.assertGreater(result["raw"][3, 6], 0.)
        reset = result["source_index"] == 10
        np.testing.assert_allclose(result["raw"][reset, 6], 0.)
        offline = result["source_index"] == 15
        self.assertFalse(result["valid"][offline].any())
        columns["host_monotonic"][10:] += .10
        result = board_a_observations(columns)
        stale = result["arrival_age_s"] > .03
        self.assertTrue(stale.any())
        self.assertFalse(result["valid"][stale].any())
        for dt in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                board_a_observations(columns, dt=dt)

    def test_checkpoint_binding_preserves_missing_and_rejects_normalization(self):
        import json, pickle, zipfile
        from types import SimpleNamespace
        from align_observation import OBS_SCALE
        result = board_a_observations(self.board_columns())
        layout, cursor = [], 0
        for name, width in ACTOR_OBS_BLOCKS:
            layout.append(dict(name=name, start=cursor, stop=cursor+width,
                               scale=OBS_SCALE[name], provenance="diagnostic"))
            cursor += width
        metadata = dict(layout=layout, dt=.008, clip=100.)
        contract = dict(actor_blocks=[dict(name=n, width=w, scale=OBS_SCALE[n]) for n,w in ACTOR_OBS_BLOCKS]
                        + [dict(name="coordination_reference", width=6, scale=1.)],
                        actor_observation_shape=44, observation_shape=100,
                        contract_version="test", stage="test", observation_reference="test", stage_config={},
                        actuator_config={"control_dt_s":.008},
                        environment_config={"observation_noise":{"clip_observations":100.}})
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)/"checkpoint"
            Path(str(prefix)+"_contract.json").write_text(json.dumps(contract))
            with zipfile.ZipFile(str(prefix)+".zip", "w") as z:
                z.writestr("data", json.dumps({"observation_space":{"_shape":[100]}}))
            file = Path(str(prefix)+"_vecnormalize.pkl")
            file.write_bytes(pickle.dumps(SimpleNamespace(norm_obs=False, norm_reward=True)))
            bind_checkpoint(result, metadata, prefix)
            self.assertEqual(result["obs"].shape[1],44)
            self.assertTrue(np.isnan(result["obs"][:,38:]).all())
            self.assertFalse(result["ready"].any())
            self.assertFalse(metadata["vecnormalize"]["norm_obs"])
            file.write_bytes(pickle.dumps(SimpleNamespace(norm_obs=True)))
            with self.assertRaises(ValueError):
                bind_checkpoint(result, metadata, prefix)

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
