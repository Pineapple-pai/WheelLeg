"""Native MuJoCo replay with screen-space telemetry and unchanged physics."""

import numpy as np
from scipy.spatial.transform import Rotation


class ReplayTerrainVisibility:
    ground_group = 4
    hfield_group = 5

    def __init__(self, model):
        import mujoco

        self.model = model
        ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
        hfield = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'terrain_hfield')
        self.hfield_id = int(model.geom_dataid[hfield]) if ground >= 0 and hfield >= 0 else -1
        if self.hfield_id >= 0:
            model.geom_group[ground] = self.ground_group
            model.geom_group[hfield] = self.hfield_group

    def update(self, option):
        if self.hfield_id < 0:
            return
        model = self.model
        start = model.hfield_adr[self.hfield_id]
        size = model.hfield_nrow[self.hfield_id] * model.hfield_ncol[self.hfield_id]
        relief = bool(model.hfield_data[start:start + size].any())
        option.geomgroup[self.ground_group] = not relief
        option.geomgroup[self.hfield_group] = relief


def telemetry_lines(env, mode, *, detailed=False):
    """Compact monitoring by default; opt into full diagnostic telemetry."""
    if detailed:
        return _detailed_telemetry_lines(env, mode)
    sim=env.sim;q=sim.base_quat
    roll,pitch,_=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_euler('xyz',degrees=True)
    vx=float(sim.body_frame(sim.base_lin_vel_world)[0])
    yaw_rate=float(sim.body_frame(sim.base_ang_vel_world)[2])
    height=float(sim.base_pos[2]-sim.support_height(float(sim.base_pos[0]),float(sim.base_pos[1])))
    pitch_ref=0.
    if env.stage.simple_pitch_reference=='acceleration':
        pitch_ref=np.degrees(env._coordination_pitch_ref)
    elif env.stage.simple_pitch_reference=='support':
        pitch_ref=np.degrees(sim.support_posture()['support_com_lean_rad'])
    return [
        f'Actual / Target | {mode} | t={env.steps*env.params.control_dt:.1f}s',
        f'Pitch {pitch:+.1f}/{pitch_ref:+.1f} deg | Roll {roll:+.1f} deg',
        f'Vx {vx:+.3f}/{env.command[0]:+.3f} m/s | YawRate {yaw_rate:+.2f}/{env.command[2]:+.2f} rad/s',
        *([f'Vx requested {env.command_target[0]:+.3f} | reference slew {env.stage.command_slew_rate_m_s2:.2f} m/s2']
          if env.stage.command_slew_rate_m_s2>0 else []),
        *([f'Yaw requested {env.command_target[2]:+.3f} | reference slew {env.stage.yaw_slew_rate_rad_s2:.2f} rad/s2']
          if env.stage.yaw_slew_rate_rad_s2>0 else []),
        f'Height {height:.3f}/{env.command[3]:.3f} m',
        *([f'Terrain {sim.terrain_segment_label(float(sim.base_pos[0]))} | x={float(sim.base_pos[0]):+.2f}m']
          if sim.terrain.layout in ('segmented', 'all') else []),
    ]


def _detailed_telemetry_lines(env, mode):
    sim = env.sim
    q = sim.base_quat
    roll, pitch, yaw = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler('xyz', degrees=True)
    vx = float(sim.body_frame(sim.base_lin_vel_world)[0])
    yaw_rate = float(sim.body_frame(sim.base_ang_vel_world)[2])
    heading_status = (f'Heading error {np.degrees(env._heading_error()):+.2f} deg'
                      if abs(env.command[2]) <= .01 else 'Heading free during commanded turn')
    height = float(sim.base_pos[2] - sim.support_height(float(sim.base_pos[0]), float(sim.base_pos[1])))
    return [
        f'Pitch {pitch:+7.2f} deg   Yaw(abs) {yaw:+7.2f} deg   Roll {roll:+7.2f} deg',
        f'Vx actual {vx:+.3f} / target {env.command[0]:+.3f} m/s   '
        f'Yaw rate actual {yaw_rate:+.3f} / target {env.command[2]:+.3f} rad/s',
        f'{heading_status}   Yaw-rate error {yaw_rate-env.command[2]:+.3f} rad/s',
        f'Height actual {height:.3f} / target {env.command[3]:.3f} m',
        f'Height error {(height-env.command[3])*1000:+.1f} mm   '
        f'Mode {mode}   t={env.steps * env.params.control_dt:.2f}s',
        *([f'Terrain {sim.terrain_segment_label(float(sim.base_pos[0]))}   x={float(sim.base_pos[0]):+.2f}m   y={float(sim.base_pos[1]):+.2f}m']
          if sim.terrain.layout in ('segmented', 'all') else []),
    ]


class ReplayViewer:
    """Native UI in a display-only process; the caller retains its physics engine.

    MuJoCo 3.2 lacks screen overlays. The isolated UI runtime uses set_texts,
    which renders on the native render thread, including mouse-driven redraws.
    No simulation steps or policy inference run in that process.
    """
    def __init__(self, model, data, key_callback=None):
        import os
        import socket
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from multiprocessing.connection import Connection
        import mujoco

        root = Path(__file__).resolve().parents[2]
        # 3.5.0 releases the GIL while waiting for HUD/exit requests. Older
        # set_texts can deadlock against render-thread Python key callbacks.
        runtime = root / '.cache/mujoco-native-ui-3.5.0'
        if not (runtime / 'mujoco/viewer.py').is_file():
            raise RuntimeError(
                'Missing fixed native UI runtime. Run: conda run -n wheelleg-train python -m pip '
                'install --no-deps --target .cache/mujoco-native-ui-3.5.0 mujoco==3.5.0')
        self.model, self.data = model, data
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self._key_callback = key_callback
        self._held_keys = ()
        self._hud = []
        self._position = None
        self._last_hfield_data = None
        self._running = True
        self._temp = tempfile.TemporaryDirectory(prefix='wheelleg-native-ui-')
        xml = Path(self._temp.name) / 'scene.xml'
        mujoco.mj_saveLastXML(str(xml), model)
        parent_socket, child_socket = socket.socketpair()
        self._connection = Connection(parent_socket.detach())
        child_fd = child_socket.fileno()
        child_env = os.environ.copy()
        child_env['PYTHONPATH'] = str(runtime) + os.pathsep + child_env.get('PYTHONPATH', '')
        self._process = None
        try:
            self._process = subprocess.Popen(
                [sys.executable, str(Path(__file__).with_name('replay_native_ui.py')),
                 str(child_fd), str(xml), *(['--robot-keys'] if key_callback is not None else [])],
                pass_fds=(child_fd,), env=child_env)
        except BaseException:
            self._connection.close()
            self._temp.cleanup()
            raise
        finally:
            child_socket.close()
        try:
            if not self._connection.poll(60):
                raise RuntimeError('Native MuJoCo UI did not start within 60 seconds')
            response = self._connection.recv()
            if response.get('error'):
                raise RuntimeError(response['error'])
            self.ui_version = response.get('mujoco_version')
        except BaseException:
            self.close()
            raise

    def set_hud(self, lines):
        self._hud = list(lines)

    def track(self, position):
        self._position = np.asarray(position, dtype=float).copy()

    def is_running(self):
        return self._running and self._process.poll() is None

    def sync(self, force=False):
        if not self.is_running():
            return
        # Transfer render state only. Native perturbations return to the original
        # engine just as with launch_passive; the UI never advances physics.
        packet = {name: getattr(self.data, name).copy() for name in
                  ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat')}
        packet.update(time=self.data.time, hud=self._hud, position=self._position,
                      camera={name: float(getattr(self.cam, name)) for name in
                              ('distance', 'azimuth', 'elevation')})
        if self.model.nhfield and not np.array_equal(self.model.hfield_data, self._last_hfield_data):
            self._last_hfield_data = self.model.hfield_data.copy()
            packet['hfield_data'] = self._last_hfield_data
        try:
            self._connection.send(packet)
            if not self._connection.poll(10):
                raise RuntimeError('Native MuJoCo UI stopped responding')
            response = self._connection.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError):
            self._running = False
            return
        if response.get('error'):
            raise RuntimeError(response['error'])
        self._running = response['running']
        self._visual_state = response.get('visual_state')
        self._held_keys = tuple(response.get('held_keys', ()))
        for key in response.get('keys', ()):
            if self._key_callback is not None:
                self._key_callback(key)
        if 'xfrc_applied' in response:
            self.data.xfrc_applied[:] = response['xfrc_applied']

    def held_keys(self):
        return self._held_keys

    def close(self):
        import subprocess
        self._running = False
        try:
            if self._process is not None and self._process.poll() is None:
                try:
                    self._connection.send(None)
                    self._process.wait(timeout=3)
                except (OSError, EOFError, subprocess.TimeoutExpired):
                    self._process.terminate()
                    self._process.wait(timeout=3)
        finally:
            self._connection.close()
            self._temp.cleanup()
