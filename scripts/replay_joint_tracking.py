#!/usr/bin/env python3
"""MuJoCo native viewer or MP4 replay for the joint tracking PPO policy."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
MESHES = ROOT / 'models/uz05_20261104/meshes/stl'
CASES = {
    'stand': (0.0, 0.0, 0.27),
    'forward': (0.3, 0.0, 0.27),
    'reverse': (-0.3, 0.0, 0.27),
    'yaw': (0.0, 1.0, 0.27),
    'yaw_right': (0.0, -1.0, 0.27),
    'mixed_left': (0.3, 1.0, 0.27),
    'mixed': (0.3, -1.0, 0.27),
    'height': (0.0, 0.0, 0.245),
}


def apply_initial_contact_pose(env, mujoco, np) -> dict[str, float]:
    """Set a low, closed-chain, wheel-supported standing start for replay."""
    # Solved against models/uz05_20261107_radius060/uz05_rl.xml: this crouch
    # keeps the chassis clear of the floor while both wheels touch. Project the
    # passive hinges after editing active joints to keep the four-bars closed.
    data = env.sim.data
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[env.sim.hip_qpos_adr] = [0.90179863, 0.83210764,
                                       -0.83207005, -0.89471259]
    data.qpos[env.sim.reset_projector.qpos] = env.sim.reset_projector.reference
    data.qpos[2] = 0.0
    data.qvel[:] = 0.0
    env.sim.reset_projector.project(data)

    ground_id = mujoco.mj_name2id(env.sim.model, mujoco.mjtObj.mjOBJ_GEOM, 'ground')
    if ground_id < 0:
        raise RuntimeError('initial-contact requires the model ground geom')
    wheel_distances = np.array([
        mujoco.mj_geomDistance(env.sim.model, data, geom_id, ground_id, 1.0,
                               np.zeros(6, dtype=np.float64))
        for geom_id in env.sim.wheel_geoms
    ])
    # Vertical translation changes both wheel-plane distances equally.
    data.qpos[2] = -float(wheel_distances.mean())
    env.sim.forward()
    wheel_distances = np.array([
        mujoco.mj_geomDistance(env.sim.model, data, geom_id, ground_id, 1.0,
                               np.zeros(6, dtype=np.float64))
        for geom_id in env.sim.wheel_geoms
    ])
    collidable = [i for i in range(1, env.sim.model.ngeom)
                  if env.sim.model.geom_contype[i] or env.sim.model.geom_conaffinity[i]]
    ground_distances = np.array([
        mujoco.mj_geomDistance(env.sim.model, data, geom_id, ground_id, 1.0,
                               np.zeros(6, dtype=np.float64))
        for geom_id in collidable
    ])
    closure_error = float(env.sim.reset_projector.errors(data).max())
    penetration = max([0.0] + [-float(c.dist) for c in data.contact])
    body_clearance = min(mujoco.mj_geomDistance(
        env.sim.model, data, geom_id, ground_id, 1.0, np.zeros(6, dtype=np.float64)
    ) for geom_id in env.sim.body_geoms)
    if (closure_error > 1e-8 or np.max(np.abs(wheel_distances)) > 1e-5
            or float(ground_distances.min()) < -1e-5 or body_clearance < 0.05
            or penetration > 1e-5):
        raise RuntimeError(
            'invalid initial-contact pose: '
            f'closure={closure_error:.3g}m wheels={wheel_distances}m '
            f'body_clearance={body_clearance:.4g}m penetration={penetration:.3g}m'
        )

    # Prime temporal estimates from the moved state, avoiding a teleport transient.
    if env._estimator is not None:
        env._estimator.reset()
    env.prev_leg_lengths = env.sim.leg_lengths()
    support = env.sim.wheel_stance()
    env._previous_leg_drop = np.array([
        support['leg_drop_left_m'], support['leg_drop_right_m']
    ])
    env._dof_vel_hist.clear()
    env._dof_vel_hist.append(np.concatenate([
        env.sim.joint_velocities(), env.sim.wheel_velocities()
    ]))
    env.set_command_target([0.0, 0.0, 0.0, 0.27, 0.0])
    env.command[:] = [0.0, 0.0, 0.0, 0.27, 0.0]
    env.command_steps_left = env.stage.episode_steps + 1
    return {'base_z_m': float(data.qpos[2]), 'closure_error_m': closure_error,
            'wheel_clearance_m': wheel_distances.tolist(),
            'body_clearance_m': float(body_clearance),
            'max_penetration_m': float(penetration)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                    default=ROOT / 'checkpoints/p3_precision_stratified/checkpoint')
    parser.add_argument('--case', choices=(*CASES, 'suite', 'random'), default='suite')
    parser.add_argument('--terrain-layout', choices=('auto', 'all', 'segmented', 'random', 'flat'), default='auto',
                    help='地形回放排布：auto（默认随阶段）、all（全地形展示图：平地+粗糙+波浪+搓板+侧坡+减速带+纵坡+20cm×6上下台阶桥）、segmented（分段复杂地形）、random（每次重置随机切换）、flat（纯平地）')
    parser.add_argument('--nominal', action='store_true', help='disable domain randomization and scheduled pushes')
    parser.add_argument('--moving-starts', action='store_true', help='启用训练中的运动初态分布；默认从近静止状态回放')
    parser.add_argument('--seed', type=int, default=20000)
    parser.add_argument('--noise-scale', type=float, default=1.0,
                    help='观测噪声缩放，默认 1.0 与训练一致；0 关闭噪声，只看策略本身的动作')
    parser.add_argument('--duration', type=float, default=12.0)
    parser.add_argument('--speed', type=float, default=.3, help='initial translation speed magnitude (m/s)')
    parser.add_argument('--reference-accel', type=float, default=None,
                    help='explicit replay-only vx reference acceleration override (m/s²); default uses checkpoint stage')
    parser.add_argument('--keyboard-vx-accel', type=float, default=None,
                        help='W/S held-key target acceleration (m/s²; default 0.8)')
    parser.add_argument('--yaw-rate', type=float, default=None, help='initial turning speed magnitude (rad/s); defaults to this model\'s supported limit up to 1 rad/s')
    parser.add_argument('--height', type=float, default=None, help='held base height above ground (m)')
    parser.add_argument('--initial-contact', action='store_true',
                    help='从闭链一致的低姿态、双轮触地开始，策略执行零速度站立')
    parser.add_argument('--body-ground-start', action='store_true',
                    help='强制从机身底部与双轮同时接地开始（支持贴地起身的模型默认已启用）')
    parser.add_argument('--upright-start', action='store_true',
                    help='禁用贴地起身默认起步，改为直立起步')
    parser.add_argument('--support-hold-s', type=float, default=None,
                    help='贴地/低姿重置后落地等待若干秒再切入 PPO 贴地起身（支持贴地起身的模型默认 1.0 s）')
    parser.add_argument('--video', type=Path, help='Render to MP4 instead of opening the native viewer')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--mesh-dir', type=Path, default=MESHES)
    parser.add_argument('--no-mesh', action='store_true', help='Use collision geometry if visual meshes are unavailable')
    parser.add_argument('--hud-detail',action='store_true',help='Show full diagnostic telemetry instead of the compact HUD')
    parser.add_argument('--keyboard', action='store_true', help='WASD/数字键交互控制；切换模式不重置机器人')
    parser.add_argument('--once', action='store_true', help='Exit after one pass through the selected cases')
    args = parser.parse_args()
    if args.keyboard_vx_accel is not None and (
            not math.isfinite(args.keyboard_vx_accel) or args.keyboard_vx_accel <= 0):
        parser.error('--keyboard-vx-accel must be finite and positive')
    if args.duration < 0.008 or args.fps < 1 or args.fps > 125:
        parser.error('duration must be >= 0.008 seconds and fps must be in [1,125]')
    if args.keyboard and args.video:
        parser.error('--keyboard requires the native viewer; omit --video')
    if args.initial_contact and args.case != 'stand':
        parser.error('--initial-contact requires --case stand')
    if args.body_ground_start and (args.initial_contact or args.upright_start):
        parser.error('--body-ground-start excludes --initial-contact and --upright-start')
    if args.upright_start and args.initial_contact:
        parser.error('--upright-start excludes --initial-contact')
    if args.video:
        os.environ['MUJOCO_GL'] = 'egl'
        os.environ['PYOPENGL_PLATFORM'] = 'egl'
    os.environ['UZ05_VISUAL'] = '0' if args.no_mesh else '1'
    os.environ['UZ05_MESH_DIR'] = str(args.mesh_dir.expanduser())
    os.environ['UZ05_REPLAY_SCENE'] = 'checker'

    import mujoco
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from train_uz05 import require_compatible_contract
    from uz05.env import UZ05Env
    from uz05.spec import EnvParams, STAGE_BY_NAME, env_params_for_stage
    from uz05.replay_viewer import ReplayTerrainVisibility, ReplayViewer, telemetry_lines

    checkpoint = args.checkpoint.expanduser().resolve().with_suffix('')
    contract = json.loads(Path(f'{checkpoint}_contract.json').read_text())
    stage = contract['stage']
    contract_wheel_eff = contract.get('actuator_config', {}).get('wheel', {}).get('efficiency')
    wheel_torque_model = 'B_rated' if contract_wheel_eff == 1.0 else 'A_legacy'
    require_compatible_contract(checkpoint, stage, wheel_torque_model=wheel_torque_model)
    params = env_params_for_stage(stage)
    if contract_wheel_eff is not None:
        params.wheel.efficiency = float(contract_wheel_eff)
    params.domain_randomization.enabled = contract['domain_randomization'] and not args.nominal
    contract_delay = (contract.get('environment_config', {})
                      .get('domain_randomization', {})
                      .get('actuator_delay_steps'))
    if params.domain_randomization.enabled and contract_delay is not None:
        params.domain_randomization.actuator_delay_steps = tuple(int(v) for v in contract_delay)
        print(f'[回放延迟] 同步契约执行器延迟 actuator_delay_steps={params.domain_randomization.actuator_delay_steps}', flush=True)
    if args.nominal:
        params.robust.pushes_enabled = False
    if args.noise_scale != 1.0:
        params.estimation.noise_scale = (float(args.noise_scale), float(args.noise_scale))
    stage_spec = STAGE_BY_NAME[stage]
    if args.terrain_layout == 'auto':
        if stage_spec.terrain == 'all' and not args.nominal:
            terrain_layout = 'all'
        elif stage_spec.terrain == 'complex' and not args.nominal:
            terrain_layout = 'segmented'
        else:
            terrain_layout = 'random'
    else:
        terrain_layout = args.terrain_layout
    env = UZ05Env(stage, params=params, terrain_layout=terrain_layout)
    if terrain_layout in ('segmented', 'all'):
        env.sim.generate_segmented_complex_terrain(seed=args.seed)
        seg_desc = ' -> '.join(
            f'{name}({x0:+.1f}~{x1:+.1f}m)' for x0, x1, name in env.sim.terrain_segments
        )
        print(f'[全地形地图] 单窗口连续排布（R 重置不切换场景）：{seg_desc}', flush=True)
    standup_capable = env.stage.standup_contact_grace_s > 0.
    if args.body_ground_start and not standup_capable:
        parser.error('--body-ground-start requires a standup checkpoint')
    use_body_ground = (
        standup_capable and not args.upright_start and not args.initial_contact
    )
    if use_body_ground:
        default_hold = 1.0 if args.support_hold_s is None else float(args.support_hold_s)
        if not np.isfinite(default_hold) or default_hold < 0.:
            parser.error('--support-hold-s must be finite and nonnegative')
        env.stage = replace(
            env.stage,
            init_body_ground_probability=1.,
            reset_support_hold_s=default_hold,
        )
        print(f'[贴地起步] 每次开始/重置均先贴地落地并等待 {default_hold:.2f}s，再切入 PPO 贴地起身', flush=True)
    else:
        if env.stage.init_body_ground_probability > 0.:
            env.stage = replace(env.stage, init_body_ground_probability=0.)
        if args.support_hold_s is not None:
            if not np.isfinite(args.support_hold_s) or args.support_hold_s < 0.:
                parser.error('--support-hold-s must be finite and nonnegative')
            env.stage = replace(env.stage, reset_support_hold_s=float(args.support_hold_s))
    if env.stage.stair_descend_prob > 0. or (env.stage.terrain == 'stairs' and env.stage.zero_command_prob > 0.):
        # Replay resets always start at x=0 in front of the stairs.
        env.stage = replace(env.stage, stair_descend_prob=0., zero_command_prob=0.)
    if args.keyboard:
        # Interactive replay has no episode horizon or training stair timeouts.
        # Keep the training stage immutable; physical falls and R still reset.
        env.stage = replace(
            env.stage,
            episode_steps=float('inf'),
            stair_attempt_timeout_s=0.0,
            stair_approach_timeout_s=0.0,
        )
    if not args.moving_starts:
        env.stage = replace(env.stage, moving_start_probability=0.0)
    if args.yaw_rate is None:
        args.yaw_rate = min(1.0, max(abs(v) for v in env.stage.yaw_range))
    if args.reference_accel is not None:
        if not np.isfinite(args.reference_accel) or args.reference_accel<=0:
            parser.error('--reference-accel must be finite and positive')
        if env.stage.command_slew_rate_m_s2<=0:
            parser.error('--reference-accel requires a checkpoint trained with the shared smooth reference')
        print(f'[回放参考] vx变化率 {env.stage.command_slew_rate_m_s2:g} -> '
              f'{args.reference_accel:g} m/s²（仅回放配置，权重不变）',flush=True)
        env.stage = replace(env.stage,command_slew_rate_m_s2=args.reference_accel)
    speed_cases = {'forward', 'reverse', 'mixed_left', 'mixed', 'suite', 'random'}
    yaw_cases = {'yaw', 'yaw_right', 'mixed_left', 'mixed', 'suite', 'random'}
    if (args.keyboard or args.case in speed_cases) and (
            not np.isfinite(args.speed) or not 0 <= args.speed <= max(abs(v) for v in env.stage.vx_range)):
        parser.error('--speed is outside this model training range')
    if (args.keyboard or args.case in yaw_cases) and (
            not np.isfinite(args.yaw_rate) or not 0 <= args.yaw_rate <= max(abs(v) for v in env.stage.yaw_range)):
        parser.error('--yaw-rate is outside this model training range')
    if args.height is not None and (not np.isfinite(args.height) or not env.stage.base_height_range[0] <= args.height <= env.stage.base_height_range[1]):
        parser.error('--height is outside this model training range')
    case_commands = {key: ((args.speed if vx > 0 else -args.speed) if vx else 0,
                          (args.yaw_rate if yaw > 0 else -args.yaw_rate) if yaw else 0,
                          args.height if args.height is not None else h)
                     for key, (vx, yaw, h) in CASES.items()}
    if env.stage.transition_tracking and args.height is None:
        case_commands['height'] = (0, 0, env.stage.base_height_range[0])
    normalized = VecNormalize.load(f'{checkpoint}_vecnormalize.pkl', DummyVecEnv([lambda: env]))
    normalized.training = False
    normalized.norm_reward = False
    model = PPO.load(checkpoint, device='cpu')

    def publish_observation(*, reset_history=False):
        """Publish a manual command/state refresh without inventing time frames."""
        raw = env._obs(current_action=env.previous_action)
        if reset_history or env.stage.actor_history_frames <= 1:
            return env._pack_actor_history(raw, reset=reset_history)
        actor = np.asarray(raw[:env._actor_frame_dim], dtype=np.float32)
        if env._actor_history:
            # Command changes happen between physics steps. Replace the latest
            # frame so four-frame actors do not see repeated zero-time samples.
            env._actor_history[-1] = actor.copy()
        stacked = np.concatenate(tuple(env._actor_history))
        return np.concatenate((stacked, raw[env._actor_frame_dim:])).astype(
            np.float32, copy=False
        )

    cases = ['stand', 'forward', 'yaw', 'mixed', 'height'] if args.case == 'suite' else [args.case]
    viewer = renderer = writer = None
    summaries = []

    def apply_initial_contact() -> None:
        apply_initial_contact_pose(env, mujoco, np)
    from uz05.replay_controls import (KeyboardMailbox, KeyboardCommandState,
                                      KEYBOARD_HELP, held_state_from_glfw_keys)
    keyboard = KeyboardMailbox()
    if args.video:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont
        hud_font = ImageFont.truetype('DejaVuSansMono.ttf', 13)
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args.video), fps=args.fps, codec='libx264', macro_block_size=2)
        env.sim.model.vis.global_.offwidth = 800
        env.sim.model.vis.global_.offheight = 500
        terrain_visibility = ReplayTerrainVisibility(env.sim.model)
        scene_option = mujoco.MjvOption()
        rendered_hfield = None
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.distance, camera.azimuth, camera.elevation = 1.8, 100, -10
    else:
        viewer = ReplayViewer(env.sim.model, env.sim.data,
                              key_callback=keyboard.on_key if args.keyboard else None)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 100, -10

    def render_frame():
        nonlocal renderer, rendered_hfield
        model = env.sim.model
        if renderer is None or not np.array_equal(rendered_hfield, model.hfield_data):
            if renderer is not None:
                renderer.close()
            renderer = mujoco.Renderer(model, width=800, height=500)
            rendered_hfield = model.hfield_data.copy()
        camera.lookat[:] = [env.sim.base_pos[0], env.sim.base_pos[1], 0.28]
        terrain_visibility.update(scene_option)
        renderer.update_scene(env.sim.data, camera=camera, scene_option=scene_option)
        return Image.fromarray(renderer.render())

    def frame(case, info, reason):
        image = render_frame()
        draw = ImageDraw.Draw(image)
        lines = telemetry_lines(env, case, detailed=args.hud_detail)
        draw.rectangle((0, 0, 800, 10 + 20*len(lines)), fill=(15, 20, 26))
        for index, line in enumerate(lines):
            draw.text((8, 6 + index * 20), line, font=hud_font,
                      fill='white' if index == 0 else (140, 235, 220))
        return np.asarray(image)

    def make_support_hold_frame(case_name: str):
        from scipy.spatial.transform import Rotation
        next_hold_frame = 0
        hold_wall = [time.perf_counter()]

        def on_hold_frame(elapsed_s: float):
            nonlocal next_hold_frame
            q = env.sim.base_quat
            pitch_deg = float(Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler('xyz', degrees=True)[1])
            hud_lines = [
                f'mode={case_name}  HOLD={elapsed_s:.2f}s / {env.stage.reset_support_hold_s:.2f}s (pre-PPO)',
                f'z={env.sim.base_pos[2]:.3f}m  pitch={pitch_deg:+.1f}deg',
            ]
            if writer is not None and elapsed_s * args.fps >= next_hold_frame:
                image = render_frame()
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 800, 10 + 20 * len(hud_lines)), fill=(15, 20, 26))
                for index, line in enumerate(hud_lines):
                    draw.text((8, 6 + index * 20), line, font=hud_font,
                              fill='white' if index == 0 else (140, 235, 220))
                writer.append_data(np.asarray(image))
                next_hold_frame += 1
            if viewer is not None and viewer.is_running():
                if elapsed_s == 0.0 or elapsed_s * 125.0 >= next_hold_frame:
                    viewer.track([env.sim.base_pos[0], env.sim.base_pos[1], 0.28])
                    viewer.set_hud(hud_lines)
                    viewer.sync()
                    if elapsed_s == 0.0:
                        next_hold_frame = 1
                        hold_wall[0] = time.perf_counter()
                    else:
                        next_hold_frame += 1
                        target_dt = 1.0 / 125.0
                        time.sleep(max(0.0, target_dt - (time.perf_counter() - hold_wall[0])))
                        hold_wall[0] = time.perf_counter()

        return on_hold_frame

    def run_keyboard():
        mode = args.case if args.case in CASES or args.case == 'random' else 'stand'
        state = KeyboardCommandState(mode=mode, height=case_commands[mode][2] if mode in case_commands else .27,
                                     speed=args.speed, turn_speed=args.yaw_rate)
        # The refinement stage pins its height command; widen it a little so
        # Q/E can be inspected, and say so instead of silently doing nothing.
        height_range = tuple(float(v) for v in env.stage.base_height_range)
        if height_range[1] <= height_range[0]:
            height_range = (height_range[0] - .03, height_range[1] + .03)
            print(f'[键盘] 本阶段高度指令固定 {state.height:.3f} m，Q/E 超出训练域仅作观察',
                  flush=True)
        episode = 0

        def apply_command():
            if state.mode != 'random':
                env.set_command_target(state.command())
                env.command_steps_left = env.stage.episode_steps + 1
            return publish_observation(reset_history=env.steps == 0)

        print(KEYBOARD_HELP, flush=True)
        ramp_options = {}
        if args.keyboard_vx_accel is not None:
            ramp_options['vx_accel'] = args.keyboard_vx_accel
            print(f'[键盘] W/S 目标速度变化率 {args.keyboard_vx_accel:g} m/s²', flush=True)
        print('[键盘] 已启用原生 GLFW 按住加速：W/S 速度、A/D 转向、Q/E 高度、空格归零、1..7 固定档位、R 重置', flush=True)
        while viewer.is_running():
            obs, _ = env.reset(seed=args.seed + episode,
                               support_hold_frame=make_support_hold_frame(state.mode))
            if args.initial_contact:
                apply_initial_contact()
            obs = apply_command()
            held_prev = {}
            report_at = 0.0
            print(f'[键盘回放] mode={state.mode} vx_req={env.command_target[0]:+.2f} vx_ref={env.command[0]:+.2f} '
                  f'yaw={env.command[2]:+.2f} height={state.height:.3f}m episode={episode+1}', flush=True)
            while viewer.is_running():
                started = time.perf_counter()
                reset = False
                held = held_state_from_glfw_keys(viewer.held_keys())
                if held or held_prev:
                    state.ramp(params.control_dt, held, env.stage.vx_range,
                               env.stage.yaw_range, height_range, **ramp_options)
                    obs = apply_command()
                    if held != held_prev:
                        print(f'[键盘] mode={state.mode} vx_req={env.command_target[0]:+.2f} '
                              f'yaw={env.command_target[2]:+.2f} height={state.height:.3f} '
                              f'held={sorted(k for k in held if k != "zero")}', flush=True)
                    held_prev = held
                    if time.perf_counter() - report_at > .5:
                        report_at = time.perf_counter()
                        vx_actual = float(env.sim.body_frame(env.sim.base_lin_vel_world)[0])
                        print(f'[状态] vx_req={env.command_target[0]:+.2f} vx_ref={env.command[0]:+.2f} '
                              f'vx={vx_actual:+.2f} yaw_req={env.command_target[2]:+.2f} '
                              f'yaw_ref={env.command[2]:+.2f} height={env.command[3]:.3f} '
                              f'held={sorted(k for k in held if k != "zero")}', flush=True)
                for kind, value in keyboard.drain():
                    if kind == 'reset':
                        reset = True
                    elif kind in ('translation', 'turn'):
                        # W/A/S/D are handled continuously by GLFW press/release held_keys.
                        continue
                    else:
                        state.handle(kind, value, env.stage.vx_range, env.stage.yaw_range,
                                     height_range)
                        obs = apply_command()
                        print(f'[命令] mode={state.mode} vx_req={env.command_target[0]:+.2f} vx_ref={env.command[0]:+.2f} '
                              f'yaw={env.command[2]:+.2f} height={env.command[3]:.3f}', flush=True)
                if reset:
                    break
                action, _ = model.predict(normalized.normalize_obs(obs), deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                viewer.track([env.sim.base_pos[0], env.sim.base_pos[1], 0.28])
                viewer.set_hud(telemetry_lines(env, state.mode, detailed=args.hud_detail))
                viewer.sync()
                time.sleep(max(0, params.control_dt - (time.perf_counter() - started)))
                # Training also terminates on stance/drift/lateral boundaries. In
                # live replay these alone must not teleport an upright robot home,
                # nor freeze the command slew reference.
                fallen = bool({'tilt_limit', 'body_contact', 'height_limit'}
                              & set(info['termination_reason'].split(', ')))
                if (terminated or truncated) and not fallen and env.stage.command_slew_rate_m_s2 > 0:
                    env._slew_command()
                    obs = publish_observation()
                if fallen:
                    print(f'[回合结束] {info["termination_reason"]}', flush=True)
                    if args.once:
                        return
                    break
            episode += 1

    try:
        if args.keyboard:
            run_keyboard()
            return
        while True:
            for case in cases:
                obs, _ = env.reset(seed=args.seed,
                                   support_hold_frame=make_support_hold_frame(case))
                if case != 'random':
                    vx, yaw, height = case_commands[case]
                    env.set_command_target([vx, 0, yaw, height, 0])
                    env.command_steps_left = int(args.duration / params.control_dt) + 1
                if args.initial_contact:
                    apply_initial_contact()
                    obs = publish_observation(reset_history=True)
                elif case != 'random':
                    obs = publish_observation(reset_history=True)
                next_frame = 0
                reason = 'running'
                for step in range(min(env.stage.episode_steps, int(args.duration / params.control_dt))):
                    started = time.perf_counter()
                    if viewer is not None and not viewer.is_running():
                        return
                    # A held zero-speed height change, with no extra stabilizer.
                    if case == 'height' and step == int(4 / params.control_dt):
                        env.command[3] = env.command_target[3] = (env.stage.base_height_range[1] if env.stage.transition_tracking else .295)
                        obs = publish_observation()
                    action, _ = model.predict(normalized.normalize_obs(obs), deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    reason = info['termination_reason']
                    if writer is not None and step * params.control_dt * args.fps >= next_frame:
                        writer.append_data(frame(case, info, reason))
                        next_frame += 1
                    if viewer is not None:
                        viewer.track([env.sim.base_pos[0], env.sim.base_pos[1], 0.28])
                        viewer.set_hud(telemetry_lines(env, case, detailed=args.hud_detail))
                        viewer.sync()
                        time.sleep(max(0, params.control_dt - (time.perf_counter() - started)))
                    if terminated or truncated:
                        break
                summary = {'case': case, 'seed': args.seed, 'steps': env.steps, 'reason': reason}
                summaries.append(summary)
                print(json.dumps(summary), flush=True)
                if writer is not None:
                    last_frame = frame(case, info, reason)
                    for _ in range(args.fps):
                        writer.append_data(last_frame)
            if args.video or args.once:
                break
    finally:
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()
        if writer is not None:
            writer.close()
            args.video.with_suffix('.json').write_text(json.dumps(summaries, indent=2) + '\n')
        normalized.close()


if __name__ == '__main__':
    main()
