"""Display-only native viewer worker, launched by replay_viewer.ReplayViewer.

Its MuJoCo import comes from an isolated UI runtime, never the training runtime.
State and key events travel over a private inherited socket. Do not mj_step here.
"""
import sys
from multiprocessing.connection import Connection
from queue import Empty, SimpleQueue

import mujoco


def install_robot_key_filter(callback):
    """Route control keys before native UI handling, without forking MuJoCo."""
    import ctypes
    import hashlib
    from pathlib import Path
    import subprocess
    import tempfile
    import glfw
    from replay_controls import robot_keycodes

    source = Path(__file__).with_name('native_key_filter.c')
    library = Path(glfw._glfw._name).resolve()
    digest = hashlib.sha256(source.read_bytes() + str(library).encode()).hexdigest()[:16]
    cache = source.parents[2] / '.cache/native-key-filter'
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f'{digest}.so'
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            output = Path(folder) / 'filter.so'
            subprocess.run(['gcc', '-shared', '-fPIC', '-O2', str(source),
                            '-Wl,--no-as-needed', str(library), '-o', str(output)], check=True)
            output.replace(target)
    proxy = ctypes.CDLL(str(target))
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int)
    key_callback = callback_type(callback)
    keys = robot_keycodes()
    key_array = (ctypes.c_int * len(keys))(*keys)
    proxy.wheelleg_configure_keys.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                             callback_type, ctypes.POINTER(ctypes.c_int), ctypes.c_size_t]
    proxy.wheelleg_configure_keys(
        glfw._glfw.glfwSetKeyCallback,
        glfw._glfw.glfwGetKey,
        glfw._glfw.glfwGetWindowAttrib,
        key_callback, key_array, len(keys),
    )
    proxy.wheelleg_poll_held_keys.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_size_t,
                                              ctypes.POINTER(ctypes.c_int)]
    proxy.wheelleg_poll_held_keys.restype = ctypes.c_int
    # viewer initializes its native dispatch table exactly once at import time.
    # Supply the forwarding library there, then restore Python GLFW bindings.
    original_library = glfw._glfw
    glfw._glfw = proxy
    try:
        import mujoco.viewer
    finally:
        glfw._glfw = original_library
    # Keep both the shared library and ctypes callback alive until viewer.close().
    return proxy, key_callback


def overlay_text_blocks(lines, limit=490):
    """Keep every row below MuJoCo's per-overlay character limit."""
    if not lines:return []
    if len("\n".join(lines))<=limit:return ["\n".join(lines)]
    # Primary body telemetry stays above; support/joints/torque below.
    sections=[lines[:5],lines[5:]]
    blocks=[]
    for index,section in enumerate(sections):
        rows=[]
        for i,line in enumerate(section):
            if index==0 and i==0:
                rows.append(' '.join(line.replace(' deg','').split())+' (deg)')
            else:rows.extend(part.strip() for part in line.split('   ') if part.strip())
        block=[]
        for row in rows:
            if block and len('\n'.join([*block,row]))>limit:
                blocks.append('\n'.join(block));block=[]
            block.append(row)
        if block:blocks.append('\n'.join(block))
    return blocks


def main():
    import ctypes
    import importlib
    import threading
    from replay_controls import GLFW_HELD_MAP
    from replay_viewer import ReplayTerrainVisibility

    connection = Connection(int(sys.argv[1]))
    viewer = None
    try:
        model = mujoco.MjModel.from_xml_path(sys.argv[2])
        data = mujoco.MjData(model)
        terrain_visibility = ReplayTerrainVisibility(model)
        keys = SimpleQueue()
        held_keys = set()
        held_lock = threading.Lock()
        hold_key_list = sorted(GLFW_HELD_MAP.keys())
        hold_key_arr = (ctypes.c_int * len(hold_key_list))(*hold_key_list)
        hold_out_arr = (ctypes.c_int * len(hold_key_list))()

        def on_key_event(keycode, action):
            code = int(keycode)
            if action == 1:  # GLFW_PRESS
                keys.put(code)
                with held_lock:
                    held_keys.add(code)
            elif action == 2:  # GLFW_REPEAT (recovers if PRESS was missed after focus/modifier change)
                with held_lock:
                    held_keys.add(code)
            elif action == 0:  # GLFW_RELEASE
                with held_lock:
                    held_keys.discard(code)

        key_filter = install_robot_key_filter(on_key_event) if sys.argv[3:] == ['--robot-keys'] else None
        importlib.import_module('mujoco.viewer')
        viewer = mujoco.viewer.launch_passive(
            model, data,
            show_left_ui=True, show_right_ui=True)
        with viewer.lock():
            terrain_visibility.update(viewer.opt)
        connection.send({'ready': True, 'mujoco_version': mujoco.__version__})
        previous_position = previous_camera = None
        while True:
            packet = connection.recv()
            if packet is None:
                break
            if not viewer.is_running():
                connection.send({'running': False})
                break
            with viewer.lock():
                if 'hfield_data' in packet:
                    model.hfield_data[:] = packet['hfield_data']
                    terrain_visibility.update(viewer.opt)
                for name in ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat'):
                    getattr(data, name)[:] = packet[name]
                data.time = packet['time']
                mujoco.mj_forward(model, data)
                position = packet['position']
                if position is not None:
                    if previous_position is None:
                        viewer.cam.lookat[:] = position
                    else:
                        viewer.cam.lookat[:] += position - previous_position
                    previous_position = position.copy()
                # Apply programmatic camera settings only when changed, so
                # mouse orbit/zoom remain entirely under native viewer control.
                camera = packet['camera']
                if camera != previous_camera:
                    for name, value in camera.items():
                        setattr(viewer.cam, name, value)
                    previous_camera = camera.copy()
            if 'hfield_data' in packet:
                for asset_id in range(model.nhfield):
                    viewer.update_hfield(asset_id)
            # set_texts owns screen-space placement on every native redraw.
            # Use short rows so the telemetry fits between both sidebars.
            lines = packet['hud']
            if lines:
                blocks=overlay_text_blocks(lines)
                positions=(mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                           mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                           mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT)
                viewer.set_texts([(mujoco.mjtFont.mjFONT_NORMAL,position,block,'')
                                  for position,block in zip(positions,blocks)])
            viewer.sync()
            pending = []
            while True:
                try:
                    pending.append(keys.get_nowait())
                except Empty:
                    break
            if key_filter is not None:
                n_polled = key_filter[0].wheelleg_poll_held_keys(hold_key_arr, len(hold_key_list), hold_out_arr)
                if n_polled >= 0:
                    current_held = [int(hold_out_arr[i]) for i in range(n_polled)]
                    with held_lock:
                        held_keys.clear()
                        held_keys.update(current_held)
                else:
                    with held_lock:
                        current_held = sorted(held_keys)
            else:
                current_held = []
            connection.send({'running': viewer.is_running(), 'keys': pending,
                             'held_keys': current_held,
                             'visual_state': {
                                 'flags': viewer.opt.flags.tolist(),
                                 'geomgroup': viewer.opt.geomgroup.tolist(),
                                 'frame': int(viewer.opt.frame),
                                 'label': int(viewer.opt.label),
                                 'render_flags': viewer.user_scn.flags.tolist()},
                             'xfrc_applied': data.xfrc_applied.copy()})
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception as error:
        try:
            connection.send({'error': f'Native UI: {error}'})
        except OSError:
            pass
    finally:
        if viewer is not None:
            viewer.close()
        connection.close()


if __name__ == '__main__':
    main()
