"""Replay controls and isolated native screen overlay integration."""
import os
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from uz05.replay_controls import KeyboardMailbox, KeyboardCommandState
from uz05.replay_viewer import ReplayTerrainVisibility, ReplayViewer


def make_terrain_model():
    return mujoco.MjModel.from_xml_string(
        '<mujoco><asset><hfield name="terrain" nrow="3" ncol="3" size="2 2 .3 .05"/>'
        '</asset><worldbody><geom name="ground" type="plane" size="4 4 .1"/>'
        '<geom name="terrain_hfield" type="hfield" hfield="terrain"/>'
        '<body pos="0 0 .09"><freejoint/><geom type="sphere" size=".1" mass="1"/>'
        '</body></worldbody></mujoco>')


class ReplayTerrainTest(unittest.TestCase):
    def test_coplanar_terrain_is_hidden_only_in_render_scene(self):
        model = make_terrain_model()
        data = mujoco.MjData(model)
        visibility = ReplayTerrainVisibility(model)
        option, camera = mujoco.MjvOption(), mujoco.MjvCamera()
        scene = mujoco.MjvScene(model, maxgeom=100)
        ground_id = model.geom('ground').id
        hfield_id = model.geom('terrain_hfield').id
        for height, visible_id in ((0., ground_id), (.1, hfield_id), (0., ground_id)):
            model.hfield_data[4] = height
            mujoco.mj_forward(model, data)
            contacts = [(item.geom1, item.geom2, item.dist) for item in data.contact]
            visibility.update(option)
            mujoco.mjv_updateScene(model, data, option, None, camera,
                                    mujoco.mjtCatBit.mjCAT_ALL, scene)
            self.assertEqual({item.objid for item in scene.geoms[:scene.ngeom]}
                             & {ground_id, hfield_id}, {visible_id})
            mujoco.mj_forward(model, data)
            self.assertTrue(contacts)
            self.assertEqual([(item.geom1, item.geom2, item.dist) for item in data.contact], contacts)


class ReplayControlsTest(unittest.TestCase):
    def test_expanded_stage_keyboard_reaches_full_training_ranges(self):
        from uz05.spec import STAGE_BY_NAME
        stage=STAGE_BY_NAME['joint_tracking_phase_motion_expand200']
        bounds=(stage.vx_range,stage.yaw_range,stage.base_height_range)
        state=KeyboardCommandState(height=.27,speed=1.2,turn_speed=.5)
        state.handle('mode','forward',*bounds)
        for _ in range(30):state.handle('adjust',1,*bounds)
        self.assertEqual(state.command()[0],2.)
        state.handle('mode','yaw',*bounds)
        for _ in range(10):state.handle('adjust',1,*bounds)
        self.assertEqual(state.command()[2],1.)
        state.handle('translation',-1,*bounds);state.handle('turn',-1,*bounds)
        self.assertEqual(state.command()[:3],[-2.,0.,-1.])
        for _ in range(10):state.handle('height',.01,*bounds)
        self.assertEqual(state.command()[3],.30)
        for _ in range(20):state.handle('height',-.01,*bounds)
        self.assertEqual(state.command()[3],.24)

    def test_wasd_composes_both_axes_and_digits_restore_pure_modes(self):
        mailbox=KeyboardMailbox();state=KeyboardCommandState(height=.27,speed=1.2,turn_speed=.5)
        bounds=((-1.2,1.2),(-.5,.5),(.27,.27))
        for key,command in (('w',[1.2,0,0,.27,0]),('a',[1.2,0,.5,.27,0]),
                            ('D',[1.2,0,-.5,.27,0]),('s',[-1.2,0,-.5,.27,0]),
                            ('A',[-1.2,0,.5,.27,0]),('1',[1.2,0,0,.27,0]),
                            ('5',[0,0,.5,.27,0]),('7',[0,0,0,.27,0])):
            mailbox.on_key(ord(key));events=mailbox.drain();self.assertEqual(len(events),1)
            state.handle(*events[0],*bounds);self.assertEqual(state.command(),command)
        state.handle('translation',-1,*bounds);state.handle('turn',-1,*bounds)
        state.handle('adjust',1,*bounds)
        self.assertEqual(state.command(),[-1.2,0,-.5,.27,0])

    def test_stand_key_on_both_keyboards(self):
        mailbox = KeyboardMailbox()
        for key in (55, 327):  # top-row 7 and keypad 7
            mailbox.on_key(key)
            self.assertEqual(mailbox.drain(), [('mode', 'stand')])
        for key in (48, 320):
            mailbox.on_key(key)
            self.assertEqual(mailbox.drain(), [])

    def test_stand_preserves_height_and_adjusts_it(self):
        state = KeyboardCommandState(mode='reverse', height=.30, speed=2)
        bounds = ((-2, 2), (-1.5, 1.5), (.22, .32))
        state.handle('mode', 'stand', *bounds)
        self.assertEqual(state.command(), [0, 0, 0, .30, 0])
        state.handle('adjust', 1, *bounds)
        self.assertAlmostEqual(state.command()[3], .31)
        self.assertEqual(state.command()[:3], [0, 0, 0])


@unittest.skipUnless(os.environ.get('DISPLAY'), 'native viewer requires DISPLAY')
class NativeReplayTest(unittest.TestCase):
    def test_ui_round_trip_does_not_advance_physics(self):
        runtime = Path(__file__).resolve().parents[1] / '.cache/mujoco-native-ui-3.5.0'
        if not runtime.exists():
            self.skipTest('isolated UI runtime not installed')
        version = mujoco.__version__
        model = make_terrain_model()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        qpos, qvel, timestamp = data.qpos.copy(), data.qvel.copy(), data.time
        viewer = ReplayViewer(model, data)
        try:
            viewer.cam.distance = 2
            viewer.track([0, 0, 1])
            viewer.set_hud(['Pitch 0 deg   Yaw 0 deg   Roll 0 deg',
                            'Vx actual 0 / target 0   Yaw rate actual 0 / target 0',
                            'Height actual 1 / target 1   Mode stand'])
            for _ in range(5):
                viewer.sync()
            self.assertEqual(viewer._visual_state['geomgroup'][4:6], [1, 0])
            model.hfield_data[4] = .1
            viewer.sync()
            self.assertEqual(viewer._visual_state['geomgroup'][4:6], [0, 1])
            model.hfield_data[4] = 0.
            viewer.sync()
            self.assertEqual(viewer._visual_state['geomgroup'][4:6], [1, 0])
            self.assertTrue(viewer.is_running())
            self.assertEqual(viewer.ui_version, "3.5.0")
            np.testing.assert_array_equal(data.qpos, qpos)
            np.testing.assert_array_equal(data.qvel, qvel)
            self.assertEqual(data.time, timestamp)
            self.assertEqual(mujoco.__version__, version)
        finally:
            viewer.close()
        self.assertEqual(viewer._process.returncode, 0)

    def test_keyboard_during_frequent_overlay_updates(self):
        import shutil
        import time
        from concurrent.futures import ThreadPoolExecutor
        if not all(shutil.which(cmd) for cmd in ('xwininfo','xprop')):
            self.skipTest('X11 keyboard injection tools unavailable')
        from native_replay_keys import send_test_keys
        model=mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body pos="0 0 1"><freejoint/>'
            '<geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        qpos,qvel,timestamp=data.qpos.copy(),data.qvel.copy(),data.time
        received=[];viewer=ReplayViewer(model,data,key_callback=received.append)
        try:
            self.assertEqual(viewer.ui_version,'3.5.0')
            viewer.sync();visual_state=viewer._visual_state
            # Check each press separately: an even number of native toggles can
            # cancel out and conceal the shortcut collision reported by users.
            for key,code in (('w',87),('a',65),('s',83),('d',68),
                             ('1',49),('2',50),('3',51),('4',52),('5',53),('6',54),
                             ('7',55),('r',82),('minus',45),('equal',61)):
                before=len(received)
                send_test_keys(viewer._process.pid,[key])
                deadline=time.monotonic()+2
                while code not in received[before:] and time.monotonic()<deadline:
                    viewer.sync();time.sleep(.01)
                self.assertIn(code,received[before:],key)
                self.assertEqual(viewer._visual_state,visual_state,key)
            send_test_keys(viewer._process.pid,['F6'])
            deadline=time.monotonic()+2
            while viewer._visual_state['frame']==visual_state['frame'] and time.monotonic()<deadline:
                viewer.sync();time.sleep(.01)
            self.assertNotEqual(viewer._visual_state['frame'],visual_state['frame'])
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending=pool.submit(send_test_keys,viewer._process.pid,['1','2','5','7','w','a','s','d','r']*4)
                # Deliberately faster than rendering, leaving a pending HUD update
                # while the render thread enters a Python key callback.
                for frame in range(100):
                    viewer.set_hud([f'Keyboard regression frame {frame}',
                        'Vx actual 0 / target 0 | joint actual 0 / target 0'])
                    viewer.sync()
                pending.result(timeout=5)
            for _ in range(5):viewer.sync()
            for key in (49,50,53,55,87,65,83,68,82):self.assertIn(key,received)
            self.assertTrue(viewer.is_running())
            np.testing.assert_array_equal(data.qpos,qpos)
            np.testing.assert_array_equal(data.qvel,qvel)
            self.assertEqual(data.time,timestamp)
        finally:viewer.close()
        self.assertEqual(viewer._process.returncode,0)


if __name__ == '__main__':
    unittest.main()
