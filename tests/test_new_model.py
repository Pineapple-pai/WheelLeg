"""New asset integration: terrain, actuator caps and checkpoint separation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from uz05.model import UZ05Model, TerrainSpec
from uz05.spec import DEFAULT_MODEL_XML, MODEL_XML, REPO_ROOT, ORIGINAL_MODEL_XML, MESH_DIR, RobotParams
from train_uz05 import require_compatible_contract, write_contract


class NewModelTests(unittest.TestCase):
    def test_wheel_support_lift_is_vertical_change_at_fixed_joint_geometry(self):
        from scipy.spatial.transform import Rotation

        sim = UZ05Model(TerrainSpec(), visual=False)
        sim.reset(.4)
        sim.forward()
        level = sim.base_pos[2] - sim.data.site_xpos[sim.wheel_sites, 2].copy()
        np.testing.assert_allclose(sim.wheel_support_lift_from_tilt(), 0., atol=1e-12)
        quat = Rotation.from_euler('xyz', [4., -20., 45.], degrees=True).as_quat()
        sim.data.qpos[3:7] = quat[[3, 0, 1, 2]]
        sim.forward()
        tilted = sim.base_pos[2] - sim.data.site_xpos[sim.wheel_sites, 2]
        np.testing.assert_allclose(sim.wheel_support_lift_from_tilt(), tilted-level, atol=1e-12)

    def test_riser_contact_is_not_top_support_and_force_threshold_is_shared(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        sim=UZ05Model(TerrainSpec(kind='stairs',step_height=.03,num_steps=1),visual=False)
        contact=SimpleNamespace(geom1=sim.wheel_geoms[0],geom2=sim.step_geoms[0],
            pos=np.array([.8,0.,.03]),frame=np.eye(3).ravel())
        sim.data=SimpleNamespace(ncon=1,contact=[contact])
        magnitude=10.
        def force(model,data,index,out):out[:]=[magnitude,0,0,0,0,0]
        with patch('uz05.model.mujoco.mj_contactForce',side_effect=force):
            step,top,body=sim.stair_contact_state()
            self.assertEqual(step[0],1.);self.assertEqual(top[0],0.)
            self.assertEqual(sim.stair_contact_details()['stair_riser_normal_n'][0],10.)
            contact.frame=np.array([0,0,1,1,0,0,0,1,0],dtype=float)
            self.assertEqual(sim.stair_contact_state()[1][0],1.)
            self.assertEqual(sim.stair_contact_details()['stair_top_bearing_n'][0],10.)
            magnitude=.5
            self.assertEqual(sim.stair_contact_state()[1][0],0.)
            magnitude=10.;contact.geom1=sim.body_geoms[0]
            self.assertEqual(sim.stair_contact_state()[2],1.)
            self.assertEqual(sim.stair_contact_details()['stair_body_upward_normal_n'],10.)

    def test_local_terrain_height_matches_rays_and_finite_step_footprint(self):
        sim=UZ05Model(TerrainSpec(kind='stairs',step_height=.03,step_depth=.3,
                                 num_steps=1,start_x=.8),visual=False)
        mujoco.mj_forward(sim.model,sim.data)
        values=[]
        for x in (.8-1e-6,.8+1e-6,.95,1.3):
            sampled=sim.terrain_patch_height(np.array([x,0.,.3]),0.,.24)
            hits=[]
            for dx in np.linspace(-.12,.12,9):
                for dy in np.linspace(-.12,.12,9):
                    geomid=np.zeros(1,dtype=np.int32)
                    distance=mujoco.mj_ray(sim.model,sim.data,np.array([x+dx,dy,1.]),
                        np.array([0.,0.,-1.]),None,True,-1,geomid)
                    self.assertGreaterEqual(distance,0.)
                    hits.append(1.-distance)
            self.assertAlmostEqual(sampled,float(np.mean(hits)))
            values.append(sampled)
        self.assertLessEqual(values[1]-values[0],.03/9+1e-9)
        self.assertAlmostEqual(values[2],.03)
        self.assertEqual(values[3],0.)
        self.assertEqual(sim.terrain_patch_height(np.array([.95,3.,.3]),0.,.24),0.)

    def test_flat_and_stairs_replace_standalone_floor(self):
        for terrain in (TerrainSpec(), TerrainSpec(kind='stairs')):
            sim = UZ05Model(terrain, visual=False)
            m = sim.model
            self.assertEqual(np.sum(m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE), 1)
            self.assertEqual(m.geom('ground').friction[0], terrain.friction[0])
            self.assertEqual((m.nq, m.nv, m.nu, m.neq), (21, 20, 6, 4))
            self.assertEqual(m.opt.integrator, mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
            np.testing.assert_allclose(m.dof_armature[sim.wheel_dof_adr], .001)
            np.testing.assert_allclose(m.geom_size[sim.wheel_geoms, :2], [[.060, .0125]] * 2)
            self.assertAlmostEqual(sim.wheel_radius, RobotParams().wheel_radius)
            self.assertAlmostEqual(sim.wheel_radius, .060)
            self.assertTrue(np.all(m.geom_type[sim.wheel_geoms] == mujoco.mjtGeom.mjGEOM_CYLINDER))
            self.assertTrue(np.all(m.geom_contype[sim.wheel_geoms] != 0))
            np.testing.assert_allclose(m.actuator_ctrlrange[sim.wheel_actuator_ids,1]
                                       *m.actuator_gear[sim.wheel_actuator_ids,0], 3.69, atol=1e-8)

    def test_new_contract_cannot_silently_resume_legacy_model(self):
        self.assertEqual(MODEL_XML, DEFAULT_MODEL_XML.resolve())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'checkpoint'
            write_contract(checkpoint, 'joint_tracking_v16', 1)
            require_compatible_contract(checkpoint, 'joint_tracking_v16')
            path = Path(str(checkpoint)+'_contract.json')
            c = json.loads(path.read_text())
            self.assertEqual(c['model_xml_path'], str(MODEL_XML))
            import hashlib
            legacy_v16 = REPO_ROOT/'models/uz05_20261103_v16/uz05_rl.xml'
            for previous in (ORIGINAL_MODEL_XML, legacy_v16):
                c['model_xml_sha256'] = hashlib.sha256(previous.read_bytes()).hexdigest()
                path.write_text(json.dumps(c))
                # Wheel-map adaptation must not bypass either historical MJCF.
                with self.assertRaisesRegex(SystemExit, 'model_xml_sha256'):
                    require_compatible_contract(checkpoint, 'joint_tracking_v16', adapt_wheel_torque_model=True)

    def test_only_wheel_armature_radius_and_visual_scale_change(self):
        old=ET.parse(ORIGINAL_MODEL_XML).getroot()
        new=ET.parse(DEFAULT_MODEL_XML).getroot()
        new.find('compiler').set('meshdir',old.find('compiler').get('meshdir'))
        for side in ('left','right'):
            joint=old.find(f".//joint[@name='{side}_J_link6_wheel']")
            self.assertEqual(joint.get('armature'),'0.01')
            joint.set('armature','0.001')
            old.find(f".//geom[@name='{side}_wheel_collision']").set('size', '0.060 0.0125')
            old.find(f"asset/mesh[@name='{side}_right_wheel']").set('scale', '0.001 0.001 0.001')
        self.assertEqual(ET.tostring(old),ET.tostring(new))
        for mesh in new.findall('asset/mesh'):
            if mesh.get('file'):self.assertTrue((MESH_DIR/mesh.get('file')).is_file())


if __name__ == '__main__':
    unittest.main()
