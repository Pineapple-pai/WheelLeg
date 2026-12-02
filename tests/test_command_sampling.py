"""Sampling arms must preserve plant/reward/controller and reset semantics."""
from dataclasses import asdict
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_uz05 import make_env
from uz05.env import UZ05Env
from uz05.spec import precision_rewards_for_stage

class CommandSamplingTests(unittest.TestCase):
    def test_motion_refinement_preserves_plant_sampling_and_policy_contract(self):
        from dataclasses import replace
        from uz05.command_sampling import SamplingEnv
        from uz05.spec import MOTION_REFINE_STAGES, STAGE_BY_NAME, env_params_for_stage, actor_observation_dim
        from uz05.ppo import training_objective_contract
        from train_uz05 import actuator_contract, can_preserve_reward_statistics
        source='joint_tracking_phase_stance_repair120'
        source_params=env_params_for_stage(source)
        contract=dict(stage=source,precision_objective=asdict(
            precision_rewards_for_stage(STAGE_BY_NAME[source],source_params)))
        # speed160 changes the command envelope on purpose, so it is checked
        # separately instead of against the 1.2 m/s source stage.
        same_domain=[stage for stage in MOTION_REFINE_STAGES.values()
                     if STAGE_BY_NAME[stage].vx_range==STAGE_BY_NAME[source].vx_range]
        envs=[SamplingEnv(stage,command_sampling='phased_motion_noise120')
              for stage in (source,*same_domain)]
        for env in envs:self.addCleanup(env.close)
        for stage in same_domain:
            self.assertEqual(replace(STAGE_BY_NAME[stage],name=source),STAGE_BY_NAME[source])
            self.assertEqual(asdict(env_params_for_stage(stage)),asdict(source_params))
            self.assertEqual(actuator_contract(stage),actuator_contract(source))
            self.assertEqual(training_objective_contract(stage),training_objective_contract(source))
            self.assertEqual(actor_observation_dim(stage),44)
            self.assertFalse(can_preserve_reward_statistics(contract,stage))
        for seed in range(40):
            observations=[env.reset(seed=seed)[0] for env in envs]
            for env,obs in zip(envs[1:],observations[1:]):
                np.testing.assert_array_equal(obs,observations[0])
                self.assertEqual(env._switch_schedule,envs[0]._switch_schedule)
        for _ in range(8):
            transitions=[env.step(np.zeros(6)) for env in envs]
            for env,transition in zip(envs[1:],transitions[1:]):
                np.testing.assert_array_equal(transition[0],transitions[0][0])
                np.testing.assert_array_equal(env.sim.data.qpos,envs[0].sim.data.qpos)

    def test_speed160_refinement_uses_widened_envelope_and_rescaled_rewards(self):
        from uz05.command_sampling import MOTION_ARC_YAW, SamplingEnv, sampling_contract
        from uz05.spec import EnvParams, STAGE_BY_NAME, precision_rewards_for_stage
        stage='joint_tracking_phase_motion_refine_speed160'
        spec=STAGE_BY_NAME[stage]
        self.assertEqual(spec.vx_range,(-1.6,1.6))
        self.assertEqual(spec.yaw_range,(-.75,.75))
        # The refinement stages used to pin height, which is why the actor
        # ignored the height command; the 1.6 m/s stage opens it up.
        self.assertEqual(spec.base_height_range,(.24,.30))
        self.assertEqual(spec.command_slew_rate_m_s2,.8)
        contract=sampling_contract('phased_motion_noise160')
        self.assertEqual(contract['required_stages'][0],stage)
        self.assertEqual(contract['launch_magnitudes_m_s'],[.8,1.6])
        self.assertEqual(contract['mixed_yaw_magnitudes_rad_s'],MOTION_ARC_YAW['phased_motion_noise160'])
        rewards=precision_rewards_for_stage(spec,EnvParams())
        self.assertAlmostEqual(rewards.vx_scale_m_s,.27)
        self.assertAlmostEqual(rewards.yaw_rate_scale_rad_s,.18)
        self.assertAlmostEqual(rewards.arc_yaw_plateau_scale_rad_s,.045)
        self.assertAlmostEqual(rewards.arc_transition_window_s,4.)
        for name in ('joint_tracking_phase_motion_refine_plateau120',stage):
            self.assertNotEqual(name,'')
        env=SamplingEnv(stage,command_sampling='phased_motion_noise160')
        self.addCleanup(env.close)
        speeds=set();turns=set()
        for index in range(80):
            env.reset(seed=2000+index)
            for item in env._switch_schedule:
                speeds.add(round(abs(float(item[1])),3))
                if len(item)>2:
                    turns.add(round(abs(float(item[2])),3))
        # High-magnitude slots mix the 0.8 and 1.6 endpoints with a uniform
        # draw over that span, same shape as the 1.2 m/s sampler.
        self.assertTrue(all(v<=1.6+1e-6 for v in speeds))
        self.assertIn(1.6,speeds)
        self.assertTrue(all(t<=.75+1e-6 for t in turns))
        self.assertIn(.75,turns)

    def test_stance_repair_preserves_source_pipeline_and_uses_true_geometry(self):
        from dataclasses import replace
        from unittest.mock import patch
        from uz05.command_sampling import SamplingEnv
        from uz05.simple_rewards import tracking_terms
        from uz05.spec import STAGE_BY_NAME,env_params_for_stage,actor_observation_dim
        from uz05.ppo import training_objective_contract
        from train_uz05 import actuator_contract,can_preserve_reward_statistics
        old='joint_tracking_phase_motion_support120';new='joint_tracking_phase_stance_repair120'
        self.assertEqual(replace(STAGE_BY_NAME[new],name=old),STAGE_BY_NAME[old])
        self.assertEqual(asdict(env_params_for_stage(new)),asdict(env_params_for_stage(old)))
        self.assertEqual(actuator_contract(new),actuator_contract(old))
        self.assertEqual(training_objective_contract(new),training_objective_contract(old))
        self.assertEqual(actor_observation_dim(new),44)
        source=dict(stage=old,precision_objective=asdict(precision_rewards_for_stage(STAGE_BY_NAME[old],env_params_for_stage(old))))
        self.assertFalse(can_preserve_reward_statistics(source,new))
        envs=[SamplingEnv(stage,command_sampling='phased_motion_noise120') for stage in (old,new)]
        for e in envs:self.addCleanup(e.close)
        for seed in range(40):
            a,b=[e.reset(seed=seed)[0] for e in envs]
            np.testing.assert_array_equal(a,b)
            self.assertEqual(envs[0]._switch_schedule,envs[1]._switch_schedule)
        with patch('uz05.simple_rewards.tracking_terms',wraps=tracking_terms) as reward:
            for _ in range(8):
                a,b=[e.step(np.zeros(6)) for e in envs]
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_array_equal(envs[0].sim.data.qpos,envs[1].sim.data.qpos)
            geometry=envs[1].sim.wheel_stance()
            np.testing.assert_array_equal(reward.call_args.kwargs['fore_aft_offsets'],
                [geometry['wheel_fore_aft_left_m'],geometry['wheel_fore_aft_right_m']])

    def test_expanded_motion_covers_ranges_without_changing_physics_or_objective(self):
        from dataclasses import replace
        from uz05.command_sampling import SamplingEnv
        from uz05.spec import STAGE_BY_NAME,env_params_for_stage,actor_observation_dim
        from uz05.ppo import training_objective_contract
        from train_uz05 import actuator_contract,can_preserve_reward_statistics
        old='joint_tracking_phase_motion_support120';new='joint_tracking_phase_motion_expand200'
        self.assertEqual(replace(STAGE_BY_NAME[new],name=old,vx_range=(-1.2,1.2),
            yaw_range=(-.5,.5),base_height_range=(.27,.27),command_slew_rate_m_s2=.8),STAGE_BY_NAME[old])
        self.assertEqual(asdict(env_params_for_stage(new)),asdict(env_params_for_stage(old)))
        self.assertEqual(actuator_contract(new),actuator_contract(old))
        self.assertEqual(training_objective_contract(new),training_objective_contract(old))
        reward=asdict(precision_rewards_for_stage(STAGE_BY_NAME[new],env_params_for_stage(new)))
        self.assertEqual(reward,asdict(precision_rewards_for_stage(STAGE_BY_NAME[old],env_params_for_stage(old))))
        self.assertEqual(actor_observation_dim(new),44)
        self.assertFalse(can_preserve_reward_statistics(dict(stage=old,precision_objective=reward),new))
        self.assertTrue(can_preserve_reward_statistics(dict(stage=new,precision_objective=reward),new))
        e=SamplingEnv(new,command_sampling='phased_motion_expand200');self.addCleanup(e.close)
        heights=set();speeds=set();turns=set();quadrants=set();height_only=False;moving_height=False
        for seed in range(160):
            e.reset(seed=seed)
            schedule=e._switch_schedule
            for index,(step,v,y,h) in enumerate(schedule):
                self.assertLessEqual(abs(v),2.);self.assertLessEqual(abs(y),1.)
                self.assertTrue(.24<=h<=.30)
                heights.add(h);speeds.add(abs(v));turns.add(abs(y))
                if abs(v)>=1.2 and abs(y)==1.:quadrants.add((np.sign(v),np.sign(y)))
                if index:
                    previous=schedule[index-1]
                    if (v,y)==previous[1:3] and h!=previous[3]:
                        height_only |= v==0 and y==0
                        moving_height |= v!=0
                e.steps=step;e._sample_command()
                np.testing.assert_array_equal(e.command_target,[v,0,y,h,0])
        self.assertTrue({.24,.27,.30}<=heights);self.assertTrue(any(.24<h<.30 and h!=.27 for h in heights))
        self.assertTrue({.8,1.2,2.}<=speeds);self.assertTrue({.5,1.}<=turns)
        self.assertEqual(len(quadrants),4);self.assertTrue(height_only and moving_height)
        e.reset(seed=4);e.set_command_target([2.,0,1.,.30,0])
        before=e.command.copy();e._slew_command()
        self.assertAlmostEqual(e.command[0]-before[0],.008)
        self.assertAlmostEqual(e.command[2]-before[2],.008)
        self.assertEqual(e.command[3],.30)
        obs,reward,*_=e.step(np.zeros(6));self.assertEqual(obs.shape,(100,));self.assertTrue(np.isfinite(reward))

    def test_motion_support_preserves_sampling_physics_and_policy_contract(self):
        from uz05.command_sampling import SamplingEnv
        from uz05.spec import STAGE_BY_NAME,actor_observation_dim,env_params_for_stage
        from uz05.ppo import training_objective_contract
        from train_uz05 import actuator_contract
        from dataclasses import replace
        old='joint_tracking_phase_motion_noise120';new='joint_tracking_phase_motion_support120'
        self.assertEqual(replace(STAGE_BY_NAME[new],name=old),STAGE_BY_NAME[old])
        self.assertEqual(asdict(env_params_for_stage(new)),asdict(env_params_for_stage(old)))
        self.assertEqual(actuator_contract(new),actuator_contract(old))
        self.assertEqual(training_objective_contract(new),training_objective_contract(old))
        self.assertEqual(actor_observation_dim(new),44)
        envs=[SamplingEnv(stage,command_sampling='phased_motion_noise120') for stage in (old,new)]
        for e in envs:self.addCleanup(e.close)
        for seed in range(40):
            a,b=[e.reset(seed=seed)[0] for e in envs]
            np.testing.assert_array_equal(a,b)
            self.assertEqual(envs[0]._switch_schedule,envs[1]._switch_schedule)
            self.assertEqual(envs[0]._switch_task,envs[1]._switch_task)
        for _ in range(8):
            a,b=[e.step(np.zeros(6)) for e in envs]
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(envs[0].sim.data.qpos,envs[1].sim.data.qpos)
            self.assertEqual(a[2:4],b[2:4])

    def test_quality_curriculum_preserves_plant_noise_and_height(self):
        from dataclasses import replace
        from uz05.command_sampling import SamplingEnv
        from uz05.spec import STAGE_BY_NAME,env_params_for_stage,actor_observation_dim
        from train_uz05 import actuator_contract
        from unittest.mock import patch
        from uz05.simple_rewards import tracking_terms
        baseline='joint_tracking_phase_speed_recover'
        for prefix,suffix,cap in (('speed_quality',120,1.2),('speed_quality',150,1.5),
                                  ('speed_quality_repair',120,1.2),('speed_quality_repair',150,1.5)):
            stage=f'joint_tracking_phase_{prefix}{suffix}'
            self.assertEqual(asdict(env_params_for_stage(stage)),asdict(env_params_for_stage(baseline)))
            self.assertEqual(actuator_contract(stage),actuator_contract(baseline))
            self.assertEqual(actor_observation_dim(stage),44)
            changed=replace(STAGE_BY_NAME[stage],name=baseline,vx_range=(-.8,.8),command_slew_rate_m_s2=.4)
            self.assertEqual(changed,STAGE_BY_NAME[baseline])
            e=SamplingEnv(stage,command_sampling=f'phased_speed_quality{suffix}')
            e.params.domain_randomization.enabled=False
            try:
                seen=set();magnitudes=[]
                for seed in range(100):
                    e.reset(seed=seed);seen.add(e._switch_task)
                    self.assertEqual(e.command[0],0.)
                    self.assertEqual(e.command[3],.27)
                    magnitudes.extend(abs(v) for _,v,_ in e._switch_schedule if abs(v)>=.8)
                    self.assertTrue(all(abs(v)<=cap for _,v,_ in e._switch_schedule))
                self.assertIn(.8,magnitudes);self.assertIn(cap,magnitudes)
                self.assertTrue(any(.8<m<cap for m in magnitudes))
                for task in ('direct_launch','moving_reversal','staged_stop','staged_steady','low_transition'):
                    for direction in ('forward','reverse'):self.assertIn(task+'_'+direction,seen)
                e.set_command_target([cap,0,0,.27,0]);e.command_steps_left=10000
                before=e.command[0];e._slew_command()
                self.assertAlmostEqual(e.command[0]-before,.8*e.params.control_dt)
                with patch('uz05.simple_rewards.tracking_terms',wraps=tracking_terms) as reward:
                    e.step(np.zeros(6))
                    self.assertAlmostEqual(reward.call_args.kwargs['leg_length_difference'],
                        float(e._raw_cache['leg_length'][1]-e._raw_cache['leg_length'][0]))
                    np.testing.assert_array_equal(reward.call_args.kwargs['joint_velocity'],e.sim.joint_velocities())
            finally:e.close()

    def test_motion_noise_samples_all_arc_quadrants_and_slews_both_axes(self):
        from uz05.command_sampling import SamplingEnv
        from uz05.spec import STAGE_BY_NAME,env_params_for_stage
        from dataclasses import replace
        old='joint_tracking_phase_speed_quality_repair120';new='joint_tracking_phase_motion_noise120'
        self.assertEqual(asdict(env_params_for_stage(old)),asdict(env_params_for_stage(new)))
        self.assertEqual(STAGE_BY_NAME[old],replace(STAGE_BY_NAME[new],name=old,yaw_slew_rate_rad_s2=0.,sensor_consistency_coef=0.))
        self.assertEqual(asdict(precision_rewards_for_stage(STAGE_BY_NAME[old],env_params_for_stage(old))),
                         asdict(precision_rewards_for_stage(STAGE_BY_NAME[new],env_params_for_stage(new))))
        e=SamplingEnv(new,command_sampling='phased_motion_noise120');e.params.domain_randomization.enabled=False
        try:
            quadrants=set();mixed=0;retained=set()
            for seed in range(40):
                e.reset(seed=seed)
                self.assertEqual(e.command[0],0.);self.assertEqual(e.command[2],0.);self.assertEqual(e.command[3],.27)
                if e._switch_task.startswith('arc_'):
                    mixed+=1
                    for _,vx,yaw in e._switch_schedule:
                        if vx and yaw:quadrants.add((np.sign(vx),np.sign(yaw)))
                else:retained.add(e._switch_task)
            self.assertEqual(mixed,20);self.assertEqual(len(quadrants),4)
            self.assertIn('stand_recover',retained);self.assertIn('direct_launch_forward',retained)
            e.set_command_target([1.2,0,.5,.27,0]);e.command_steps_left=10000
            for _ in range(200):
                before=e.command.copy();e._slew_command()
                self.assertLessEqual(abs(e.command[0]-before[0]),.8*e.params.control_dt+1e-12)
                self.assertLessEqual(abs(e.command[2]-before[2]),e.params.control_dt+1e-12)
                self.assertEqual(e.command[3],.27)
            self.assertAlmostEqual(e.command[0],1.2);self.assertAlmostEqual(e.command[2],.5)
            e.set_command_target([-1.2,0,-.5,.27,0])
            self.assertEqual(e.command[0],1.2);self.assertEqual(e.command[2],.5)
        finally:e.close()

    def test_speed_recovery_reference_and_task_coverage(self):
        from collections import Counter
        from uz05.command_sampling import SamplingEnv
        stage='joint_tracking_phase_speed_recover'
        e=SamplingEnv(stage,command_sampling='phased_speed_recover')
        e.params.domain_randomization.enabled=False
        try:
            tasks=Counter()
            for seed in range(20):
                e.reset(seed=seed)
                tasks[e._switch_task.removesuffix('_forward').removesuffix('_reverse')]+=1
                self.assertEqual(e.command[3],.27)
                self.assertEqual(e.command[0],0.)
            self.assertEqual(tasks['direct_launch'],4)
            self.assertEqual(tasks['moving_reversal'],4)
            self.assertEqual(tasks['staged_stop'],2)
            self.assertEqual(tasks['staged_steady'],2)
            self.assertEqual(tasks['stand']+tasks['stand_recover'],4)
            for goal in (.8,-.8,0.,-.45,.45,0.):
                old=float(e.command[0]);e.set_command_target([goal,0,0,.27,0])
                self.assertEqual(e.command[0],old)  # target changes never jump vx
                for _ in range(600):
                    before=float(e.command[0]);e._slew_command()
                    self.assertLessEqual(abs(e.command[0]-before),.4*e.params.control_dt+1e-12)
                    self.assertGreaterEqual(e.command[0],min(before,goal)-1e-12)
                    self.assertLessEqual(e.command[0],max(before,goal)+1e-12)
                    self.assertEqual(e.command[3],.27)
                self.assertAlmostEqual(e.command[0],goal)
            e.reset(seed=62000);e.set_command_target([.8,0,0,.27,0]);e.command_steps_left=10000
            first=e._obs(current_action=e.previous_action)
            from copy import deepcopy
            rng_state=deepcopy(e.rng.bit_generator.state)
            filtered=e._estimator.filtered.copy();age=e._coordination_command_age_s
            np.testing.assert_array_equal(first,e._obs(current_action=e.previous_action))
            self.assertEqual(e.rng.bit_generator.state,rng_state)
            np.testing.assert_array_equal(e._estimator.filtered,filtered)
            self.assertEqual(e._coordination_command_age_s,age)
            for _ in range(8):
                used=float(e.command[0])
                _,_,terminated,truncated,info=e.step(np.zeros(6))
                self.assertFalse(terminated or truncated)
                actual=float(e.sim.body_frame(e.sim.base_lin_vel_world)[0])
                self.assertAlmostEqual(info['tracking_vx_error'],actual-used)
                self.assertAlmostEqual(e.command[0]-used,.4*e.params.control_dt)
                np.testing.assert_array_equal(e._raw_cache['command'],e.command)
        finally:e.close()

    def test_speed_recovery_randomized_mass_constants_and_height_objective(self):
        from train_uz05 import can_preserve_reward_statistics,write_contract,require_compatible_contract
        import json,tempfile
        from uz05.spec import STAGE_BY_NAME
        e=make_env('joint_tracking_phase_speed_recover',0,0,0,command_sampling='phased_speed_recover')()
        try:
            for seed in (62000,62001,62002):
                e.reset(seed=seed);m,d=e.sim.model,e.sim.data
                ids=np.flatnonzero(m.body_rootid==e.sim.chassis_body)
                mass=m.body_mass[ids]
                self.assertAlmostEqual(mass.sum(),m.body_subtreemass[e.sim.chassis_body])
                np.testing.assert_allclose(np.average(d.xipos[ids],axis=0,weights=mass),d.subtree_com[e.sim.chassis_body],atol=1e-10)
                qpos,qvel,t=d.qpos.copy(),d.qvel.copy(),d.time
                e.sim.apply_randomization(e._nominal_model,e.domain,refresh_constants=True)
                np.testing.assert_array_equal(d.qpos,qpos);np.testing.assert_array_equal(d.qvel,qvel)
                self.assertEqual(d.time,t)
            old=precision_rewards_for_stage(STAGE_BY_NAME['joint_tracking_phase_speed_track'],e.params)
            new=precision_rewards_for_stage(e.stage,e.params)
            a,b=asdict(old),asdict(new);a.pop('height_scale_m');b.pop('height_scale_m')
            self.assertEqual(a,b)
            self.assertEqual(new.height_scale_m,.025)
            self.assertFalse(can_preserve_reward_statistics({'stage':'joint_tracking_phase_speed_track','precision_objective':asdict(old)},e.stage.name))
            with tempfile.TemporaryDirectory() as folder:
                prefix=Path(folder)/'checkpoint'
                path=write_contract(prefix,e.stage.name,0,command_sampling='phased_speed_recover')
                require_compatible_contract(prefix,e.stage.name)
                contract=json.loads(path.read_text())
                contract['environment_config']['command_reference']['vx_slew_rate_m_s2']=.8
                path.write_text(json.dumps(contract))
                with self.assertRaisesRegex(SystemExit,'command_reference'):
                    require_compatible_contract(prefix,e.stage.name)
        finally:e.close()

    def test_original_factory_preserves_trajectory(self):
        a=make_env('joint_tracking_v16',0,37,0)()
        b=UZ05Env('joint_tracking_v16',seed=37,stand_level=0)
        try:
            np.testing.assert_array_equal(a.reset(seed=37)[0],b.reset(seed=37)[0])
            rng=np.random.default_rng(8)
            for _ in range(40):
                action=rng.uniform(-.01,.01,6)
                x=a.step(action);y=b.step(action)
                np.testing.assert_array_equal(x[0],y[0])
                self.assertEqual(x[1:4],y[1:4])
                if x[2] or x[3]:break
        finally:a.close();b.close()

    def test_low_band_only_changes_nonzero_translation_on_reset(self):
        a=make_env('joint_tracking_v16',0,0,0)()
        b=make_env('joint_tracking_v16',0,0,0,command_sampling='low_band')()
        try:
            for seed in range(30):
                a.reset(seed=seed);b.reset(seed=seed)
                np.testing.assert_array_equal(a.sim.data.qpos,b.sim.data.qpos)
                np.testing.assert_array_equal(a.sim.data.qvel,b.sim.data.qvel)
                self.assertEqual(a.domain,b.domain)
                np.testing.assert_array_equal(a.command[1:],b.command[1:])
                if abs(a.command[0])>1e-12:
                    self.assertAlmostEqual(b.command[0],np.sign(a.command[0])*(.25+.25*np.clip(abs(a.command[0])/2,0,1)))
                else:self.assertEqual(b.command[0],0)
        finally:a.close();b.close()

    def test_launch_schedule_and_unchanged_parameters(self):
        arms=[make_env('joint_tracking_v16',0,31,0,command_sampling=k)()
              for k in ('original','low_band','launch_focus')]
        try:
            for e in arms:
                self.assertEqual(asdict(e.params),asdict(arms[0].params))
                self.assertEqual(asdict(precision_rewards_for_stage(e.stage,e.params)),
                                 asdict(precision_rewards_for_stage(arms[0].stage,arms[0].params)))
                # Reset sampling consumes different RNG draws in launch_focus;
                # compare nominal physics, not independently drawn DR samples.
                np.testing.assert_array_equal(e._nominal_model['damping'],arms[0]._nominal_model['damping'])
                np.testing.assert_array_equal(e.sim.model.dof_armature,arms[0].sim.model.dof_armature)
            e=arms[-1]
            self.assertEqual(e.stage.moving_start_probability,0)
            for seed in range(10):
                e.reset(seed=seed);self.assertEqual(e.command[0],0)
                e.steps=375;e._sample_command()
                self.assertIn(e.command[0],[-.5,-.25,.25,.5])
                np.testing.assert_array_equal(e.command[1:],[0,0,.27,0])
        finally:
            for e in arms:e.close()

if __name__=='__main__':unittest.main()
