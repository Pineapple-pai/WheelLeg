"""Requested seed, rollout and LR must survive a real checkpoint-resume run."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stable_baselines3.common.vec_env import DummyVecEnv
from uz05.env import UZ05Env
from uz05.policy import AsymmetricActorCriticPolicy
from uz05.spec import ACTOR_OBS_DIM
from train_uz05 import TrainingPPO, write_contract


class ResumeOptionsTest(unittest.TestCase):
    def test_three_cm_stair_warmstart_preserves_newest_frame_policy(self):
        import torch
        from train_uz05 import initialize_policy_weights
        source_stage='joint_tracking_phase_motion_refine_jointtarget160'
        target_stage='joint_tracking_phase_motion_refine_stairs_memory4_3cm'
        a=DummyVecEnv([lambda:UZ05Env(source_stage)])
        b=DummyVecEnv([lambda:UZ05Env(target_stage)])
        self.addCleanup(a.close);self.addCleanup(b.close)
        kwargs=dict(n_steps=8,batch_size=8,net_arch=dict(pi=[8],vf=[8]))
        source=TrainingPPO(AsymmetricActorCriticPolicy,a,seed=7,
            policy_kwargs=dict(actor_dim=44,net_arch=kwargs['net_arch']),n_steps=8,batch_size=8)
        target=TrainingPPO(AsymmetricActorCriticPolicy,b,seed=8,
            policy_kwargs=dict(actor_dim=176,net_arch=kwargs['net_arch']),n_steps=8,batch_size=8)
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder)/'source'
            source.save(prefix)
            write_contract(prefix,source_stage,1)
            contract=json.loads(write_contract(Path(folder)/'target',target_stage,0).read_text())
            initialize_policy_weights(target,prefix,contract,preserve_action_std=True)
            obs=torch.randn(3,a.observation_space.shape[0])
            history=torch.cat((torch.randn(3,132),obs),dim=1)
            with torch.no_grad():
                sa,sv,_=source.policy(obs,deterministic=True)
                ta,tv,_=target.policy(history,deterministic=True)
            torch.testing.assert_close(sa,ta)
            torch.testing.assert_close(sv,tv)
            self.assertFalse(target.policy.optimizer.state)

    def test_joint_standup_inherits_all_weights_and_std_without_interface_adaptation(self):
        import torch
        import hashlib
        from train_uz05 import initialize_policy_weights
        source_stage='joint_tracking_phase_motion_refine_jointtarget160'
        target_stage='joint_tracking_phase_motion_refine_standup160'
        a=DummyVecEnv([lambda:UZ05Env(source_stage)])
        b=DummyVecEnv([lambda:UZ05Env(target_stage)])
        self.addCleanup(a.close);self.addCleanup(b.close)
        kwargs=dict(n_steps=8,batch_size=8,policy_kwargs=dict(actor_dim=44,net_arch=dict(pi=[8],vf=[8])))
        source=TrainingPPO(AsymmetricActorCriticPolicy,a,seed=7,**kwargs)
        target=TrainingPPO(AsymmetricActorCriticPolicy,b,seed=8,**kwargs)
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder)/'source'
            source.save(prefix)
            write_contract(prefix,source_stage,1,command_sampling='phased_motion_height160')
            target_contract=json.loads(write_contract(Path(folder)/'target',target_stage,0,command_sampling='phased_motion_standup160').read_text())
            before=hashlib.sha256(prefix.with_suffix('.zip').read_bytes()).hexdigest()
            result=initialize_policy_weights(target,prefix,target_contract,preserve_action_std=True)
            self.assertIsNone(result['observation_adapter'])
            for key,value in source.policy.state_dict().items():
                self.assertTrue(torch.equal(value,target.policy.state_dict()[key]),key)
            self.assertFalse(target.policy.optimizer.state)
            self.assertEqual(before,hashlib.sha256(prefix.with_suffix('.zip').read_bytes()).hexdigest())

    def test_held_exploration_likelihood_clipping_and_checkpoint(self):
        import numpy as np
        import torch
        from stable_baselines3.common.callbacks import BaseCallback
        from uz05.exploration import LegExplorationEnv
        env=LegExplorationEnv(DummyVecEnv([lambda:UZ05Env('joint_tracking_v15')]),seed=9)
        self.addCleanup(env.close)
        model=TrainingPPO(AsymmetricActorCriticPolicy,env,n_steps=8,batch_size=8,seed=3,
            policy_kwargs=dict(actor_dim=ACTOR_OBS_DIM,net_arch=dict(pi=[8],vf=[8])))
        obs=torch.as_tensor(env.reset())
        with torch.no_grad():
            before=model.policy(obs,deterministic=True)[0].clone()
            std=model.policy.log_std.exp().clone()
        config=env.configure(model,.8,4)
        with torch.no_grad():
            after=model.policy(obs,deterministic=True)[0]
            variance=model.policy.log_std.exp().numpy()**2
        np.testing.assert_array_equal(before.numpy(),after.numpy())
        np.testing.assert_allclose(variance[2:]+np.square(config['bias_scale']),std.numpy()[2:]**2,rtol=1e-6)
        np.testing.assert_array_equal(variance[:2],std.numpy()[:2]**2)
        class Callback(BaseCallback):
            def _on_step(self):return True
        _,cb=model._setup_learn(8,callback=Callback())
        model.collect_rollouts(env,cb,model.rollout_buffer,8)
        b=model.rollout_buffer
        self.assertTrue(np.any(np.abs(b.raw_actions)>1.))
        np.testing.assert_allclose(b.raw_actions,b.actions+b.exploration_bias,atol=1e-7)
        np.testing.assert_array_equal(b.exploration_bias[:4],np.repeat(b.exploration_bias[:1],4,axis=0))
        self.assertFalse(np.array_equal(b.exploration_bias[0],b.exploration_bias[4]))
        np.testing.assert_array_equal(b.exploration_bias[:,:,:2],0)
        obs=torch.as_tensor(b.observations[:,0]);actions=torch.as_tensor(b.actions[:,0])
        with torch.no_grad():
            _,logp,_=model.policy.evaluate_actions(obs,actions)
        np.testing.assert_allclose(logp.numpy(),b.log_probs[:,0],atol=1e-6)
        # A changed policy must give the exact conditional Gaussian ratio,
        # including samples beyond the environment's clipping boundary.
        with torch.no_grad():model.policy.action_net.bias.add_(.02)
        _,newlogp,_=model.policy.evaluate_actions(obs,actions)
        dist=model.policy.get_distribution(obs).distribution
        raw=torch.as_tensor(b.raw_actions[:,0]);bias=torch.as_tensor(b.exploration_bias[:,0])
        direct=torch.distributions.Normal(dist.mean+bias,dist.stddev).log_prob(raw).sum(-1)
        torch.testing.assert_close(newlogp,direct)
        np.testing.assert_allclose(env.get_attr('previous_action')[0],np.clip(b.raw_actions[-1,0],-1,1),atol=1e-7)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy';model.save(path)
            loaded=TrainingPPO.load(path)
            self.assertEqual(loaded.leg_exploration,config)
            self.assertIsNone(getattr(loaded.policy,'_exploration_bias',None))
            np.testing.assert_array_equal(model.predict(b.observations[0],deterministic=True)[0],loaded.predict(b.observations[0],deterministic=True)[0])
            saved_std=loaded.policy.log_std.detach().clone()
            env.configure(loaded)
            torch.testing.assert_close(saved_std,loaded.policy.log_std)
            with self.assertRaises(ValueError):env.configure(loaded,.5,4)

    def test_sensor_consistency_protects_commands_and_critic_and_std(self):
        import torch
        import numpy as np
        from uz05.ppo import training_objective_contract,sensor_consistency_loss
        objective=training_objective_contract('joint_tracking_phase_motion_noise120')
        widths=np.array(objective['perturbation_halfwidths'])
        np.testing.assert_array_equal(widths[27:],0.)
        self.assertGreater(widths[8],0.)
        env=DummyVecEnv([lambda:UZ05Env('joint_tracking_phase_motion_noise120')])
        try:
            m=TrainingPPO(AsymmetricActorCriticPolicy,env,n_steps=8,batch_size=8,seed=7,
                policy_kwargs=dict(actor_dim=44,net_arch=dict(pi=[8],vf=[8])))
            obs=torch.zeros(8,100);perturb=torch.zeros_like(obs);perturb[:,8]=.01
            self.assertEqual(float(sensor_consistency_loss(m.policy,obs,objective,torch.zeros_like(obs))),0.)
            protected=torch.zeros_like(obs);protected[:,27:]=1.
            self.assertEqual(float(sensor_consistency_loss(m.policy,obs,objective,protected)),0.)
            loss=sensor_consistency_loss(m.policy,obs,objective,perturb)
            self.assertGreater(float(loss),0.);loss.backward()
            self.assertIsNone(m.policy.log_std.grad)
            self.assertTrue(all(p.grad is None for p in m.policy.mlp_extractor.value_net.parameters()))
            np.testing.assert_array_equal(m.policy.action_net.weight.grad[:2].numpy(),0.)
            self.assertGreater(float(m.policy.action_net.weight.grad[2:].abs().sum()),0.)
            m.sensor_consistency=objective;m.learn(16)
            self.assertIn('train/sensor_consistency_loss',m.logger.name_to_value)
            self.assertGreater(m.logger.name_to_value['train/sensor_consistency_loss'],0.)
        finally:env.close()

    def test_legacy_ppo_update_is_identical_when_regularizer_is_off(self):
        import torch
        from stable_baselines3 import PPO
        states=[]
        for cls in (PPO,TrainingPPO):
            env=DummyVecEnv([lambda:UZ05Env('joint_tracking_v15',seed=7)])
            try:
                m=cls(AsymmetricActorCriticPolicy,env,n_steps=8,batch_size=8,n_epochs=1,seed=7,
                    policy_kwargs=dict(actor_dim=ACTOR_OBS_DIM,net_arch=dict(pi=[8],vf=[8])))
                m.learn(16);states.append({k:v.detach().clone() for k,v in m.policy.state_dict().items()})
            finally:env.close()
        for key in states[0]:self.assertTrue(torch.equal(states[0][key],states[1][key]),key)

    def test_initialization_can_retain_learned_exploration_with_fresh_optimizer(self):
        import torch
        from train_uz05 import initialize_policy_weights
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='initialize_std_',dir=root/'checkpoints') as folder:
            env=DummyVecEnv([lambda:UZ05Env('joint_tracking_v15')])
            try:
                kwargs=dict(n_steps=8,batch_size=8,policy_kwargs=dict(actor_dim=ACTOR_OBS_DIM,net_arch=dict(pi=[8],vf=[8])))
                source=TrainingPPO(AsymmetricActorCriticPolicy,env,seed=7,**kwargs)
                with torch.no_grad():source.policy.log_std.fill_(-3.5)
                prefix=Path(folder)/'source';source.save(prefix);contract=json.loads(write_contract(prefix,'joint_tracking_v15',1).read_text())
                target=TrainingPPO(AsymmetricActorCriticPolicy,env,seed=8,**kwargs)
                provenance=initialize_policy_weights(target,prefix,contract,preserve_action_std=True)
                self.assertTrue(torch.equal(source.policy.log_std,target.policy.log_std))
                self.assertFalse(target.policy.optimizer.state)
                self.assertIn('action exploration std',provenance['retained'])
            finally:env.close()

    def test_explicit_wheel_std_overrides_stage_default(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='wheel_std_test_',dir=root/'checkpoints') as directory:
            folder=Path(directory)
            result=subprocess.run([sys.executable,str(root/'scripts/train_uz05.py'),
                '--stage','joint_tracking_startup_precision_fine','--command-sampling','startup_balanced',
                '--action-std','.02','--wheel-action-std','.003','--updates','1',
                '--rollout-steps','8','--batch-size','8','--num-envs','1','--vec-env','dummy',
                '--initial-state-audit',str(folder/'initial.json'),
                '--out',str(folder/'result'),'--tensorboard-log',str(folder/'tb')],
                cwd=root,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            audit=json.loads((folder/'initial.json').read_text())
            for value in audit['action_std'][:2]:self.assertAlmostEqual(value,.003,places=7)
            for value in audit['action_std'][2:]:self.assertAlmostEqual(value,.02,places=7)
            config=json.loads((folder/'training_config.json').read_text())
            self.assertEqual(config['precision_objective']['vx_error_scale_m_s'],.01)
            self.assertTrue(config['environment_config']['observation_noise']['enabled'])

    def test_actual_cli_resume_uses_requested_configuration(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='resume_options_test_',dir=root/'checkpoints') as directory:
            folder=Path(directory)
            env=DummyVecEnv([lambda:UZ05Env('joint_tracking_v15')])
            source=TrainingPPO(AsymmetricActorCriticPolicy,env,n_steps=8,batch_size=8,
                learning_rate=.0001,seed=7,n_epochs=5,
                policy_kwargs=dict(actor_dim=ACTOR_OBS_DIM,net_arch=dict(pi=[8],vf=[8])))
            source.save(folder/'source')
            write_contract(folder/'source','joint_tracking_v15',1)
            env.close()
            result=subprocess.run([sys.executable,str(root/'scripts/train_uz05.py'),
                '--stage','joint_tracking_simple','--checkpoint',str(folder/'source'),
                '--reset-vecnormalize','--preserve-action-std','--updates','2',
                '--rollout-steps','16','--batch-size','8','--num-envs','1','--vec-env','dummy',
                '--leg-noise-fraction','.8','--leg-noise-hold-steps','4',
                '--seed','23','--learning-rate','.00003','--disable-domain-randomization','--legacy-reset',
                '--out',str(folder/'result'),'--tensorboard-log',str(folder/'tb')],
                cwd=root,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            restored=TrainingPPO.load(folder/'result')
            self.assertEqual(restored.seed,23)
            self.assertEqual(restored.n_steps,16)
            self.assertEqual(restored.rollout_buffer.buffer_size,16)
            self.assertEqual(restored.batch_size,8)
            self.assertEqual(restored.num_timesteps,32)
            self.assertAlmostEqual(restored.lr_schedule(1),.00003)
            saved=json.loads((folder/'training_config.json').read_text())
            self.assertEqual(saved['exploration']['hold_steps'],4)
            self.assertEqual(restored.leg_exploration,saved['exploration'])
            self.assertFalse(saved['environment_config']['robot']['closed_chain_reset'])
            contract=json.loads((folder/'result_contract.json').read_text())
            self.assertEqual(contract['exploration'],saved['exploration'])
            self.assertFalse(contract['environment_config']['robot']['closed_chain_reset'])


if __name__=='__main__':unittest.main()
