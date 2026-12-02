"""Exogenous held leg noise with exact conditional PPO likelihoods.

b is sampled independently of policy parameters. Within each block:
    a = mu_theta(obs) + b + sigma_innovation_theta * epsilon
PPO stores a-b, so its ordinary Gaussian ratio equals p_new(a|obs,b) /
p_old(a|obs,b). SB3 clips the translated action once, after sampling.
The actor/critic inputs and deterministic deployment mean are unchanged.
The existing critic does not observe b explicitly: its GAE remains an
approximate baseline, not an exact value function of the augmented process.
"""
import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.vec_env import VecEnvWrapper


class LegExplorationBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.raw_actions = np.zeros_like(self.actions)
        self.exploration_bias = np.zeros_like(self.actions)

    def add(self, obs, action, reward, episode_start, value, log_prob):
        bias = self.bias_provider.last_bias
        self.raw_actions[self.pos] = action
        self.exploration_bias[self.pos] = bias
        super().add(obs, action-bias, reward, episode_start, value, log_prob)


class LegExplorationEnv(VecEnvWrapper):
    def __init__(self, venv, seed):
        super().__init__(venv)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 1715]))
        self.policy = None
        self.config = None
        self.bias = np.zeros((self.num_envs, 6), dtype=np.float32)
        self.last_bias = self.bias.copy()
        self.remaining = np.zeros(self.num_envs, dtype=int)

    def _prepare(self, reset=None):
        if self.config is None:
            return
        if reset is not None:
            self.remaining[np.asarray(reset, dtype=bool)] = 0
        refresh = self.remaining <= 0
        self.bias[refresh, 2:] = self.rng.normal(size=(int(refresh.sum()), 1)) * np.asarray(self.config['bias_scale'])
        self.remaining[refresh] = self.config['hold_steps']
        self.policy._exploration_bias = self.bias.copy()

    def reset(self):
        obs = self.venv.reset()
        self.remaining[:] = 0
        self._prepare()
        return obs

    def step_async(self, actions):
        self.last_bias = self.bias.copy()
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        if self.config is not None:
            self.remaining -= 1
            self._prepare(dones)
        return obs, rewards, dones, infos

    def configure(self, model, fraction=None, hold_steps=None):
        old = getattr(model, 'leg_exploration', None)
        if old is not None:
            if ((fraction is not None and fraction != old['fraction']) or
                    (hold_steps is not None and hold_steps != old['hold_steps'])):
                raise ValueError('Resume held exploration unchanged, or start an independent arm from the IID baseline')
            config = dict(old)
        elif fraction is None or fraction == 0:
            if hold_steps is not None:
                raise ValueError('leg-noise-hold-steps requires a positive leg-noise-fraction')
            return None
        else:
            if not 0 < fraction < 1 or (hold_steps is not None and hold_steps < 1):
                raise ValueError('Require 0 < leg-noise-fraction < 1 and positive hold steps')
            if model.use_sde or tuple(model.action_space.shape) != (6,):
                raise ValueError('Held leg exploration requires the six-action diagonal Gaussian policy')
            std = model.policy.log_std.detach().exp().cpu().numpy()
            config = dict(schema='exogenous_held_leg_gaussian_v1', fraction=float(fraction),
                hold_steps=25 if hold_steps is None else int(hold_steps),
                source_std=std.tolist(),
                bias_scale=(np.sqrt(fraction)*std[2:]*np.array([1.,-1.,1.,-1.])).tolist(),
                probability='Gaussian of raw_action minus recorded exogenous bias; bias law fixed across PPO updates',
                deployment='deterministic actor mean only; no held bias',
                critic='original critic; no explicit bias context; GAE remains approximate')
            # Translation in log std leaves Adam moments valid. Initial total
            # marginal variance is unchanged; only its temporal/spatial split changes.
            with torch.no_grad():
                model.policy.log_std[2:] += .5*np.log1p(-fraction)
        self.config = config
        self.policy = model.policy
        model.leg_exploration = config
        b = model.rollout_buffer
        model.rollout_buffer = LegExplorationBuffer(b.buffer_size, model.observation_space,
            model.action_space, device=model.device, gae_lambda=model.gae_lambda,
            gamma=model.gamma, n_envs=model.n_envs)
        model.rollout_buffer.bias_provider = self
        self._prepare()
        return config
