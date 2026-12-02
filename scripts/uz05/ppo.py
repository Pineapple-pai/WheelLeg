"""PPO with an opt-in sensor-consistency objective; deployment policy is unchanged.

The regularized update follows the installed SB3 PPO update, retaining clipping,
KL early stopping, advantage normalization and the shared optimizer/gradient cap.
Legacy stages delegate directly to upstream PPO.
"""
import numpy as np
import torch as th
from torch.nn import functional as F
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
from .spec import (ACTOR_OBS_BLOCKS, observation_noise_vector, env_params_for_stage,
                   STAGE_BY_NAME, actor_frame_observation_dim, observation_dim)


def training_objective_contract(stage):
    spec=STAGE_BY_NAME[stage]
    if spec.sensor_consistency_coef<=0:return None
    params=env_params_for_stage(stage)
    widths=observation_noise_vector(params.noise)
    scales=np.zeros(observation_dim(stage))
    frame_dim=actor_frame_observation_dim(spec)
    taus={'base_lin_vel':params.estimation.lin_vel_tau_s,'base_height_rel':params.estimation.height_tau_s,
          'leg_joint_vel':params.estimation.joint_vel_tau_s,'wheel_joint_vel':params.estimation.joint_vel_tau_s}
    frame_scales=np.zeros(frame_dim);cursor=0
    for name,width in ACTOR_OBS_BLOCKS:
        halfwidth=float(widths[name])
        if params.estimation.enabled and name in taus:
            alpha=-np.expm1(-params.control_dt/np.mean(taus[name]))
            halfwidth*=np.sqrt(alpha/(2.-alpha))
        frame_scales[cursor:cursor+width]=halfwidth/np.sqrt(2.)
        cursor+=width
    for frame_idx in range(spec.actor_history_frames):
        lo=frame_idx*frame_dim
        scales[lo:lo+frame_dim]=frame_scales
    return dict(schema='joint_sensor_consistency_v1',coefficient=spec.sensor_consistency_coef,
        joint_action_scale=spec.sensor_consistency_action_scale,perturbation_halfwidths=scales.tolist(),
        distribution='antithetic uniform sensor pairs; post-estimator variance at mean tau; noise multiplier1',
        protected='command, previous action, coordination references and critic privileged channels',
        outputs='four joint circular means only; wheel outputs, action std and critic receive no direct regularizer')


def sensor_consistency_loss(policy, observations, objective, perturbation=None):
    widths=observations.new_tensor(objective['perturbation_halfwidths'])
    if perturbation is None:perturbation=(2.*th.rand_like(observations)-1.)*widths
    if perturbation.shape!=observations.shape:raise ValueError('Perturbation shape must match observations')
    perturbation=perturbation*(widths>0)
    means=policy.get_distribution(th.cat((observations+perturbation,observations-perturbation))).distribution.mean
    plus,minus=means.chunk(2)
    # Physical joint targets are circular. Compare means, without sampling action
    # exploration or normalizing by its learned variance.
    delta=np.pi*(plus[:,2:6]-minus[:,2:6])
    delta=th.atan2(th.sin(delta),th.cos(delta))/np.pi
    return th.mean((delta/objective['joint_action_scale'])**2)


def mirror_symmetry_contract(stage, coefficient):
    """Build left-right XZ-plane mirror map for actor observations and 6-D actions.

    Training-only regularizer: deployment policy architecture and I/O are unchanged.
    """
    coef = float(coefficient)
    if coef <= 0.0:
        return None
    spec = STAGE_BY_NAME[stage]
    frame_dim = actor_frame_observation_dim(spec)
    frame_perm = list(range(frame_dim))
    frame_sign = [1.0] * frame_dim
    cursor = 0
    for name, width in ACTOR_OBS_BLOCKS:
        if name == 'gravity':
            frame_sign[cursor + 1] = -1.0
        elif name == 'base_ang_vel':
            frame_sign[cursor + 0] = -1.0
            frame_sign[cursor + 2] = -1.0
        elif name == 'heading_error_sincos':
            frame_sign[cursor + 0] = -1.0
        elif name == 'base_lin_vel':
            frame_sign[cursor + 1] = -1.0
        elif name == 'base_pos_rel':
            frame_sign[cursor + 1] = -1.0
        elif name in ('leg_joint_pos', 'leg_joint_vel'):
            frame_perm[cursor + 0], frame_perm[cursor + 1] = cursor + 2, cursor + 3
            frame_perm[cursor + 2], frame_perm[cursor + 3] = cursor + 0, cursor + 1
        elif name == 'wheel_joint_vel':
            frame_perm[cursor + 0], frame_perm[cursor + 1] = cursor + 1, cursor + 0
        elif name == 'command':
            frame_sign[cursor + 1] = -1.0
            frame_sign[cursor + 2] = -1.0
        elif name == 'previous_action':
            frame_perm[cursor + 0], frame_perm[cursor + 1] = cursor + 1, cursor + 0
            frame_perm[cursor + 2], frame_perm[cursor + 3] = cursor + 4, cursor + 5
            frame_perm[cursor + 4], frame_perm[cursor + 5] = cursor + 2, cursor + 3
        cursor += width
    obs_perm = []
    obs_sign = []
    for f in range(spec.actor_history_frames):
        base = f * frame_dim
        obs_perm.extend(base + i for i in frame_perm)
        obs_sign.extend(frame_sign)
    return dict(
        coefficient=coef,
        actor_dim=spec.actor_history_frames * frame_dim,
        obs_perm=obs_perm,
        obs_sign=obs_sign,
        act_perm=[1, 0, 4, 5, 2, 3],
    )


def mirror_symmetry_loss(policy, observations, mirror_spec):
    """Penalize left-right policy asymmetry: pi(M_obs(o)) == M_act(pi(o))."""
    actor_dim = int(mirror_spec['actor_dim'])
    perm = th.as_tensor(mirror_spec['obs_perm'], dtype=th.long, device=observations.device)
    sign = observations.new_tensor(mirror_spec['obs_sign'])
    act_perm = th.as_tensor(mirror_spec['act_perm'], dtype=th.long, device=observations.device)
    obs_mir = observations.clone()
    obs_mir[:, :actor_dim] = observations[:, perm] * sign
    means = policy.get_distribution(th.cat((observations, obs_mir), dim=0)).distribution.mean
    orig, mir = means.chunk(2, dim=0)
    mir_back = mir[:, act_perm]
    wheel_loss = th.mean((orig[:, :2] - mir_back[:, :2]) ** 2)
    joint_delta = np.pi * (orig[:, 2:6] - mir_back[:, 2:6])
    joint_delta = th.atan2(th.sin(joint_delta), th.cos(joint_delta)) / np.pi
    joint_loss = th.mean(joint_delta ** 2)
    return 0.5 * (wheel_loss + joint_loss)


# The PPO update below is adapted from Stable-Baselines3 (MIT License).
# Copyright (c) 2019 Antonin Raffin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

class SensorConsistentPPO(PPO):
    # Update adapted from stable-baselines3 2.3.2.
    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        objective=getattr(self,'sensor_consistency',None)
        mirror=getattr(self,'mirror_symmetry',None)
        use_consistency = bool(objective and objective['coefficient'] > 0)
        use_mirror = bool(mirror and mirror['coefficient'] > 0)
        if not use_consistency and not use_mirror:
            return super().train()
        consistency_losses=[]
        mirror_losses=[]
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                # Re-sample the noise matrix because the log_std has changed
                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                if use_consistency:
                    consistency=sensor_consistency_loss(self.policy,rollout_data.observations,objective)
                    consistency_losses.append(consistency.item())
                    loss = loss + objective['coefficient']*consistency
                if use_mirror:
                    sym=mirror_symmetry_loss(self.policy,rollout_data.observations,mirror)
                    mirror_losses.append(sym.item())
                    loss = loss + mirror['coefficient']*sym

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        if use_consistency:
            self.logger.record("train/sensor_consistency_loss",np.mean(consistency_losses))
            self.logger.record("train/sensor_consistency_weight",objective["coefficient"])
        if use_mirror:
            self.logger.record("train/mirror_symmetry_loss",np.mean(mirror_losses))
            self.logger.record("train/mirror_symmetry_weight",mirror["coefficient"])
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
