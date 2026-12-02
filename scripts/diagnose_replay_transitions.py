"""Frozen-policy direct-reset and command-reversal diagnostics; no learning."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse,json,hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import mujoco
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from train_uz05 import TrainingPPO,require_compatible_contract
from uz05.env import UZ05Env
from uz05.model import TerrainSpec,UZ05Model
from uz05.spec import (MOTION_REFINE_STAGES, STANDUP160_STAGES, VX_TRANSIENT_HEIGHT_BAND_M, VX_TRANSIENT_PITCH_BAND_RAD,
                       VX_TRANSIENT_SETTLE_S, env_params_for_stage, precision_rewards_for_stage,
                       vx_transient_band)
def settling_time(values, target, initial, dt, absolute_tolerance, hold_seconds=.25):
    """First entry into a 10%-step/absolute band maintained for at least 0.25s."""
    tolerance=max(absolute_tolerance,.1*abs(target-initial))
    required=int(np.ceil(hold_seconds/dt));run=0
    for index,value in enumerate(values):
        run=run+1 if abs(value-target)<=tolerance else 0
        if run>=required:
            return (index-required+2)*dt
    return None

PROFILES={
 'stand':[(0,0.)],
 'reset_forward':[(0,.5)], 'reset_reverse':[(0,-.5)],
 'switch_forward_reverse':[(0,0),(3,.5),(10,-.5),(17,.5)],
 'switch_reverse_forward':[(0,0),(3,-.5),(10,.5),(17,-.5)],
 'forward_04':[(0,0),(3,.4)],
 'stairs_forward_04':[(0,.4)],
 'stairs_forward_03':[(0,.3)],
 'brake_forward':[(0,0),(3,.5),(12,0)],
 'brake_reverse':[(0,0),(3,-.5),(12,0)],
 'launch_forward_10':[(0,0),(3,1.)],
 'launch_forward_025':[(0,0),(3,.25)],
 'launch_reverse_025':[(0,0),(3,-.25)],
 'launch_forward_050':[(0,0),(3,.5)],
 'launch_reverse_050':[(0,0),(3,-.5)],
 'launch_forward_080':[(0,0),(3,.8)],
 'launch_reverse_080':[(0,0),(3,-.8)],
 'switch_forward_reverse_045':[(0,0),(3,.45),(10,-.45)],
 'switch_reverse_forward_045':[(0,0),(3,-.45),(10,.45)],
 'switch_forward_reverse_080':[(0,0),(3,.8),(10,-.8)],
 'switch_reverse_forward_080':[(0,0),(3,-.8),(10,.8)],
}

def longest_run_seconds(mask, dt):
    longest=run=0
    for yes in mask:
        run=run+1 if yes else 0;longest=max(longest,run)
    return longest*dt


def refresh_current_observation(env):
    """Refresh a command-dependent observation without advancing history time."""
    observation=env._obs(current_action=env.previous_action)
    if env.stage.actor_history_frames<=1:
        return observation
    env._actor_history[-1]=observation[:env._actor_frame_dim].copy()
    stacked=np.concatenate(tuple(env._actor_history))
    return np.concatenate((stacked,observation[env._actor_frame_dim:])).astype(np.float32,copy=False)


def standup_metrics(a, dt, expected_duration_s, grounded):
    """A rise must finish by 3 s and retain five seconds of quiet standing."""
    good = ((abs(a['height']-.27)<=.01) & (abs(a['vx'])<=.02)
            & (abs(a['yaw_rate'])<=.05) & (abs(a['pitch'])<=8.)
            & (abs(a['roll'])<=8.) & (a['body_contact']<.5) & (a['support']>.5))
    run = 0
    rise_s = None
    for index, valid in enumerate(good):
        run = run + 1 if valid else 0
        if run*dt >= .2:
            rise_s = float(a['time'][index])
            break
    complete = bool(a['time'][-1] >= expected_duration_s-dt/2)
    tail = a['time'] > expected_duration_s-5.
    enough = int(tail.sum()) >= round(5./dt)-1
    fraction = float(good[tail].mean()) if tail.any() else 0.
    return dict(initial_body_ground=grounded, rise_time_s=rise_s,
                complete=complete, last5s_standing_fraction=fraction,
                pass_standup=bool(complete and enough and fraction>=.95
                                  and rise_s is not None and (rise_s<=3. if grounded else True)))


def expansion_profiles(speed):
    profiles={'expand_stand':[(0,0.)]}
    for sign,label in ((1,'forward'),(-1,'reverse')):
        profiles[f'expand_recover_{label}']=[(0,0.)]
        profiles[f'expand_steady_{label}']=[(0,0.),(3,sign*.5),(6,sign*speed)]
        profiles[f'expand_stop_{label}']=[(0,0.),(3,sign*.5),(6,sign*speed),(13,sign*.5),(16,0.)]
        profiles[f'expand_low_{label}']=[(0,0.),(3,sign*.25),(9,0.),(17,-sign*.25)]
        # Additional target-change coverage beyond staged acceleration and
        # zero-dwell reversal; training exposure depends on the source stage.
        profiles[f'expand_launch_{label}']=[(0,0.),(3,sign*speed)]
        profiles[f'expand_reversal_{label}']=[(0,0.),(3,sign*.45),(10,-sign*.45)]
        profiles[f'expand_reversal_high_{label}']=[(0,0.),(3,sign*speed),(10,-sign*speed)]
    return profiles


def probe_profiles(speed):
    """Frozen out-of-distribution endpoint probes; never a curriculum gate."""
    profiles={}
    for sign,label in ((1,'forward'),(-1,'reverse')):
        profiles[f'probe_launch_{label}']=[(0,0.),(3,sign*speed)]
        profiles[f'probe_reversal_{label}']=[(0,0.),(3,sign*speed),(10,-sign*speed)]
        profiles[f'probe_stop_{label}']=[(0,0.),(3,sign*speed),(14,0.)]
    return profiles


def transient_windows(a, schedule, dt, slew_rate):
    """Score launch, stop and reversal in one window per speed switch."""
    rows = []
    time = a['time']
    pitch_band = float(np.degrees(VX_TRANSIENT_PITCH_BAND_RAD))
    for before, after in zip(schedule, schedule[1:]):
        start, goal = after[:2]
        initial = before[1]
        if initial == goal:
            continue
        ramp_s = abs(goal-initial)/slew_rate if slew_rate > 0. else 0.
        end = start + ramp_s + VX_TRANSIENT_SETTLE_S
        window = (time > start + 1e-9) & (time <= end + 1e-9)
        vx_band = vx_transient_band(initial, goal)
        endpoint_band = .05*abs(goal) if goal else .02
        row = dict(kind='launch' if initial == 0. else 'stop' if goal == 0. else 'reversal',
                   initial_vx_m_s=initial, target_vx_m_s=goal, start_s=start, end_s=end,
                   complete=bool(time[-1] >= end-dt+1e-9),
                   vx_band_m_s=vx_band, endpoint_band_m_s=endpoint_band,
                   height_band_m=VX_TRANSIENT_HEIGHT_BAND_M, pitch_band_deg=pitch_band,
                   pass_transient=False)
        if window.any():
            reference = a['command'][window]
            vx_error = abs(a['vx'][window]-reference)
            sample_vx_band = np.where(abs(reference-goal) <= 1e-9, endpoint_band, vx_band)
            signed_height_error = a['height'][window]-a['height_target'][window]
            height_error = abs(signed_height_error)
            pitch = abs(a['pitch'][window])
            support = (a['support'][window] > .5) & (a['body_contact'][window] < .5)
            joint = ((vx_error <= sample_vx_band) & (height_error <= VX_TRANSIENT_HEIGHT_BAND_M)
                     & (pitch <= pitch_band) & support)
            tail = window & (time > end-.25+1e-9)
            endpoint_held = bool(tail.sum() >= round(.25/dt)-1 and
                                 np.all(abs(a['vx'][tail]-goal) <= endpoint_band))
            row.update(vx_mae_m_s=float(vx_error.mean()), height_peak_error_m=float(height_error.max()),
                       height_overshoot_peak_m=float(max(0., signed_height_error.max())),
                       height_undershoot_peak_m=float(max(0., -signed_height_error.min())),
                       height_above_band_fraction=float((signed_height_error > VX_TRANSIENT_HEIGHT_BAND_M).mean()),
                       pitch_peak_deg=float(pitch.max()), dual_support_fraction=float(support.mean()),
                       joint_inband_fraction=float(joint.mean()), endpoint_held=endpoint_held)
            row['pass_transient'] = bool(row['complete'] and row['joint_inband_fraction'] >= .90
                                         and endpoint_held)
        rows.append(row)
    return rows


QUALITY_LIMITS={'joint_velocity_rms_rad_s':.07,'joint_target_delta_rms_deg':2.,'leg_length_difference_rms_m':.005}
STANCE_LIMITS={'fore_aft_difference_rms_m':.010,'fore_aft_difference_p95_m':.020}


def quality_profiles(speed):
    """Held-command validation includes 0.8 retention and each new endpoint.

    Hold times deliberately exceed training switches: they test sustained control,
    rather than claim the precise timed schedule was seen during training.
    """
    profiles={'quality_stand':[(0,0.)]}
    magnitudes=(.8,1.2) if speed==1.2 else (.8,1.2,1.5)
    for sign,label in ((1,'forward'),(-1,'reverse')):
        profiles[f'quality_recover_{label}']=[(0,0.)]
        profiles[f'quality_low_{label}']=[(0,0.),(3,sign*.25),(9,0.),(17,-sign*.25)]
        profiles[f'quality_steady_{label}']=[(0,0.),(3,sign*.8),(9,sign*speed)]
        for mag in magnitudes:
            code=f'{round(mag*100):03d}'
            profiles[f'quality_launch_{code}_{label}']=[(0,0.),(3,sign*mag)]
            profiles[f'quality_reversal_{code}_{label}']=[(0,0.),(3,sign*mag),(10,-sign*mag)]
            profiles[f'quality_stop_{code}_{label}']=[(0,0.),(3,sign*mag),(14,0.)]
    return profiles


MOTION_LIMITS={'yaw_relative_band':.05,'yaw_absolute_band_rad_s':.02,
               'joint_inband_fraction':.95,'lateral_velocity_rms_m_s':.05}


def motion_profiles(speed,yaw_rate=.5):
    profiles=quality_profiles(speed)
    for sign,label in ((1,'forward'),(-1,'reverse')):
        for turn,side in ((1,'left'),(-1,'right')):
            yaw=turn*yaw_rate;vx=sign*speed
            for magnitude in (.8,speed):
                profiles[f'arc_hold_{round(magnitude*100):03d}_{label}_{side}']=[(0,0.,0.),(3,sign*magnitude,yaw),(16,0.,0.)]
            profiles[f'arc_switch_{label}_{side}']=[(0,0.,0.),(3,vx,yaw),(10,vx,-yaw),(17,0.,0.)]
            # The vx command is slew-limited to 0.8 m/s^2, so a 2.4 m/s reversal
            # needs 3.0 s just to reach the new setpoint. Ending at 19 s instead
            # of 17 s gives the reversed segment a 14-19 s window that starts one
            # second after the ramp completes, without shortening the first arc.
            profiles[f'arc_reverse_{label}_{side}']=[(0,0.,0.),(3,vx,yaw),(10,-vx,yaw),(19,0.,0.)]
            profiles[f'arc_exit_{label}_{side}']=[(0,0.,0.),(3,vx,yaw),(11,vx,0.),(17,0.,0.)]
    return profiles


def height_tracking_profiles(speed=1.6, yaw_rate=.75):
    """Isolate height steps from launch/turn changes, in both step directions."""
    profiles = {}
    motions = [(0., 0.), (.8, 0.), (-.8, 0.), (speed, 0.), (-speed, 0.)]
    motions += [(0., yaw_rate), (0., -yaw_rate)]  # pure in-place turn: height change while yawing
    motions += [(v, y) for v in (speed, -speed) for y in (yaw_rate, -yaw_rate)]
    for vx, yaw in dict.fromkeys(motions):
        profiles[f'height_v{vx:+g}_y{yaw:+g}'] = [
            (0, 0., 0., .27), (3, vx, yaw, .27),
            (9, vx, yaw, .24), (16, vx, yaw, .30)]
    return profiles


def motion_expansion_profiles():
    """Retained tasks plus signed fast motion, fast yaw and held-motion height changes."""
    profiles=motion_profiles(1.2)
    for sign,label in ((1,'forward'),(-1,'reverse')):
        for speed in (1.6,2.):
            profiles[f'wide_straight_{round(speed*100)}_{label}']=[(0,0.,0.,.27),(3,sign*speed,0.,.27),(16,0.,0.,.27)]
        for turn,side in ((1,'left'),(-1,'right')):
            for speed in (1.2,1.6,2.):
                for height in (.24,.27,.30):
                    profiles[f'wide_arc_{round(speed*100)}_h{round(height*100)}_{label}_{side}']=[
                        (0,0.,0.,.27),(3,sign*speed,turn*1.,height),(16,0.,0.,.27)]
    for turn,side in ((1,'left'),(-1,'right')):
        for height in (.24,.27,.30):
            profiles[f'wide_yaw_h{round(height*100)}_{side}']=[(0,0.,0.,.27),(3,0.,turn*1.,height),(16,0.,0.,.27)]
    for vx,yaw in ((0.,0.),(2.,0.),(-2.,0.),(2.,1.),(2.,-1.),(-2.,1.),(-2.,-1.)):
        profiles[f'wide_height_v{vx:+g}_y{yaw:+g}']=[(0,0.,0.,.27),(3,vx,yaw,.24),(10,vx,yaw,.30),(17,vx,yaw,.27)]
    return profiles


def motion_segment_metrics(a,schedule,dt,current_limit,arc=False,stance_limits=None):
    speed_schedule=[(item[0],item[1]) for item in schedule]
    segments=tracking_segment_metrics(a,speed_schedule,dt,current_limit,True,.005,QUALITY_LIMITS)
    if stance_limits is not None:
        for segment in segments:
            window=segment['last5s']
            segment['stance_alignment_pass']=bool(segment['complete'] and window and all(
                window.get(key) is not None and np.isfinite(window[key]) and window[key]<=limit
                for key,limit in stance_limits.items()))
            segment['progression_pass'] &= segment['stance_alignment_pass']
    for segment,item in zip(segments,schedule):
        yaw=item[2] if len(item)>=3 else 0.
        segment['command_yaw_rate_rad_s']=yaw
        segment['command_height_m']=item[3] if len(item)>=4 else .27
        mask=(a['time']>max(segment['start_s'],segment['end_s']-5.)+1e-9)&(a['time']<=segment['end_s']+1e-9)
        if segment['last5s'] is None:
            segment['combined_tracking_pass']=False
            if arc:segment['progression_pass']=False
            continue
        tolerance=max(MOTION_LIMITS['yaw_absolute_band_rad_s'],abs(yaw)*MOTION_LIMITS['yaw_relative_band'])
        yaw_band=abs(a['yaw_rate'][mask]-yaw)<=tolerance
        speed_band=abs(a['vx'][mask]-segment['command_vx_m_s'])<=segment['speed_tolerance_m_s']
        w=segment['last5s']
        w.update(yaw_rate_mean_rad_s=float(a['yaw_rate'][mask].mean()),
            yaw_rate_mae_rad_s=float(abs(a['yaw_rate'][mask]-yaw).mean()),
            yaw_inband_fraction=float(yaw_band.mean()),
            joint_vx_yaw_inband_fraction=float((yaw_band&speed_band).mean()),
            lateral_velocity_rms_m_s=float(np.sqrt(np.mean(a['body_vy'][mask]**2))))
        segment['combined_tracking_pass']=bool(segment['complete'] and
            w['joint_vx_yaw_inband_fraction']>=MOTION_LIMITS['joint_inband_fraction'] and
            w['lateral_velocity_rms_m_s']<=MOTION_LIMITS['lateral_velocity_rms_m_s'])
        if arc:segment['progression_pass']=segment['progression_pass'] and segment['combined_tracking_pass']
    return segments


def tracking_segment_metrics(a, schedule, dt, current_limit, prioritize_by_speed=False, height_tolerance_m=None, quality_limits=None):
    """Fixed windows separate survival, tracking, and stationary recovery.

    Pitch/COM are measurements, not a sign-based pass/fail criterion. No steady
    metrics are reported for a segment that terminated before its requested end.
    """
    height_reference=a.get('height_target',np.full_like(a['height'],.27))
    def window(mask, goal):
        if not mask.any():return None
        currents=a['wheel_current_samples_a'][mask]
        clipped=abs(currents)>=.99*current_limit
        com=a['com_forward_offset_m'][mask]
        com=com[np.isfinite(com)]
        return dict(vx_mean_m_s=float(a['vx'][mask].mean()),
            vx_mae_m_s=float(abs(a['vx'][mask]-goal).mean()),
            vx_rmse_m_s=float(np.sqrt(np.mean((a['vx'][mask]-goal)**2))),
            pitch_mean_deg=float(a['pitch'][mask].mean()),pitch_rms_deg=float(np.sqrt(np.mean(a['pitch'][mask]**2))),
            pitch_peak_abs_deg=float(abs(a['pitch'][mask]).max()),
            com_offset_mean_m=float(com.mean()) if len(com) else None,
            com_offset_min_max_m=[float(com.min()),float(com.max())] if len(com) else None,
            contact_valid_fraction=float(np.isfinite(a['com_forward_offset_m'][mask]).mean()),
            height_mae_m=float(abs(a['height'][mask]-height_reference[mask]).mean()),
            height_inband_fraction=float(np.mean(abs(a['height'][mask]-height_reference[mask])<=.005)),
            height_peak_error_m=float(abs(a['height'][mask]-height_reference[mask]).max()),
            tilt_rate_rms_rad_s=float(np.sqrt(np.mean(a['tilt_rate_rad_s'][mask]**2))),
            hold_error_peak_m=float(a['hold_error_m'][mask].max()) if goal==0 else None,
            joint_target_delta_rms_deg=(np.degrees(np.sqrt(np.mean(np.diff(np.unwrap(a['raw'][mask],axis=0),axis=0)**2,axis=0))).tolist() if 'raw' in a and mask.sum()>1 else None),
            leg_length_difference_rms_m=(float(np.sqrt(np.mean(np.diff(a['leg_lengths_m'][mask],axis=1)**2))) if 'leg_lengths_m' in a else None),
            leg_length_difference_peak_m=(float(np.max(abs(np.diff(a['leg_lengths_m'][mask],axis=1)))) if 'leg_lengths_m' in a else None),
            leg_length_difference_inband_fraction=(float(np.mean(abs(np.diff(a['leg_lengths_m'][mask],axis=1))<=QUALITY_LIMITS['leg_length_difference_rms_m'])) if 'leg_lengths_m' in a else None),
            leg_length_difference_mean_m=(float(np.mean(np.diff(a['leg_lengths_m'][mask],axis=1))) if 'leg_lengths_m' in a else None),
            fore_aft_difference_rms_m=(float(np.sqrt(np.mean(np.diff(a['fore_aft'][mask],axis=1)**2))) if 'fore_aft' in a else None),
            fore_aft_difference_p95_m=(float(np.percentile(abs(np.diff(a['fore_aft'][mask],axis=1)),95)) if 'fore_aft' in a else None),
            joint_velocity_rms_rad_s=np.sqrt(np.mean(a['joint_velocity'][mask]**2,axis=0)).tolist(),
            joint_velocity_peak_rad_s=abs(a['joint_velocity'][mask]).max(axis=0).tolist(),
            joint_position_span_rad=np.ptp(np.unwrap(a['actual'][mask],axis=0),axis=0).tolist(),
            min_tendon_upper_margin_m=float(a['tendon_upper_margin_m'][mask].min()),
            leg_saturation_fraction=float(a['saturation'][mask].mean()),
            wheel_current_limit_fraction=float(clipped.mean()),
            wheel_current_limit_fraction_left_right=clipped.mean(axis=(0,1)).tolist(),
            wheel_current_limit_longest_left_right_s=[longest_run_seconds(clipped[:,:,j].ravel(),dt/currents.shape[1]) for j in range(2)],
            wheel_current_substep_change_rms_a=np.sqrt(np.mean(np.diff(currents.reshape(-1,2),axis=0)**2,axis=0)).tolist() if currents.shape[0]>1 else None)
    result=[]
    for i,(start,goal) in enumerate(schedule):
        end=schedule[i+1][0] if i+1<len(schedule) else 24.
        mask=(a['time']>start+1e-9)&(a['time']<=end+1e-9)
        complete=bool(a['time'][-1]>=end-1e-9 and not np.any(a['body_contact'][mask]))
        count=int(mask.sum());tol=.02 if goal==0 else .05*abs(goal)
        band=abs(a['vx']-goal)<=tol
        last5=mask&(a['time']>end-5.+1e-9)
        last2=mask&(a['time']>end-2.+1e-9)
        enough=complete and end-start>=5.
        steady=window(last5,goal) if enough else None
        inband=float(band[last5].mean()) if enough else None
        entry=dict(start_s=start,end_s=end,command_vx_m_s=goal,observed_s=count*dt,
            reached=bool(count),complete=complete,survived_5s_after_switch=bool(count*dt>=5.-1e-9 and not np.any(a['body_contact'][mask&(a['time']<=start+5.+1e-9)])),
            speed_tolerance_m_s=tol,
            first_held_0p5s_window_start_s=settling_time(a['vx'][mask],goal,goal,dt,tol,hold_seconds=.5) if count else None,
            longest_inband_s=longest_run_seconds(band[mask],dt),
            last5s_inband_fraction=inband,stable_speed_last5s=bool(enough and inband>=.95),
            entire_segment=window(mask,goal),last5s=steady,last2s=window(last2,goal) if enough else None)
        if i and (goal==0 or goal*schedule[i-1][1]<0):
            incoming=(a['time']>start-1.+1e-9)&(a['time']<=start+1e-9)
            previous=schedule[i-1][1]
            entry['incoming_vx_last1s_mean_m_s']=float(a['vx'][incoming].mean()) if incoming.any() else None
            entry['incoming_5percent_fraction']=float(np.mean(abs(a['vx'][incoming]-previous)<=.05*abs(previous))) if incoming.any() else None
            if goal==0:
                entry['standing_recovered']=bool(entry['stable_speed_last5s'] and steady['height_mae_m']<=.01 and steady['tilt_rate_rms_rad_s']<=.1 and steady['hold_error_peak_m']<=.02)
        if prioritize_by_speed:
            if goal==0:
                entry['priority']='stand_recover'
                passed=bool(enough and entry['stable_speed_last5s'] and steady['height_mae_m']<=.01 and steady['tilt_rate_rms_rad_s']<=.1 and steady['hold_error_peak_m']<=.02)
            elif abs(goal)<.8:
                entry['priority']='transition_stability'
                last=window(mask&(a['time']>end-1.+1e-9),goal)
                # Coarse motion establishment avoids counting immobility as a
                # successful transition; quarter-speed fine precision is not gated.
                passed=bool(complete and count*dt>=1. and last and last['contact_valid_fraction']>=.95 and np.sign(goal)*last['vx_mean_m_s']>=.5*abs(goal))
            else:
                entry['priority']='high_speed_precision'
                passed=bool(entry['stable_speed_last5s'] and steady['contact_valid_fraction']>=.95)
            if height_tolerance_m is not None:
                height_window=steady if enough else window(mask&(a['time']>end-1.+1e-9),goal)
                entry['height_tracking_pass']=bool(complete and height_window and height_window['height_mae_m']<=height_tolerance_m)
                passed=passed and entry['height_tracking_pass']
            if quality_limits is not None:
                quality_window=steady if enough else None
                entry['motion_quality_pass']=bool(complete and quality_window and
                    max(quality_window['joint_velocity_rms_rad_s'])<=quality_limits['joint_velocity_rms_rad_s'] and
                    quality_window['joint_target_delta_rms_deg'] is not None and
                    max(quality_window['joint_target_delta_rms_deg'])<=quality_limits['joint_target_delta_rms_deg'])
                entry['leg_length_pass']=bool(complete and quality_window and
                    quality_window['leg_length_difference_rms_m'] is not None and
                    quality_window['leg_length_difference_rms_m']<=quality_limits['leg_length_difference_rms_m'])
                passed=passed and entry['motion_quality_pass'] and entry['leg_length_pass']
            entry['progression_pass']=passed
        result.append(entry)
    return result

def whole_body_contact_metrics(sim, forward):
    """Whole robot COM versus actual wheel/terrain contacts, world horizontal axis.

    Normal-force weighting gives a support centre on flat terrain, not a complete
    contact wrench or an inverted-pendulum dynamics identity. No-contact is NaN.
    """
    m,d=sim.model,sim.data
    robot=np.flatnonzero(m.body_rootid==sim.chassis_body)
    mass=m.body_mass[robot]
    com=np.sum(d.xipos[robot]*mass[:,None],axis=0)/mass.sum()
    np.testing.assert_allclose(com,d.subtree_com[sim.chassis_body],atol=1e-10,rtol=0)
    if not np.isclose(mass.sum(),m.body_mass.sum()):raise ValueError('COM does not include every robot body')
    mujoco.mj_subtreeVel(m,d)
    weighted=np.zeros((2,3));loads=np.zeros(2);force=np.zeros(6)
    for index in range(d.ncon):
        c=d.contact[index];g1,g2=int(c.geom1),int(c.geom2)
        for side,geom in enumerate(sim.wheel_geoms):
            if geom not in (g1,g2):continue
            other=g2 if g1==geom else g1
            if m.geom_bodyid[other]!=0:continue
            mujoco.mj_contactForce(m,d,index,force)
            normal=max(0.,float(force[0]))
            weighted[side]+=normal*c.pos;loads[side]+=normal
    valid=loads>1e-6
    points=np.full((2,3),np.nan);points[valid]=weighted[valid]/loads[valid,None]
    cop=weighted.sum(axis=0)/loads.sum() if loads.sum()>1e-6 else np.full(3,np.nan)
    midpoint=points[valid].mean(axis=0) if valid.any() else np.full(3,np.nan)
    return dict(com_world_m=com,contact_points_world_m=points,contact_normal_force_n=loads,
        contact_centre_world_m=cop,com_forward_offset_m=float((com-cop)@forward),
        com_contact_midpoint_offset_m=float((com-midpoint)@forward),
        com_offset_left_right_m=(com-points)@forward,
        com_vx_world_m_s=float(d.subtree_linvel[sim.chassis_body]@forward),
        chassis_vx_world_m_s=float(sim.base_lin_vel_world@forward),
        angular_momentum_world_kg_m2_s=d.subtree_angmom[sim.chassis_body].copy())


def stair_support_metrics(sim):
    """Read the same contact definition used by the environment."""
    state=sim.stair_contact_details()
    return {key:state[key] for key in ('stair_top_bearing_n','stair_riser_normal_n',
                                      'stair_body_upward_normal_n')}


def stair_recovery_metrics(a, step_end, radius, dt):
    """Sustained clear top support and a final three-second recovery window."""
    clear=(a['stair_body_contact']<.5)
    upright=(abs(a['pitch'])<=10.)&(abs(a['roll'])<=5.)
    top=np.all(a['stair_top_support']>.5,axis=1)&clear&upright
    top_hold=longest_run_seconds(top,dt)
    beyond=a['base_xy_m'][:,0]>=step_end+radius
    window=a['time']>a['time'][-1]-3.
    enough=bool(a['time'][-1]>=3. and np.all(beyond[window]))
    recovered=clear&upright&(a['support']>.5)&(abs(a['physical_height']-a['height_target'])<=.02)
    fraction=float(recovered[window].mean())
    return dict(clear_upright_top_hold_s=top_hold, stable_top_support_pass=bool(top_hold+1e-9>=.25),
                post_crossing_recovery_s=3.,post_crossing_recovery_fraction=fraction,
                post_crossing_recovery_pass=bool(enough and fraction>=.95))


def summarize_com_launch(a, dt):
    # Exact simulator COM velocity, differentiated on the same fixed world axis.
    acceleration=np.gradient(a['com_vx_world_m_s'],dt)
    a['com_ax_world_m_s2']=acceleration
    moving=a['command']>0
    contact=np.isfinite(a['com_forward_offset_m'])&(a['contact_normal_force_n'].sum(axis=1)>1.)
    supported=moving&contact&(a['body_contact']==0)
    strict=supported&(acceleration>0)
    accelerating=supported&(acceleration>.1)&(a['com_vx_world_m_s']<.95*a['command'])
    backwards=accelerating&(a['pitch']<0)
    condition=backwards&(a['com_forward_offset_m']>0)
    def fraction(mask,denom):return float(mask.sum()/denom.sum()) if denom.any() else None
    idx=np.flatnonzero(condition)
    inband=moving&(a['body_contact']==0)&(abs(a['chassis_vx_world_m_s']-a['command'])<=.05*abs(a['command']))
    run=longest=0
    for yes in inband:
        run=run+1 if yes else 0;longest=max(longest,run)
    # Summarize load saturation at the actuator substep rate, not control averages.
    return dict(scope='forward-command acceleration only; signed tracking and stopping are in segment_metrics',
        acceleration_definition='COM world-axis velocity finite difference; ax>0.1m/s^2, commanded motion, vx<0.95*command, wheel normal force>1N, no body contact',
        pre_body_contact_peak_chassis_vx_m_s=float(a['chassis_vx_world_m_s'][moving&(a['body_contact']==0)].max()) if np.any(moving&(a['body_contact']==0)) else None,
        longest_speed_within_5percent_s=longest*dt,
        strict_positive_acceleration_frames=int(strict.sum()),
        strict_pitch_negative_com_ahead_ax_positive_frames=int(np.sum(strict&(a['pitch']<0)&(a['com_forward_offset_m']>0))),
        acceleration_frames=int(accelerating.sum()),backward_pitch_acceleration_frames=int(backwards.sum()),
        backward_pitch_com_ahead_frames=int(condition.sum()),
        com_ahead_fraction_during_backward_pitch_acceleration=fraction(condition,backwards),
        backward_pitch_com_ahead_intervals_s=[[(c[0]+1)*dt,(c[-1]+1)*dt] for c in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1) if len(c)],
        condition_com_offset_min_max_m=[float(a['com_forward_offset_m'][condition].min()),float(a['com_forward_offset_m'][condition].max())] if condition.any() else None,
        condition_pitch_min_max_deg=[float(a['pitch'][condition].min()),float(a['pitch'][condition].max())] if condition.any() else None,
        contact_valid_fraction=float(contact[moving].mean()) if moving.any() else None,
        leg_saturation_fraction=float(a['saturation'][moving].mean()) if moving.any() else None,
        wheel_saturation_fraction=float(a['wheel_saturation'][moving].mean()) if moving.any() else None,
        joint_peak_velocity_rad_s=np.max(abs(a['joint_velocity'][moving]),axis=0).tolist() if moving.any() else None,
        joint_actual_min_rad=a['actual'][moving].min(axis=0).tolist() if moving.any() else None,
        joint_actual_max_rad=a['actual'][moving].max(axis=0).tolist() if moving.any() else None,
        leg_torque_substep_peak_nm=np.max(abs(a['leg_torque_samples'][moving]),axis=(0,1)).tolist() if moving.any() else None,
        leg_torque_substep_change_rms_nm=np.sqrt(np.mean(np.diff(a['leg_torque_samples'][moving].reshape(-1,4),axis=0)**2,axis=0)).tolist() if moving.sum()>1 else None,
        wheel_torque_substep_change_rms_nm=np.sqrt(np.mean(np.diff(a['wheel_torque_samples'][moving].reshape(-1,2),axis=0)**2,axis=0)).tolist() if moving.sum()>1 else None,
        min_tendon_upper_margin_m=float(a['tendon_upper_margin_m'][moving].min()) if moving.any() else None,
        wheel_torque_peak_nm=np.max(abs(a['wheel_torque_samples'][moving]),axis=(0,1)).tolist() if moving.any() else None)


def wrapped_error(a, b):
    return np.arctan2(np.sin(a-b), np.cos(a-b))


def audit(a):
    t = a['time']; dt = float(np.median(np.diff(t)))
    pitch = a['pitch'] if 'pitch' in a else a['pitch_deg']
    reference = a['pitch_reference_deg'] if 'pitch_reference_deg' in a else a['applied_reference_deg']
    active = abs(reference) > 2.
    # Diagnostic shifts only: positive means comparing a reference to later pitch.
    shifts = []; margin = round(.4/dt)
    indices = np.flatnonzero(active)
    indices = indices[(indices >= margin) & (indices < len(t)-margin)]
    for seconds in (-.4, -.2, -.1, 0., .1, .2, .4):
        shift = round(seconds/dt)
        shifts.append(dict(pitch_delay_s=shift*dt, samples=len(indices),
            rms_error_deg=float(np.sqrt(np.mean((pitch[indices+shift]-reference[indices])**2))) if len(indices) else None))
    chunks = np.split(np.flatnonzero(active), np.flatnonzero(np.diff(np.flatnonzero(active)) > 1)+1)
    # Acceleration from true body vx is an offline longitudinal proxy, not the
    # rotating-frame-corrected sensor acceleration used by the actor.
    acceleration = np.gradient(a['vx'], dt)
    result = dict(frames=len(t), dynamic_frames=int(active.sum()),
        opposite_dynamic_frames=int(np.sum(active & (pitch*np.sign(reference) < -1.))),
        dynamic_intervals_s=[[float(t[c[0]]), float(t[c[-1]])] for c in chunks if len(c)],
        reference_pitch_shift_sweep=shifts,
        longitudinal_acceleration_peak_m_s2=float(abs(acceleration).max()),
        joint_saturation_fraction=float(a['saturation'].mean()))
    for label, lhs, rhs in [('raw_to_filtered', 'raw', 'target'), ('filtered_to_actual', 'target', 'actual')]:
        lhs = 'filtered' if lhs == 'target' and 'target' not in a else lhs
        rhs = 'filtered' if rhs == 'target' and 'target' not in a else rhs
        err = np.degrees(wrapped_error(a[lhs], a[rhs]))
        result[label+'_rms_deg'] = np.sqrt(np.mean(err**2, axis=0)).tolist()
        result[label+'_peak_deg'] = abs(err).max(axis=0).tolist()
        # Separate persistent load-dependent position offset from oscillation;
        # a large RMS alone does not demonstrate dynamic PD lag.
        tail = t > t[-1]-2.
        result[label+'_tail_mean_deg'] = err[tail].mean(axis=0).tolist()
        result[label+'_tail_std_deg'] = err[tail].std(axis=0).tolist()
    height = a['height'] if 'height' in a else a['height_m']
    result['height_error_mae_m'] = float(abs(height-a.get('height_target',.27)).mean())
    result['wheel_stagger_mean_m'] = float((a['stagger'] if 'stagger' in a else a['wheel_stagger_m']).mean())
    return result


class SpeedGate:
    """Consecutive finite samples, correct sign, no mean-error cancellation."""
    def __init__(self, target, dt, hold_s=1., relative_tolerance=.05):
        if not all(np.isfinite(x) for x in (target, dt, hold_s, relative_tolerance)):
            raise ValueError('Gate parameters must be finite')
        if target == 0 or dt <= 0 or hold_s <= 0 or not 0 < relative_tolerance < 1:
            raise ValueError('Invalid gate parameters')
        self.target = target; self.tolerance = abs(target)*relative_tolerance
        self.required = int(np.ceil(hold_s/dt)); self.run = 0

    def update(self, vx):
        self.run = self.run+1 if np.isfinite(vx) and abs(vx-self.target) <= self.tolerance+1e-12 else 0
        return self.run >= self.required


def evaluate_speed_gated_reversal(model, norm, env, sign, seed):
    dt = env.params.control_dt
    obs, _ = env.reset(seed=seed)
    rows = []; goal = None; gate = None; switched_at = None
    initial_ready_at = None; reverse_ready_at = None; status = 'speed_precondition_failed'
    incoming_checks = None
    p = precision_rewards_for_stage(env.stage, env.params)
    # 3s stand, <=10s to qualify the incoming speed, 10s after reversal.
    for step in range(int(np.ceil(23/dt))):
        tm = step*dt
        requested = 0. if tm < 3. else sign*.5 if switched_at is None else -sign*.5
        if requested != goal:
            goal = requested
            env.set_command_target([goal, 0, 0, .27, 0])
            env.command_steps_left = 100000
            obs = env._obs(current_action=env.previous_action)
            if goal: gate = SpeedGate(goal, dt)
        pre_pitch = float(env._coordination_pitch_ref)
        action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
        obs, _, done, truncated, info = env.step(action)
        c = env._previous_control
        omega = env.sim.body_frame(env.sim.base_ang_vel_world)
        actual_pitch_rate = np.cos(info['roll'])*omega[1]-np.sin(info['roll'])*omega[2]
        desired_pitch_rate = np.clip((pre_pitch-env._coordination_applied_pitch)/p.pitch_response_s,
            -p.pitch_rate_limit_rad_s,p.pitch_rate_limit_rad_s)
        vx = float(goal+info['tracking_vx_error'])
        rows.append(dict(time=(step+1)*dt, command=goal, vx=vx,
            pitch_deg=float(np.degrees(info['pitch'])), roll_deg=float(np.degrees(info['roll'])),
            height_m=.27+info['tracking_height_error'],
            heading_error_deg=float(np.degrees(env._heading_error())),
            reference_before_action_deg=float(np.degrees(pre_pitch)),
            applied_reference_deg=float(np.degrees(info.get('coordination_pitch_ref_rad', 0.))),
            next_reference_deg=float(np.degrees(env._coordination_pitch_ref)),
            pitch_rate_rad_s=float(actual_pitch_rate), pitch_rate_target_rad_s=float(desired_pitch_rate),
            raw=c['joint_target_raw'].copy(),
            filtered=c['joint_target'].copy(), actual=env.sim.joint_positions().copy(),
            torque=c['leg_torque'].copy(), saturation=info['joint_saturation_fraction'],
            wheel_stagger_m=info['wheel_stagger_m']))
        elapsed = (step+1)*dt
        if done or truncated:
            status = 'terminated'; break
        if goal:
            ready = gate.update(vx)
            if switched_at is None:
                if ready and elapsed >= 6.:
                    recent = rows[-gate.required:]
                    incoming_checks = dict(
                        pitch=all(abs(r['pitch_deg']) <= 2. for r in recent),
                        roll=all(abs(r['roll_deg']) <= 1. for r in recent),
                        height=all(abs(r['height_m']-.27) <= .005 for r in recent),
                        heading=all(abs(r['heading_error_deg']) <= 3. for r in recent))
                    initial_ready_at = elapsed; switched_at = elapsed
                    status = 'reverse_speed_failed'
                elif elapsed >= 13.: break
            else:
                if ready and reverse_ready_at is None: reverse_ready_at = elapsed
                if elapsed-switched_at >= 10.-1e-9:
                    status = 'speed_pass' if gate.run >= gate.required else 'reverse_speed_failed'
                    break
    a = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    # Full trajectory envelopes plus the final second. These are provisional
    # engineering acceptance limits, explicitly separate from the speed gate.
    tail = a['time'] > a['time'][-1]-1.+1e-9
    limits = dict(steady_pitch_abs_deg=2., steady_roll_abs_deg=1.,
        steady_height_error_m=.005, steady_heading_abs_deg=3.,
        transient_pitch_abs_deg=10., transient_height_min_m=.25, transient_height_max_m=.29,
        dynamic_pitch_error_rms_deg=2., dynamic_opposite_fraction=.05)
    checks = dict(steady_pitch=bool(np.max(abs(a['pitch_deg'][tail])) <= 2.),
        steady_roll=bool(np.max(abs(a['roll_deg'][tail])) <= 1.),
        steady_height=bool(np.max(abs(a['height_m'][tail]-.27)) <= .005),
        steady_heading=bool(np.max(abs(a['heading_error_deg'][tail])) <= 3.))
    # Reset starts above target height; apply the transient envelope to motion.
    moving = a['command'] != 0
    checks['transient_height'] = bool(moving.any() and a['height_m'][moving].min() >= .25 and a['height_m'][moving].max() <= .29)
    checks['transient_pitch'] = bool(moving.any() and np.max(abs(a['pitch_deg'][moving])) <= 10.)
    active = abs(a['applied_reference_deg']) > 2.
    dynamic_rms = float(np.sqrt(np.mean((a['pitch_deg'][active]-a['applied_reference_deg'][active])**2))) if active.any() else None
    opposite = float(np.mean(a['pitch_deg'][active]*np.sign(a['applied_reference_deg'][active]) < -1.)) if active.any() else None
    checks['dynamic_coordination'] = bool(dynamic_rms is not None and dynamic_rms <= 2. and opposite <= .05)
    incoming_end = switched_at if switched_at is not None else a['time'][-1]
    incoming = (a['time'] <= incoming_end+1e-9) & (a['time'] > incoming_end-1.+1e-9)
    summary = dict(seed=seed, direction='forward_reverse' if sign > 0 else 'reverse_forward',
        status=status, accepted=status == 'speed_pass' and all(checks.values()) and bool(incoming_checks) and all(incoming_checks.values()),
        incoming_speed_ready_at_s=initial_ready_at, reversal_at_s=switched_at,
        reverse_speed_ready_at_s=reverse_ready_at,
        reverse_establishment_s=None if reverse_ready_at is None else reverse_ready_at-switched_at,
        incoming_vx_mean_m_s=float(a['vx'][incoming].mean()),
        incoming_height_mean_m=float(a['height_m'][incoming].mean()),
        incoming_pitch_mean_deg=float(a['pitch_deg'][incoming].mean()),
        observed_s=float(a['time'][-1]), termination_reason=info['termination_reason'],
        final_vx_mean_m_s=float(a['vx'][tail].mean()),
        final_height_mean_m=float(a['height_m'][tail].mean()),
        final_pitch_mean_deg=float(a['pitch_deg'][tail].mean()),
        dynamic_reference_frames=int(active.sum()), dynamic_pitch_error_rms_deg=dynamic_rms,
        dynamic_opposite_fraction=opposite,
        provisional_limits=limits, incoming_checks=incoming_checks, checks=checks,
        applied_reference_matches_visible=bool(np.allclose(a['reference_before_action_deg'], a['applied_reference_deg'])))
    return summary, a


def merge_evaluation_parts(parts,profiles,seeds,checkpoint_sha256):
    """Require identical protocols and exactly one result per profile/seed."""
    metadata=None;episodes={};observed_profiles={}
    for part in parts:
        common={k:v for k,v in part.items() if k not in ('episodes','command_profiles')}
        if common.get('checkpoint_sha256')!=checkpoint_sha256:
            raise ValueError('Parallel evaluation checkpoint identity mismatch')
        if metadata is None:metadata=common
        elif common!=metadata:raise ValueError('Parallel evaluation protocol mismatch')
        for name,schedule in part['command_profiles'].items():
            if name in observed_profiles:raise ValueError(f'Duplicate profile shard: {name}')
            observed_profiles[name]=schedule
        for row in part['episodes']:
            key=(row['profile'],row['seed'])
            if key in episodes:raise ValueError(f'Duplicate episode: {key}')
            episodes[key]=row
    # Normalize tuples to the JSON lists stored by workers.
    expected_profiles=json.loads(json.dumps(profiles))
    expected=[(name,seed) for name in profiles for seed in seeds]
    if observed_profiles!=expected_profiles or set(episodes)!=set(expected) or len(expected)!=len(set(expected)):
        raise ValueError('Parallel evaluation has missing or unexpected profile/seed coverage')
    return {**metadata,'command_profiles':expected_profiles,'episodes':[episodes[key] for key in expected]}


def parallel_evaluation(args,profiles):
    """Shard profiles across isolated processes, retaining the exact reset seeds."""
    import shutil,subprocess,sys,tempfile,time
    cores=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    workers=min(args.workers,len(profiles),cores)
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError('Parallel evaluation requires a new or empty output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint=Path(str(args.checkpoint).removesuffix('.zip')+'.zip')
    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    started=time.perf_counter();processes=[];logs=[]
    print(f'[eval] {workers} workers, {len(profiles)*len(args.seeds)} episodes; plots={not args.no_plots}',flush=True)
    with tempfile.TemporaryDirectory(prefix='.workers-',dir=args.output) as folder:
        folder=Path(folder)
        try:
            for index in range(workers):
                log=open(folder/f'worker_{index}.log','w');logs.append(log)
                command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],
                         '--output',str(folder/f'worker_{index}'),'--workers','1',
                         '--profile-shard',str(index),str(workers)]
                processes.append(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT))
            pending=set(range(workers))
            while pending:
                for index in tuple(pending):
                    status=processes[index].poll()
                    if status is None:continue
                    if status:
                        logs[index].flush()
                        error_log=args.output/'evaluation_error.log'
                        shutil.copyfile(folder/f'worker_{index}.log',error_log)
                        raise RuntimeError(f'Evaluation worker {index} failed ({status}); see {error_log}')
                    pending.remove(index)
                    print(f'[eval] completed worker {index+1}/{workers}',flush=True)
                if pending:time.sleep(.1)
            parts=[]
            for index in range(workers):
                output=folder/f'worker_{index}'
                part=json.loads((output/'summary.json').read_text())
                expected={f'{row["profile"]}_{row["seed"]}.npz' for row in part['episodes']}
                if {p.name for p in output.glob('*.npz')}!=expected:
                    raise ValueError('Parallel evaluation trace coverage mismatch')
                parts.append(part)
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=checkpoint_sha256:
                raise ValueError('Checkpoint changed during parallel evaluation')
            result=merge_evaluation_parts(parts,profiles,args.seeds,checkpoint_sha256)
            for index in range(workers):
                for path in (folder/f'worker_{index}').iterdir():
                    if path.suffix in ('.npz','.png'):
                        target=args.output/path.name
                        if target.exists():raise ValueError(f'Duplicate output: {target}')
                        path.replace(target)
            temporary=args.output/'.summary.tmp'
            temporary.write_text(json.dumps(result,indent=2)+'\n')
            temporary.replace(args.output/'summary.json')
        finally:
            for process in processes:
                if process.poll() is None:process.terminate()
            for process in processes:
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            for log in logs:log.close()
    print(f'[eval] complete in {time.perf_counter()-started:.1f}s: {args.output}/summary.json',flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',nargs='?');p.add_argument('--output',type=Path,required=True)
 p.add_argument('--seeds',nargs='+',type=int,default=[62000,62001,62002]);p.add_argument('--profiles',nargs='+',choices=PROFILES,default=[k for k in PROFILES if not k.startswith('launch_')])
 p.add_argument('--record-com',action='store_true',help='Record whole-body COM and actual wheel/terrain support, plus actuator substeps')
 p.add_argument('--standup',choices=['ground','standing'],help='Force the initial state for the standalone zero-speed standup gate')
 p.add_argument('--workers',type=int,default=1,help='Parallel profile workers; seeds, traces and acceptance thresholds are unchanged')
 p.add_argument('--no-plots',action='store_true',help='Save full traces/metrics without rendering PNG diagnostics')
 p.add_argument('--profile-shard',nargs=2,type=int,help=argparse.SUPPRESS)
 p.add_argument('--expand-speed',type=float,choices=[.8,1.,1.25,1.5],help='Generate staged high-speed, low-transition and standing regression profiles')
 p.add_argument('--stance-repair',action='store_true',help='Trained motion envelope (1.2 or 1.6m/s repair stage) plus physical fore/aft stance acceptance')
 p.add_argument('--height-tracking',action='store_true',help='Isolated 0.27/0.24/0.30m steps at held straight/arc commands within the trained envelope')
 p.add_argument('--motion-expand',action='store_true',help='Full signed 2m/s, 1rad/s and 0.24-0.30m height protocol')
 p.add_argument('--motion-speed',type=float,choices=[1.2,1.6],help='Combined vx/yaw arc tracking plus retained quality regressions')
 p.add_argument('--arc-yaw-rate',type=float,default=.5,help='Steady arc yaw command used by the motion profiles')
 p.add_argument('--quality-speed',type=float,choices=[1.2,1.5],help='Noise-on motion-quality acceptance including 0.8m/s retention')
 p.add_argument('--probe-speed',type=float,help='Frozen diagnostic launch/reversal/stop endpoints; may exceed training range, not graduation evidence')
 p.add_argument('--probe-slew-rate',type=float,help='Diagnostic vx reference acceleration override only; checkpoint/controller untouched')
 p.add_argument('--noise-scale',type=float,default=1.,help='Observation-noise multiplier for controlled diagnostics; 0 disables noise')
 p.add_argument('--priority-by-speed',action='store_true',help='Grade high-speed precision, low-speed transition stability, and zero-speed recovery separately')
 p.add_argument('--domain-randomization',action='store_true',help='Enable training physical randomization; pushes remain disabled')
 p.add_argument('--training-actuator-delay',action='store_true',help='Use the randomized delay range stored in the checkpoint contract')
 p.add_argument('--fall-only',action='store_true',help='Match keyboard replay: stop only on tilt/body-contact/height failure or time limit')
 p.add_argument('--no-target-filter',action='store_true')
 p.add_argument('--flat-terrain',action='store_true',help='Replace only the physical terrain with a flat floor; retain checkpoint stage and observation/action contract')
 p.add_argument('--speed-gated',action='store_true',help='Reverse only after +/-0.5 m/s within 5%% continuously for 1s')
 p.add_argument('--audit-traces',type=Path,help='Audit existing transition NPZs without simulation')
 args=p.parse_args();torch.set_num_threads(1)
 if args.training_actuator_delay and not args.domain_randomization:
  p.error('--training-actuator-delay requires --domain-randomization')
 if args.workers<1:p.error('--workers must be positive')
 if args.workers>1 and (args.speed_gated or args.audit_traces):p.error('Parallel workers apply to fixed profile evaluations')
 if args.stance_repair:
  if args.motion_speed or args.motion_expand or args.quality_speed or args.expand_speed or args.probe_speed or args.probe_slew_rate or args.speed_gated:
   p.error('--stance-repair uses its own fixed motion protocol')
  # The repair protocol follows the trained envelope instead of assuming
  # 1.2 m/s, so a widened refinement stage is judged on its own domain.
  repair_stage=''
  if args.checkpoint:
   repair_stage=json.loads(Path(args.checkpoint.removesuffix('.zip')+'_contract.json').read_text())['stage']
  from uz05.spec import STAGE_BY_NAME
  args.motion_speed=min(abs(v) for v in STAGE_BY_NAME[repair_stage].vx_range) if repair_stage else 1.2
  args.arc_yaw_rate=.75 if args.motion_speed==1.6 else .5
 motion=bool(args.motion_speed or args.motion_expand)
 if args.motion_expand:
  if args.motion_speed or args.quality_speed or args.expand_speed or args.probe_speed or args.probe_slew_rate or args.speed_gated or args.no_target_filter or args.fall_only or args.noise_scale!=1.:
   p.error('--motion-expand requires original noise, reference, filters and terminations')
  generated=motion_expansion_profiles();PROFILES.update(generated)
  args.profiles=list(generated);args.record_com=True;args.priority_by_speed=True
 if args.motion_speed:
  if args.quality_speed or args.expand_speed or args.probe_speed or args.probe_slew_rate or args.speed_gated or args.no_target_filter or args.fall_only or args.noise_scale!=1.:
   p.error('--motion-speed requires the original noise, reference, actuator filters and terminations')
  generated=motion_profiles(args.motion_speed,args.arc_yaw_rate);PROFILES.update(generated)
  args.profiles=list(generated);args.record_com=True;args.priority_by_speed=True
 if args.quality_speed:
  if args.expand_speed or args.probe_speed or args.probe_slew_rate or args.speed_gated or args.no_target_filter or args.fall_only or args.noise_scale!=1.:
   p.error('--quality-speed requires the trained reference, noise, filters and all terminations')
  generated=quality_profiles(args.quality_speed);PROFILES.update(generated)
  args.profiles=list(generated);args.record_com=True;args.priority_by_speed=True
 if args.probe_speed is not None:
  if args.expand_speed or args.speed_gated:p.error('--probe-speed is a separate diagnostic protocol')
  if not np.isfinite(args.probe_speed) or args.probe_speed<=0:p.error('--probe-speed must be finite and positive')
  generated=probe_profiles(args.probe_speed);PROFILES.update(generated)
  args.profiles=list(generated);args.record_com=True;args.priority_by_speed=True
 if not np.isfinite(args.noise_scale) or args.noise_scale<0:p.error('--noise-scale must be finite and nonnegative')
 if args.probe_slew_rate is not None and (not np.isfinite(args.probe_slew_rate) or args.probe_slew_rate<=0):p.error('--probe-slew-rate must be finite and positive')
 if args.expand_speed:
  generated=expansion_profiles(args.expand_speed);PROFILES.update(generated)
  args.profiles=list(generated);args.record_com=True;args.priority_by_speed=True
 if args.priority_by_speed and not args.record_com:p.error('--priority-by-speed requires --record-com')
 if args.speed_gated and args.expand_speed:p.error('--speed-gated and --expand-speed are separate protocols')
 if args.audit_traces:
  if args.checkpoint or args.speed_gated:p.error('--audit-traces is offline; do not pass checkpoint or --speed-gated')
  traces=sorted(args.audit_traces.glob('*.npz'))
  if not traces:p.error('No transition NPZs found')
  audits={}
  for path in traces:
   with np.load(path) as waves:audits[path.stem]=audit(waves)
  args.output.mkdir(parents=True,exist_ok=True)
  (args.output/'waveform_audit.json').write_text(json.dumps(audits,indent=2)+'\n')
  print(f'Audited {len(audits)} traces');return
 if not args.checkpoint:p.error('checkpoint required for simulation')
 if args.speed_gated and args.no_target_filter:p.error('Speed acceptance requires original actuator filters')
 cp=args.checkpoint.removesuffix('.zip');contract=json.loads(Path(cp+'_contract.json').read_text());stage=contract['stage'];require_compatible_contract(Path(cp),stage)
 if args.standup:
  if stage not in ('joint_tracking_phase_standup',*STANDUP160_STAGES) or args.profiles!=['stand'] or args.workers!=1 or args.fall_only or args.no_target_filter or args.noise_scale!=1. or args.speed_gated or args.stance_repair or args.height_tracking or motion:
   p.error('--standup requires the standup stage, --profiles stand, one worker and original noise/terminations/filters')
  args.record_com=True
 if args.height_tracking:
  if args.stance_repair or motion or args.quality_speed or args.expand_speed or args.probe_speed or args.probe_slew_rate or args.speed_gated or args.no_target_filter or args.fall_only or args.noise_scale!=1.:
   p.error('--height-tracking uses original noise, physics and reference with its own held-motion protocol')
  from uz05.spec import STAGE_BY_NAME
  trained=STAGE_BY_NAME[stage]
  if trained.base_height_range[0]>.24 or trained.base_height_range[1]<.30:
   p.error('--height-tracking requires a trained 0.24-0.30m command range')
  generated=height_tracking_profiles(min(abs(v) for v in trained.vx_range),min(abs(v) for v in trained.yaw_range))
  PROFILES.update(generated);args.profiles=list(generated)
  args.record_com=True;args.priority_by_speed=True;motion=True
 repair_stages=('joint_tracking_phase_stance_repair120',*MOTION_REFINE_STAGES.values())
 if args.stance_repair and stage not in repair_stages:p.error('--stance-repair requires its trained repair stage')
 stairs_stages=tuple(stage for key,stage in MOTION_REFINE_STAGES.items()
                     if key.startswith('stairs_memory4'))
 stairs_profile=(args.profiles in (['stairs_forward_04'],['stairs_forward_03']))
 if stairs_profile and stage not in stairs_stages:p.error('--profiles stairs_forward_04 requires a stairs_memory4 checkpoint')
 if stage in repair_stages and not (args.stance_repair or args.height_tracking or args.standup or args.flat_terrain or (stage in stairs_stages and stairs_profile)):
  p.error('Use a task-matched evaluation profile for the repair stage')
 if args.motion_expand and stage!='joint_tracking_phase_motion_expand200':p.error('--motion-expand requires its trained expansion stage')
 if args.motion_speed and stage not in ('joint_tracking_phase_motion_noise120','joint_tracking_phase_motion_support120','joint_tracking_phase_stance_repair120',*MOTION_REFINE_STAGES.values()):
  p.error('--motion-speed requires a trained motion-noise or motion-support stage')
 if args.quality_speed and stage not in ('joint_tracking_phase_speed_quality'+str(round(args.quality_speed*100)),
     'joint_tracking_phase_speed_quality_repair'+str(round(args.quality_speed*100))):
  p.error('--quality-speed must match the trained quality stage')
 if args.profile_shard:
  index,count=args.profile_shard
  if args.workers!=1 or not 0<=index<count<=len(args.profiles):p.error('Invalid internal profile shard')
  args.profiles=args.profiles[index::count]
 if args.workers>1:
  parallel_evaluation(args,{name:PROFILES[name] for name in args.profiles});return
 if (args.output/'summary.json').exists():raise RuntimeError('Use a new output directory')
 args.output.mkdir(parents=True,exist_ok=True)
 params=env_params_for_stage(stage);params.domain_randomization.enabled=args.domain_randomization;params.robust.pushes_enabled=False
 if args.training_actuator_delay:
  delay=contract.get('environment_config',{}).get('domain_randomization',{}).get('actuator_delay_steps')
  if (not isinstance(delay,list) or len(delay)!=2
      or any(type(step) is not int for step in delay) or not 0<=delay[0]<=delay[1]):
   p.error('Checkpoint contract lacks a valid actuator delay range')
  params.domain_randomization.actuator_delay_steps=tuple(delay)
 if args.noise_scale!=1.:params.estimation.noise_scale=(args.noise_scale,args.noise_scale)
 if args.no_target_filter:params.wheel.target_lpf_hz=0
 e=UZ05Env(stage,params=params)
 if args.flat_terrain:
  # Keep the checkpoint's observation/action stage intact while removing only
  # the physical obstacle for locomotion-retention screening.
  e.stage=replace(e.stage,terrain='flat',terrain_num_steps=0)
  e.sim=UZ05Model(TerrainSpec(kind='flat'))
  e._nominal_model=e.sim.nominal()
 if args.standup:
  e.stage=replace(e.stage,init_body_ground_probability=1. if args.standup=='ground' else 0.)
 elif stage in STANDUP160_STAGES:
  # Retention gates use exactly the source reset distribution. Ground starts
  # have a separate explicit gate, never a hidden random subset of motion tests.
  e.stage=replace(e.stage,init_body_ground_probability=0.)
 if args.probe_slew_rate is not None:
  if e.stage.command_slew_rate_m_s2<=0:p.error('--probe-slew-rate requires an existing shared smooth reference')
  e.stage=replace(e.stage,command_slew_rate_m_s2=args.probe_slew_rate)
 if args.no_target_filter:e.actuators.joint_target_lpf_hz=0
 model=TrainingPPO.load(cp,device='cpu');norm=VecNormalize.load(cp+'_vecnormalize.pkl',DummyVecEnv([lambda:e]));norm.training=False;norm.norm_reward=False
 if args.speed_gated:
  e.stage=replace(e.stage,episode_steps=int(np.ceil(24/params.control_dt)),moving_start_probability=0.)
  results=[]
  try:
   for sign in (1,-1):
    for seed in args.seeds:
     result,waves=evaluate_speed_gated_reversal(model,norm,e,sign,seed);results.append(result)
     np.savez_compressed(args.output/f"{result['direction']}_{seed}.npz",**waves)
     print(json.dumps(result),flush=True)
  finally:norm.close()
  (args.output/'summary.json').write_text(json.dumps(dict(checkpoint=cp,noise=args.noise_scale!=0,noise_scale=args.noise_scale,pushes=False,
    diagnostic_slew_override=args.probe_slew_rate,
    domain_randomization=args.domain_randomization,
    actuator_delay_steps=(list(params.domain_randomization.actuator_delay_steps) if args.domain_randomization else [0,0]),
    protocol='3s stand; incoming +/-0.5 within 5% continuously for 1s after >=3s launch; 10s deadline; reverse for 10s; final 1s must meet same speed band',
    results=results),indent=2)+'\n')
  return
 rows=[]
 try:
  for name in args.profiles:
   schedule=PROFILES[name]
   speed_schedule=[(item[0],item[1]) for item in schedule]
   for seed in args.seeds:
    obs,_=e.reset(seed=seed);records=[];last=None
    forward=np.array([np.cos(e.nominal_yaw),np.sin(e.nominal_yaw),0.])
    if name.startswith(('expand_recover_','quality_recover_')):
     e.set_command_target([0,0,0,.27,0]);e.command_steps_left=10000
     refresh_current_observation(e)  # capture the stationary anchor first
     offset=.08 if name.endswith('forward') else -.08
     e.hold_xy=e.nominal_xy+offset*forward[:2]
     obs=refresh_current_observation(e)
    for step in range(e.stage.episode_steps):
     tm=step*params.control_dt;requested=next(item for item in reversed(schedule) if tm>=item[0])
     goal=requested[1];yaw_goal=requested[2] if len(requested)>=3 else 0.;height_goal=requested[3] if len(requested)>=4 else .27
     if (goal,yaw_goal,height_goal)!=last:
      e.set_command_target([goal,0,yaw_goal,height_goal,0]);e.command_steps_left=10000
      obs=refresh_current_observation(e);last=(goal,yaw_goal,height_goal)
     applied_vx=float(e.command[0]);applied_yaw=float(e.command[2])
     action,_=model.predict(norm.normalize_obs(obs),deterministic=True)
     obs,step_reward,done,trunc,info=e.step(action);c=e._previous_control;s=e._support_diag
     records.append(dict(time=(step+1)*params.control_dt,command=applied_vx,command_target=goal,vx=info['tracking_vx_error']+applied_vx,
      yaw_rate=float(e.sim.body_frame(e.sim.base_ang_vel_world)[2]),body_vy=float(e.sim.body_frame(e.sim.base_lin_vel_world)[1]),
      command_yaw_rate=applied_yaw,command_yaw_target=yaw_goal,base_xy_m=e.sim.base_pos[:2].copy(),
      height=height_goal+info['tracking_height_error'],height_target=height_goal,pitch=np.degrees(info['pitch']),roll=np.degrees(info['roll']),
      reward_height=info['reward_base_height_m'],
      physical_height=float(e.sim.base_pos[2]-e.sim.terrain_surface_height(
          e.sim.base_pos[0],e.sim.base_pos[1])),
      reward_stair_body_contact=info['reward_terms'].get('stair_body_contact',0.),
      stair_load_elapsed_s=info['stair_load_elapsed_s'],stair_load_anomaly=info['stair_load_anomaly'],
      stair_load_landing_grace=info['stair_load_landing_grace'],
      stair_load_baseline=info['stair_load_baseline'],stair_load_threshold=info['stair_load_threshold'],
      pitch_reference_deg=np.degrees(info.get('coordination_pitch_ref_rad',0.)),
      accel_reference=info.get('coordination_accel_ref_m_s2',0.),
      actual=e.sim.joint_positions().copy(),raw=c['joint_target_raw'].copy(),target=c['joint_target'].copy(),
      wheel_target_raw_rad_s=c['wheel_target_raw'].copy(),wheel_target_rad_s=c['wheel_target'].copy(),
      wheel_actual_rad_s=e.sim.wheel_velocities().copy(),
      leg_lengths_m=e.sim.leg_lengths().copy(),
      torque=c['leg_torque'].copy(),demand=c['leg_torque_demand'].copy(),
      saturation=info['joint_saturation_fraction'],support=info['wheel_dual_support'],
      stagger=s['wheel_stagger_m'],drop_difference=s['leg_drop_difference_m'],
      fore_aft=[s['wheel_fore_aft_left_m'],s['wheel_fore_aft_right_m']]))
     if stage in stairs_stages:
      wheel_step,wheel_top,body_step=e.sim.stair_contact_state()
      records[-1].update(stair_wheel_contact=wheel_step,stair_top_support=wheel_top,
                         stair_body_contact=body_step,
                         stair_wheel_centers_m=e.sim.data.site_xpos[e.sim.wheel_sites].copy())
     if args.standup:
      records[-1].update(wheel_support_lift_from_tilt_m=e.sim.wheel_support_lift_from_tilt(),
                         leg_drop_body_m=[s['leg_drop_left_m'],s['leg_drop_right_m']])
     if args.record_com:
      records[-1].update(reward_total=step_reward,
        closure_error_m=float(np.max(e.sim.reset_projector.errors(e.sim.data))),
        base_world_m=e.sim.base_pos.copy(),base_quat_wxyz=e.sim.base_quat.copy(),
        hip_centers_world_m=e.sim.data.site_xpos[e.sim.hip_sites].copy(),
        **{f'reward_term_{key}':float(value) for key,value in
           {'stair_climb_progress':0.,**info['reward_terms']}.items()},
        **stair_support_metrics(e.sim))
      currents=c.get('motor_wheel_current_samples',c['wheel_current'][None,:])
      records[-1].update(**whole_body_contact_metrics(e.sim,forward),joint_velocity=e.sim.joint_velocities().copy(),
        wheel_torque_samples=e.actuators.wheel.torque_from_current(currents),
        wheel_integral_current_samples_a=c.get('motor_wheel_integral_current_samples',
                                               c['wheel_integral_current'][None,:]),
        leg_torque_samples=c.get('motor_leg_torque_samples',c['leg_torque'][None,:]),
        wheel_saturation=info['wheel_saturation_fraction'],body_contact=info['body_contact'],wheel_current_samples_a=currents,
        tilt_rate_rad_s=float(np.linalg.norm(e.sim.body_frame(e.sim.base_ang_vel_world)[:2])),hold_error_m=info['hold_planar_error_m'],
        tendon_upper_margin_m=float(np.min(e.sim.model.tendon_range[e.sim.model.tendon_limited.astype(bool),1]-e.sim.data.ten_length[e.sim.model.tendon_limited.astype(bool)])))
     fallen=bool({'tilt_limit','body_contact','height_limit'} & set(info['termination_reason'].split(', ')))
     if trunc or (fallen if args.fall_only else done):break
    a={k:np.array([v[k] for v in records]) for k in records[0]};t=a['time'];tail=t>max(0,float(t[-1])-2)
    lag=wrapped_error(a['target'],a['actual'])
    row=dict(profile=name,seed=seed,survival_s=float(t[-1]),reason=info['termination_reason'],
      steady_vx=float(a['vx'][tail].mean()),height_mean_m=float(a['height'][tail].mean()),
      pitch_rms_deg=float(np.sqrt((a['pitch'][tail]**2).mean())),roll_rms_deg=float(np.sqrt((a['roll'][tail]**2).mean())),
      torque_abs_mean_nm=abs(a['torque']).mean(0).tolist(),torque_abs_peak_nm=abs(a['torque']).max(0).tolist(),
      joint_lag_rms_deg=np.degrees(np.sqrt((lag**2).mean(0))).tolist(),saturation=float(a['saturation'].mean()),
      drop_difference_rms_mm=float(np.sqrt((a['drop_difference'][tail]**2).mean())*1000),
      stagger_mean_mm=float(a['stagger'][tail].mean()*1000),segments=[])
    for i,(start,goal) in enumerate(speed_schedule):
     end=speed_schedule[i+1][0] if i+1<len(schedule) else 24
     complete=bool(t[-1]>=end-1e-8);m=(t>max(start,end-2))&(t<=end)
     gate_mask=(t>max(start,end-5.))&(t<=end)
     target_band=.02 if abs(goal)<.01 else .05*abs(goal)
     gate_fraction=float(np.mean(abs(a['vx'][gate_mask]-goal)<=target_band)) if complete and gate_mask.any() else None
     row['segments'].append(dict(start=start,end=end,goal=goal,complete=complete,
       vx=float(a['vx'][m].mean()) if complete and m.any() else None,
       last5s_vx_mae_m_s=float(abs(a['vx'][gate_mask]-goal).mean()) if complete and gate_mask.any() else None,
       last5s_inband_fraction=gate_fraction,
       tracking_gate_pass=bool(complete and gate_fraction is not None and gate_fraction>=.95)))
    moving_segments=[x for x in row['segments'] if abs(x['goal'])>.01]
    row['positive_translation_gate_pass']=bool(moving_segments and all(x['tracking_gate_pass'] for x in moving_segments))
    if stage in stairs_stages:
     wheel_step=a['stair_wheel_contact'];wheel_top=a['stair_top_support']
     both_top=np.all(wheel_top>.5,axis=1)
     step_end=e.stage.terrain_start_x_m+e.stage.terrain_step_depth_m*e.stage.terrain_num_steps
     recovery=stair_recovery_metrics(a,step_end,params.robot.wheel_radius,params.control_dt)
     row['stair_traversal']={
      'step_start_x_m':float(e.stage.terrain_start_x_m),
      'step_end_x_m':float(step_end),
      'base_x_max_m':float(a['base_xy_m'][:,0].max()),
      'base_x_final_m':float(a['base_xy_m'][-1,0]),
      'first_wheel_step_contact_s':float(a['time'][np.flatnonzero(wheel_step.max(axis=1)>.5)[0]]) if np.any(wheel_step>.5) else None,
      'first_wheel_top_support_s':float(a['time'][np.flatnonzero(wheel_top.max(axis=1)>.5)[0]]) if np.any(wheel_top>.5) else None,
      'both_wheels_top_support_s':float(both_top.sum()*params.control_dt),
      'body_step_contact_s':float((a['stair_body_contact']>.5).sum()*params.control_dt),
      'positive_translation_gate_pass':row['positive_translation_gate_pass'],
      **recovery,
      'traversal_pass':bool(row['reason']=='time_limit' and
          recovery['stable_top_support_pass'] and recovery['post_crossing_recovery_pass']
          and row['positive_translation_gate_pass'])}
    if args.record_com:
     row['dynamic_balance']=summarize_com_launch(a,params.control_dt)
     jids=[int(np.flatnonzero(e.sim.model.jnt_qposadr==adr)[0]) for adr in e.sim.hip_qpos_adr]
     row['dynamic_balance']['joint_position_limited']=e.sim.model.jnt_limited[jids].astype(bool).tolist()
     row['segment_metrics']=tracking_segment_metrics(a,speed_schedule,params.control_dt,e.actuators.wheel.params.current_limit_a,args.priority_by_speed,
         height_tolerance_m=.005 if e.stage.command_slew_rate_m_s2>0 else None,
         quality_limits=QUALITY_LIMITS if args.quality_speed else None)
     if motion:row['segment_metrics']=motion_segment_metrics(a,schedule,params.control_dt,e.actuators.wheel.params.current_limit_a,arc=args.motion_expand or args.height_tracking or name.startswith('arc_'),stance_limits=STANCE_LIMITS if args.stance_repair or args.height_tracking else None)
     if args.height_tracking:
      for segment in row['segment_metrics']:
       window=segment['last5s']
       segment['height_tracking_pass']=bool(segment['complete'] and window and window['height_inband_fraction']>=.95)
       segment['progression_pass'] &= segment['height_tracking_pass']
    if args.standup:
     row['standup']=standup_metrics(a,params.control_dt,e.stage.episode_steps*params.control_dt,args.standup=='ground')
    if args.probe_speed is not None:
     row['transient_windows']=transient_windows(a,schedule,params.control_dt,e.stage.command_slew_rate_m_s2)
    rows.append(row);np.savez_compressed(args.output/f'{name}_{seed}.npz',**a)
    print(json.dumps(row),flush=True)
    if args.no_plots or seed!=args.seeds[0]:continue
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if args.record_com:
     fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
     axes[0].plot(t,a['pitch'],label='chassis Pitch');axes[0].set_ylabel('Pitch (deg)')
     axes[1].plot(t,1000*a['com_forward_offset_m'],label='COM - force-weighted contact centre')
     axes[1].plot(t,1000*a['com_contact_midpoint_offset_m'],ls='--',alpha=.6,label='COM - contact midpoint');axes[1].set_ylabel('Forward COM offset (mm)')
     if motion:
      axes[2].plot(t,a['vx'],label='body forward speed');axes[2].plot(t,a['command'],ls='--',label='body vx reference')
      axes[1].set_ylabel('COM offset, initial axis (mm)')
     else:
      axes[2].plot(t,a['chassis_vx_world_m_s'],label='chassis forward speed')
      axes[2].plot(t,a['com_vx_world_m_s'],label='whole COM forward speed');axes[2].plot(t,a['command'],ls='--',label='command')
     axes[2].set_ylabel('Speed (m/s)')
     for ax in axes:
      ax.axhline(0,color='gray',lw=.7)
      for switch,*_ in schedule[1:]:ax.axvline(switch,color='gray',ls=':')
      ax.grid(alpha=.2);ax.legend(fontsize=8)
     axes[-1].set_xlabel('Time (s)');fig.suptitle(f'{name}, seed={seed}: frozen PPO, actual terrain contacts')
     fig.savefig(args.output/f'{name}_{seed}_com.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(7 if args.record_com else 6,1,figsize=(12,17 if args.record_com else 15),sharex=True,layout='constrained')
    axes[0].plot(t,a['command'],label='command vx');axes[0].plot(t,a['vx'],label='actual vx');axes[0].set_ylabel('m/s')
    axes[0].plot(t,a['command_target'],ls=':',label='requested endpoint vx')
    if motion:
     yaw_axis=axes[0].twinx();yaw_axis.plot(t,a['yaw_rate'],color='C2',alpha=.6,label='yaw actual')
     yaw_axis.plot(t,a['command_yaw_target'],color='C2',ls=':',label='yaw requested')
     yaw_axis.set_ylabel('Yaw rate (rad/s)');yaw_axis.legend(loc='upper right',fontsize=8)
    for j in range(4):
     ax=axes[1+j//2];color=f'C{j%2}'
     ax.plot(t,np.degrees(a['raw'][:,j]),ls=':',alpha=.5,color=color,label=f'J{j} raw')
     ax.plot(t,np.degrees(a['target'][:,j]),ls='--',color=color,label=f'J{j} filtered')
     ax.plot(t,np.degrees(a['actual'][:,j]),color=color,label=f'J{j} actual');ax.set_ylabel('deg')
     if args.record_com:
      substeps=a['leg_torque_samples'].shape[1]
      motor_t=(t[:,None]+(np.arange(substeps)+1)*params.control_dt/substeps-params.control_dt).ravel()
      axes[3].plot(motor_t,a['leg_torque_samples'][:,:,j].ravel(),lw=.7,label=f'J{j}')
     else:axes[3].plot(t,a['torque'][:,j],label=f'J{j}')
    axes[3].axhline(20,color='gray',ls=':');axes[3].axhline(-20,color='gray',ls=':');axes[3].set_ylabel('Torque Nm')
    axes[4].plot(t,a['height'],label='height');axes[4].plot(t,a['height_target'],ls='--',label='target');axes[4].set_ylabel('m')
    axes[5].plot(t,1000*a['drop_difference'],label='leg drop R-L');axes[5].plot(t,1000*a['stagger'],label='wheel stagger');axes[5].set_ylabel('mm')
    if args.record_com:
     for j in range(2):axes[6].plot(motor_t,a['wheel_torque_samples'][:,:,j].ravel(),lw=.7,label=f'wheel {j}')
     axes[6].set_ylabel('Wheel torque (Nm)')
    for ax in axes:ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
    axes[-1].set_xlabel('Time (s)');fig.suptitle(f'{name} seed {seed} | no target filters: {args.no_target_filter}')
    fig.savefig(args.output/f'{name}_{seed}.png',dpi=120);plt.close(fig)
 finally:norm.close()
 (args.output/'summary.json').write_text(json.dumps(dict(checkpoint=cp,nominal=not args.domain_randomization,noise=args.noise_scale!=0,noise_scale=args.noise_scale,pushes=False,fall_only=args.fall_only,terrain_override='flat' if args.flat_terrain else None,
   probe_speed=args.probe_speed,diagnostic_slew_override=args.probe_slew_rate,
   actuator_delay_steps=(list(params.domain_randomization.actuator_delay_steps) if args.domain_randomization else [0,0]),
   stair_acceptance_schema='normal_top_clear_recovery_v2' if stage in stairs_stages else None,
   checkpoint_sha256=hashlib.sha256(Path(cp+'.zip').read_bytes()).hexdigest(),
   model_xml_sha256=contract['model_xml_sha256'],diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
   control_dt_s=params.control_dt,motor_dt_s=float(e.sim.model.opt.timestep),
   seeds=args.seeds,wheel_current_limit_a=params.wheel.current_limit_a,
   training_objective=contract.get('training_objective') if motion else None,
   stance_repair=args.stance_repair,stance_limits=STANCE_LIMITS if args.stance_repair or args.height_tracking else None,
   height_tracking=args.height_tracking,
   motion_speed=(min(abs(v) for v in e.stage.vx_range) if args.height_tracking else 2. if args.motion_expand else args.motion_speed),motion_expansion=args.motion_expand,motion_limits=MOTION_LIMITS if motion else None,
   arc_yaw_rate=(min(abs(v) for v in e.stage.yaw_range) if args.height_tracking else args.arc_yaw_rate if args.motion_speed else None),
   quality_speed=args.quality_speed,quality_limits=QUALITY_LIMITS if args.quality_speed or args.motion_speed or args.motion_expand or args.height_tracking else None,
   trained_stage=stage,
   expand_speed=args.expand_speed or args.quality_speed or args.motion_speed or (min(abs(v) for v in e.stage.vx_range) if args.height_tracking else 2. if args.motion_expand else None),priority_by_speed=args.priority_by_speed,
   command_reference={'vx_slew_rate_m_s2':e.stage.command_slew_rate_m_s2,
      **({'height_range_m':list(e.stage.base_height_range),'height_nominal_m':.27} if args.motion_expand or args.height_tracking else {'height_target_m':.27}),
      **({'yaw_slew_rate_rad_s2':e.stage.yaw_slew_rate_rad_s2} if e.stage.yaw_slew_rate_rad_s2>0 else {})},
   height_tolerance_m=.005 if e.stage.command_slew_rate_m_s2>0 else None,
   expansion_recovery='zero command, hold target shifted +/-0.08m along initial heading; no physical displacement or force' if args.expand_speed or args.quality_speed or args.motion_speed or args.motion_expand else None,
   schedule_exposure='Quality validation holds commands longer than training; command magnitudes and smoothed launch/reversal/stop task types are trained' if args.quality_speed or args.motion_speed or args.motion_expand else None,
   combined_tracking_criteria='Arc segments: >=95% same last5s samples satisfy both vx and yaw bands; body lateral RMS<=0.05m/s; retained quality limits unchanged' if motion else None,
   progression_criteria='>=0.8: 95% last5s in 5% speed band and contact coverage>=95%; 0<|vx_cmd|<0.8: survive complete transition, final1s correct direction and >=half commanded speed, contact>=95%, no fine precision gate; zero: full5s standing/recovery criteria. Initial 3s settling is not a graduation segment.',
   tracking_criteria='motion: 5% signed command band; stop: |vx|<=0.02m/s; >=95% last5s samples in band and full segment survival. Standing recovery additionally height MAE<=0.01m, tilt-rate RMS<=0.1rad/s, hold position peak<=0.02m in last5s. Pitch/COM sign is descriptive only.',
   com_definition='mass-weighted all robot body inertial COMs, checked against chassis subtree COM',
   contact_definition='actual wheel/terrain contact positions, normal-force-weighted centre; no contact -> NaN; excludes body-contact frames from acceleration statistics',
   forward_axis='fixed world-horizontal initial robot heading; COM acceleration from exact COM velocity finite differences',
   record_com=args.record_com,standup_start=args.standup,
   initial_body_ground_probability=e.stage.init_body_ground_probability,
   command_profiles={k:PROFILES[k] for k in args.profiles},
   diagnostic_no_target_filter=args.no_target_filter,episodes=rows),indent=2)+'\n')

if __name__=='__main__':main()
