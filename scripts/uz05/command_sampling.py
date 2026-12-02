"""Command/reset sampling distributions; no reward, action or plant edits."""
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import numpy as np
from .env import UZ05Env
from .spec import MOTION_REFINE_STAGES, STANDUP160_STAGES

EXPANSION_SPEEDS={'phased_speed080':.8,'phased_speed100':1.,'phased_speed125':1.25,'phased_speed150':1.5}
QUALITY_SPEEDS={'phased_speed_quality120':1.2,'phased_speed_quality150':1.5,'phased_motion_noise120':1.2,'phased_motion_noise160':1.6,'phased_motion_height160':1.6,'phased_motion_expand200':2.0,'phased_motion_restore160':1.6,'phased_height_response160':1.6}
MOTION_SAMPLERS=('phased_motion_noise120','phased_motion_noise160','phased_motion_height160','phased_motion_restore160','phased_motion_expand200')
HEIGHT_TRACKING_STAGES=tuple(stage for key,stage in MOTION_REFINE_STAGES.items() if key.endswith('160'))
MOTION_ARC_YAW={name:([.25,.5] if name=='phased_motion_noise120' else [.375,.75] if name in ('phased_motion_noise160','phased_motion_height160','phased_motion_restore160') else [.25,.5,1.]) for name in MOTION_SAMPLERS}
JOINT_STANDUP_SAMPLER='phased_motion_standup160'
FRAME_STANDUP_SAMPLER='phased_motion_standup_frames160'
JOINT_STANDUP_SAMPLERS=(JOINT_STANDUP_SAMPLER,FRAME_STANDUP_SAMPLER)
STATIONARY_STANDUP_SAMPLER='standup160_stationary_start'
STATIONARY_GROUND_START_S=6.
STANDUP_HEIGHT_PRECISION_SAMPLER='standup160_height_steps'
STANDUP_STEADY_SPEED_SAMPLER='standup160_steady_speed'
STANDUP_STEADY_SPEED_LAUNCH_S=3.
STANDUP_STEADY_SPEED_GOALS=((.8,.24),(-.8,.24),(.8,.27),(-.8,.27),(.8,.30),(-.8,.30))
STANDUP_FIXED_CASES_SAMPLER='standup160_fixed_cases'
STANDUP_FIXED_CASES=((.8,.27),(-.8,.24))
STANDUP_TRANSIENT_SAMPLER='standup160_motion_transients'
STANDUP_TRANSIENT_SPEED_FRACTIONS=(.25,.5,.75,1.)
STANDUP_TRANSIENT_TIMES_S=(0.,3.,8.,12.,17.,21.)
STANDUP_HEIGHT_STEP_CYCLE=(
    (0., 0.), (.5, 0.), (-.5, 0.), (1., 0.), (-1., 0.),
    (0., 1.), (0., -1.), (1., 1.), (1., -1.), (-1., 1.), (-1., -1.),
)
GROUND_STANDUP_GOALS=(('stand',0.,0.),('height',0.,0.),
                      ('forward',.5,0.),('reverse',-.5,0.),
                      ('yaw_left',0.,.375),('yaw_right',0.,-.375),
                      ('arc_forward_left',.5,.375),('arc_forward_right',.5,-.375),
                      ('arc_reverse_left',-.5,.375),('arc_reverse_right',-.5,-.375))
SWITCH_SAMPLERS=('phased_switch','phased_coordinate','phased_coordinate_refine','phased_pose_fresh','phased_pose_repair','phased_pose_control','phased_speed_track','phased_speed_recover',*JOINT_STANDUP_SAMPLERS,*EXPANSION_SPEEDS,*QUALITY_SPEEDS)
PHASE_SAMPLERS=('phased_balance','phased_move','phased_refine','phased_recover','phased_standup',
                STATIONARY_STANDUP_SAMPLER,STANDUP_HEIGHT_PRECISION_SAMPLER,
                STANDUP_STEADY_SPEED_SAMPLER,STANDUP_FIXED_CASES_SAMPLER,
                STANDUP_TRANSIENT_SAMPLER,*SWITCH_SAMPLERS)
SAMPLING_NAMES=('original','all_commands','all_commands_motion',*PHASE_SAMPLERS,'low_band','launch_focus','startup_balanced','startup_low','startup_mixed_ramp','startup_stratified')
PHASE_MODES={
    'phased_balance':(0,1,2,3,0,1,0,1,0,0,0,1,0,1,0,0,0,1,0,0),
    'phased_move':(0,1,2,3,0,1,0,1,0,2,1,0,1,3,0,1,0,1,0,1),
}
PHASE_MODES['phased_recover']=(0,1,2,4,0,1,0,2,4,1,0,1,0,2,4,1,0,1,0,0)
PHASE_MODES['phased_refine']=PHASE_MODES['phased_move']
STARTUP_STAGES=('joint_tracking_startup','joint_tracking_startup_precision','joint_tracking_startup_precision_fine')
STARTUP_SAMPLERS=('startup_balanced','startup_low','startup_mixed_ramp','startup_stratified')
STARTUP_GOALS={'startup_balanced':[0.,-.1,.1,-.25,.25,-.5,.5],
               'startup_low':[0.,-.1,.1,-.25,.25]}
STARTUP_PROBABILITIES={'startup_balanced':[.25,.125,.125,.125,.125,.125,.125],
                       'startup_low':[.25,.1875,.1875,.1875,.1875]}
STARTUP_GOALS['startup_mixed_ramp']=STARTUP_GOALS['startup_balanced'].copy()
STARTUP_PROBABILITIES['startup_mixed_ramp']=STARTUP_PROBABILITIES['startup_balanced'].copy()
STARTUP_GOALS['startup_stratified']=STARTUP_GOALS['startup_balanced'].copy()
STARTUP_PROBABILITIES['startup_stratified']=STARTUP_PROBABILITIES['startup_balanced'].copy()
STRATIFIED_GOALS=(0.,0.,-.1,.1,-.25,.25,-.5,.5)
RAMP_ACCEL_M_S2=.25


def arc_direction_probabilities():
 """Optional per-quadrant arc weights: forward_left,forward_right,reverse_left,reverse_right.

 Default sampling rotates the four quadrants evenly. A weighted draw is used
 only when UZ05_ARC_DIRECTION_WEIGHTS names four non-negative numbers.
 """
 raw=os.environ.get('UZ05_ARC_DIRECTION_WEIGHTS','').strip()
 if not raw:return None
 try:weights=[float(part) for part in raw.split(',')]
 except ValueError:raise ValueError('UZ05_ARC_DIRECTION_WEIGHTS must be four comma-separated numbers') from None
 if len(weights)!=4 or any(w<0. for w in weights) or sum(weights)<=0.:
  raise ValueError('UZ05_ARC_DIRECTION_WEIGHTS needs four non-negative weights with a positive sum')
 probabilities=np.asarray(weights,dtype=float)
 return probabilities/probabilities.sum()



ARC_SCHEDULES=('arc_stop','arc_straight_enter','arc_turn_reversal','arc_translation_reversal','arc_exit_straight')


def arc_schedule_probabilities():
 """Optional arc-schedule weights: stop,enter,turn_reversal,translation_reversal,exit.

 Default sampling rotates the five schedules evenly, leaving the
 translation-reversal (speed-sign flip) schedule at 10% of episodes.
 """
 raw=os.environ.get('UZ05_ARC_SCHEDULE_WEIGHTS','').strip()
 if not raw:return None
 try:weights=[float(part) for part in raw.split(',')]
 except ValueError:raise ValueError('UZ05_ARC_SCHEDULE_WEIGHTS must be five comma-separated numbers') from None
 if len(weights)!=5 or any(w<0. for w in weights) or sum(weights)<=0.:
  raise ValueError('UZ05_ARC_SCHEDULE_WEIGHTS needs five non-negative weights with a positive sum')
 probabilities=np.asarray(weights,dtype=float)
 return probabilities/probabilities.sum()


def sampling_contract(name):
    if name not in SAMPLING_NAMES:raise ValueError(name)
    common={'name':name,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'physical_parameters':'unchanged','reward':'unchanged','actuator_mapping':'unchanged',
            'domain_randomization':'unchanged','pushes':'unchanged','reference':'step, no smoothing'}
    if name=='original':return {**common,'sampling':'unmodified stage command/reset distribution'}
    if name==STATIONARY_STANDUP_SAMPLER:
        return {**common, 'required_stages':list(STANDUP160_STAGES),
                'sampling':'original reset mixture and commands, with a stationary opening for ground starts',
                'ground_start_command':[0.,0.,0.,.27,0.], 'ground_start_hold_s':STATIONARY_GROUND_START_S,
                'reference':'stage vx and yaw slew limits'}
    if name==STANDUP_HEIGHT_PRECISION_SAMPLER:
        return {**sampling_contract(STATIONARY_STANDUP_SAMPLER), 'name':name,
                'sampling':'stationary ground opening; one slot in three is reserved for height steps on ordinary starts',
                'height_step_motion_fractions':[list(pair) for pair in STANDUP_HEIGHT_STEP_CYCLE],
                'height_step_targets_m':[.24,.27,.30], 'height_step_order':'random permutation',
                'height_step_switch_s':[[6.,8.],[13.,15.]],
                'height_step_reference':'hold signed vx and yaw endpoints through all height steps'}
    if name==STANDUP_STEADY_SPEED_SAMPLER:
        return {**sampling_contract(STANDUP_HEIGHT_PRECISION_SAMPLER), 'name':name,
                'sampling':'ordinary slots: original height steps, steady straight, original commands; stationary ground opening',
                'steady_speed_goals_vx_height':[list(goal) for goal in STANDUP_STEADY_SPEED_GOALS],
                'steady_speed_launch_s':STANDUP_STEADY_SPEED_LAUNCH_S,
                'steady_speed_reference':'3s at zero vx, then signed 0.8m/s to episode end; fixed height and zero yaw',
                'steady_speed_goal_order':'rank-offset cycle advances only on steady straight episode selection'}
    if name==STANDUP_FIXED_CASES_SAMPLER:
        return {**sampling_contract(STANDUP_HEIGHT_PRECISION_SAMPLER), 'name':name,
                'sampling':'rank modulo 4: forward at 0.27m, reverse at 0.24m, two original height-step workers',
                'required_num_envs_multiple':4,
                'steady_speed_goals_vx_height':[list(goal) for goal in STANDUP_FIXED_CASES],
                'steady_speed_launch_s':STANDUP_STEADY_SPEED_LAUNCH_S,
                'steady_speed_reference':'ordinary start with fixed height; 3s at zero vx, then signed 0.8m/s to episode end'}
    if name==STANDUP_TRANSIENT_SAMPLER:
        return {**sampling_contract(STANDUP_HEIGHT_PRECISION_SAMPLER), 'name':name,
                'sampling':'ordinary slots: height steps, longitudinal transients, original commands; stationary ground opening',
                'transient_speed_fractions':list(STANDUP_TRANSIENT_SPEED_FRACTIONS),
                'transient_command_times_s':list(STANDUP_TRANSIENT_TIMES_S),
                'transient_height_m':[.24,.27,.30],
                'transient_reference':'fixed height and zero yaw within each signed launch, stop and reversal schedule'}
    if name==FRAME_STANDUP_SAMPLER:
        base=sampling_contract(JOINT_STANDUP_SAMPLER)
        base.pop('episode_probabilities')
        base.pop('body_ground_probability')
        return {**base,'name':name,
                'sampling':'rank modulo4: one ground worker and three retained workers; each worker advances its full task cycle',
                'required_num_envs_multiple':4,
                'ground_frame_fraction':.25,'retained_frame_fraction':.75,
                'allocation':'rank%4==0 ground; other ranks original height/motion tasks; reset duration cannot dilute frame quota'}
    if name==JOINT_STANDUP_SAMPLER:
        return {**sampling_contract('phased_motion_height160'),'name':name,
                'required_stages':list(STANDUP160_STAGES),
                'sampling':'one ground episode per five resets; retained episodes advance the complete original height/motion cycle independently',
                'body_ground_probability':.2,'contact_grace_s':3.,
                'ground_command':'0-6s zero speed at0.27m; then stand/height/translation/yaw/four-quadrant arc; stop at20s',
                'ground_task_cycle':[goal[0] for goal in GROUND_STANDUP_GOALS],
                'episode_probabilities':{'retained_quality_tasks':.2,'retained_arcs':.2,
                                        'height_stand':.16,'height_translation':.08,'height_yaw':.16,
                                        'ground_start_then_command':.2},
                'reward':'source jointtarget160 objective; only ground episodes extend the height-progress potential cap from2 to6'}
    if name=='phased_standup':
        return {**common,'required_stages':['joint_tracking_phase_standup'],
                'sampling':'100% chassis-and-wheel-supported ground start; 1s physical pose hold before inference',
                'body_ground_probability':1.,'reset_support_hold_s':1.,'command':[0.,0.,0.,.27,0.],
                'contact_grace_s':3.,'command_hold':'entire episode',
                'reward':'standup height scale0.20m; other recovery objectives unchanged'}
    if name in ('phased_motion_restore160','phased_height_response160'):
        base={**sampling_contract('phased_motion_noise160'),'name':name,
              'required_stages':list(HEIGHT_TRACKING_STAGES)}
        if name=='phased_motion_restore160':
            return {**base,'height_m':.27,
                    'height_sampling':'fixed nominal height; complete original 40-slot motion cycle without replacement'}
        return {**base,'sampling':'height-response-only probe; stationary commands; no motion retention claim',
                'episode_probabilities':{'height_response':1.},'height_m':[.24,.30],
                'reference':'independent height steps; vx=0 and yaw=0',
                'height_sampling':'paired low/high in random order; 50% endpoints otherwise uniform; 3/10/17s changes'}
    if name=='phased_motion_height160':
        return {**sampling_contract('phased_motion_noise160'),'name':name,
                'required_stages':list(HEIGHT_TRACKING_STAGES),
                'sampling':'40-slot cycle: half retained nominal-height tasks, half isolated height steps',
                'reference':'shared vx0.8m/s^2 and yaw1.0rad/s^2 slew; independent height0.24-0.30m',
                'episode_probabilities':{'retained_quality_tasks':.25,'retained_arcs':.25,
                    'height_stand':.20,'height_translation':.10,'height_yaw':.20},
                'height_m':[.24,.30],
                'height_sampling':'paired low/high in random order, 50% endpoints otherwise uniform; held motion; nominal start/stop'}
    if name=='phased_motion_expand200':
        return {**sampling_contract('phased_motion_noise120'),'name':name,
                'required_stages':['joint_tracking_phase_motion_expand200'],
                'reference':'shared vx1.0m/s^2 and yaw1.0rad/s^2 slew; independent step height0.24-0.30m',
                'sampling':'40-slot retained task categories and four-quadrant arcs; height-only stand and moving height steps',
                'launch_magnitudes_m_s':[.8,1.2,2.],
                'speed_magnitude':{'replay_0.8_probability':.2,'replay_1.2_probability':.2,
                    'endpoint_2.0_probability':.2,'uniform_probability':.4,'uniform_range_m_s':[1.2,2.]},
                'mixed_yaw_magnitudes_rad_s':[.25,.5,1.],
                'pure_yaw_magnitudes_rad_s':[.5,1.],
                'height_m':[.24,.30],'nominal_height_m':.27,
                'height_sampling':'nominal plus endpoints and uniform; stand-only and fixed-motion height transitions'}
    if name in ('phased_motion_noise120','phased_motion_noise160'):
        probabilities=arc_direction_probabilities()
        schedules=arc_schedule_probabilities()
        base=sampling_contract('phased_speed_quality120')
        if name=='phased_motion_noise160':
            base={**base,'speed_magnitude':{**base['speed_magnitude'],
                                           'uniform_range_m_s':[.8,1.6]},
                  'launch_magnitudes_m_s':[.8,1.6]}
        return {**base,'name':name,
                'required_stages':(['joint_tracking_phase_motion_noise120','joint_tracking_phase_motion_support120','joint_tracking_phase_stance_repair120',*MOTION_REFINE_STAGES.values()]
                                   if name=='phased_motion_noise120' else
                                   ['joint_tracking_phase_motion_refine_speed160']),
                'sampling':'rank-offset 40-slot alternating cycle: 20 retained quality tasks interleaved with 20 simultaneous vx/yaw tasks',
                'reference':'shared vx0.8m/s^2 and yaw1.0rad/s^2 slew; independent height0.27m',
                'episode_probabilities':{'retained_quality_tasks':.5,**{
                    name:(float(schedules[k]) if schedules is not None else .1)
                    for k,name in enumerate(ARC_SCHEDULES)}},
                'mixed_quadrants':('paired +/-vx and +/-yaw; signs independent' if probabilities is None else
                                   'weighted draw over forward_left,forward_right,reverse_left,reverse_right='+str([round(float(p),4) for p in probabilities])),
                 'mixed_schedules':('five-slot rotation over '+','.join(ARC_SCHEDULES) if schedules is None else
                                  'weighted draw over '+','.join(ARC_SCHEDULES)+'='+str([round(float(q),4) for q in schedules])),
                'mixed_yaw_magnitudes_rad_s':MOTION_ARC_YAW[name]}
    if name in QUALITY_SPEEDS:
        return {**sampling_contract('phased_speed_recover'),'name':name,
                'required_stages':['joint_tracking_phase_speed_quality'+name[-3:],
                    'joint_tracking_phase_speed_quality_repair'+name[-3:]],
                'reference':'shared environment vx slew limit0.8m/s^2; actor/reward use applied reference',
                'speed_magnitude':{'applies_to':'direct launch and high-speed reversal; staged paths use fixed 0.8 and cap',
                    'replay_0.8_probability':.25,'endpoint_probability':.25,
                    'uniform_probability':.5,'uniform_range_m_s':[.8,QUALITY_SPEEDS[name]]},
                'launch_magnitudes_m_s':[.8,QUALITY_SPEEDS[name]],
                'reversal_magnitudes_m_s':{'low_replay':.45,'low_probability':.2,'otherwise':'same high-speed distribution'},
                'reward':'stage-specific quality objective; raw target slew, true hip-to-wheel difference, measured joint motion in repair stages',
                'staged_path_s':[0,3,7],'stop_path_s':[0,3,7,14,16],
                'direct_stop_s':16,'reversal_path_s':[0,3,10,16]}
    if name=='phased_speed_recover':
        return {**common,'required_stages':['joint_tracking_phase_speed_recover'],
                'sampling':'rank-offset 20-episode task cycle; fixed height0.27m',
                'reference':'shared environment vx slew limit0.4m/s^2; actor/reward use applied reference',
                'episode_probabilities':{'stand_or_recover':.2,'yaw':.1,'direct_launch_stop':.2,
                    'moving_reversal_stop':.2,'staged_steady':.1,'staged_stop':.1,'low_transition':.1},
                'launch_magnitudes_m_s':[.5,.8], 'reversal_magnitudes_m_s':[.45,.8],
                'height_m':.27,'physical_parameters':'unchanged; recompute randomized model constants',
                'reward':'height scale0.025m; other speed_track objectives unchanged'}
    if name in EXPANSION_SPEEDS:
        return {**sampling_contract('phased_speed_track'),'name':name,
                'required_stages':['joint_tracking_phase_speed_expand'],
                'speed_magnitude':{'replay_0.5_probability':.5,'new_endpoint_probability':.5,'new_endpoint_m_s':EXPANSION_SPEEDS[name]},
                'episode_probabilities':{'stand_or_recover':.2,'yaw':.2,'steady_translation':.2,'high_start_stop':.2,'low_transition':.2},
                'high_path':'stand 3s -> signed0.5 3s -> endpoint; stop episodes return via signed0.5, then zero for8s',
                'low_path':'signed0.25 -> zero -> opposite0.25; stability priority, no low-speed precision graduation gate'}
    if name=='phased_speed_track':
        return {**sampling_contract('phased_switch'),'name':name,
                'required_stages':['joint_tracking_phase_speed_track'],
                'speed_magnitude':'100% exact0.5 m/s',
                'stand_recovery':'half of stand slots target +/-uniform0.04-0.10m; no state/force edits'}
    if name=='phased_pose_control':
        return {**sampling_contract('phased_pose_repair'),'name':name,
                'required_stages':['joint_tracking_phase_pose_control','joint_tracking_phase_speed_track'],
                'stand_recovery':'half of stand slots target +/-uniform0.04-0.10m along reset heading; visible position goal, no state/force edits'}
    if name=='phased_pose_repair':
        return {**sampling_contract('phased_pose_fresh'),'name':name,
                'required_stages':['joint_tracking_phase_pose_repair']}
    if name=='phased_pose_fresh':
        return {**sampling_contract('phased_switch'),'name':name,
                'sampling':'rank-offset 20-slot task cycle; fixed low speed and signed yaw',
                'episode_probabilities':{'stand':.4,'steady_translation':.2,'yaw':.2,
                    'direct_reset_then_stop_reverse':.1,'stand_then_repeated_reversal':.1},
                'required_stages':['joint_tracking_phase_pose_fresh']}
    if name=='phased_coordinate_refine':
        return {**sampling_contract('phased_coordinate'),'name':name,
                'transition_hold':'3s steps; extra stop/restart/reversal events in transition episodes',
                'reference':'step commands unchanged, no command ramps',
                'required_stages':['joint_tracking_phase_coordinate_refine']}
    if name=='phased_coordinate':
        return {**sampling_contract('phased_switch'),'name':name,
                'required_stages':['joint_tracking_phase_coordinate']}
    if name=='phased_switch':
        return {**common,'sampling':'rank-offset 10-episode task cycle; scheduled step commands within episodes',
                'episode_probabilities':{'stand':.2,'steady_translation':.2,'yaw':.2,
                    'direct_reset_then_stop_reverse':.2,'stand_then_repeated_reversal':.2},
                'height_m':.27,'speed_magnitude':'50% exact0.5,50% uniform0.1-0.5',
                'steady_translation_direction_probabilities':{'reverse':.60,'forward':.40},
                'transition_directions':'paired forward/reverse profiles',
                'yaw':'paired signs, 50% exact0.5,50% uniform0.2-0.5 rad/s',
                'required_stages':['joint_tracking_phase_switch']}
    if name=='phased_recover':
        return {**common,'sampling':'50% closed-chain low-crouch reset with zero-speed stand target; otherwise rank-offset 20-slot recovery command cycle',
                'low_crouch_probability':.5,'low_crouch_command':{'vx_m_s':0.,'yaw_rate_rad_s':0.,'base_height_m':.27},
                'mode_probabilities':[.40,.30,.15,.15], 'height_m':.27,
                'translation_direction_probabilities':{'reverse':.60,'forward':.40},
                'translation_speed_magnitude':'uniform 0.1-0.5 m/s',
                'yaw_magnitude_rad_s':'uniform 0.2-0.5; equal positive/negative strata',
                'command_hold':'12-24s; draw proportions, not frame exposure',
                'required_stages':['joint_tracking_phase_recover']}
    if name in PHASE_SAMPLERS:
        early=name=='phased_balance'
        return {**common,'sampling':'rank-offset 20-slot stationary/translation/yaw/mixed cycle',
                'mode_probabilities':[.60,.30,.05,.05] if early else [.40,.40,.10,.10],
                'stationary_definition':'vx=0 and yaw_rate=0; variable target height',
                'translation_direction_probabilities':{'reverse':.60,'forward':.40},
                'translation_speed_magnitude':('uniform0.1-0.5 m/s' if early else
                    '80%1.0-1.5,10%0.1-1.0,10%1.5-2.0 m/s'),
                'height_sampling':'80%uniform,10%each endpoint',
                'command_hold':'12-24s; probabilities describe command draws, not episode/frame exposure',
                'required_stages':(['joint_tracking_phase_move','joint_tracking_phase_drive','joint_tracking_phase_track']
                    if name=='phased_move' else ['joint_tracking_phase_'+name.removeprefix('phased_')])}
    if name=='all_commands_motion':
        return {**sampling_contract('all_commands'), 'name':name,
            'sampling':'rank-offset eight-slot height/translation/translation/translation/translation/yaw/mixed/mixed',
            'mode_probabilities':[.125,.50,.125,.25],
            'vx_sampling':'alternating sign strata; magnitude 80% uniform, 20% endpoint',
            'command_hold':'stage long holds; v6 uses 12-24s with probability 1'}
    if name=='all_commands':return {**common,
        'sampling':'rank-offset cyclic height-only / translation / yaw / translation+yaw; random height in every mode',
        'mode_probabilities':[.25,.25,.25,.25],
        'ranges':'full stage vx/yaw/height ranges from the first reset; no curriculum',
        'height_sampling':'80% uniform, 10% lower endpoint, 10% upper endpoint',
        'command_hold':'stage.command_hold_steps; independent step commands, no smoothing',
        'required_stages':['joint_tracking_v16','joint_tracking_all_commands','joint_tracking_all_commands_coordinated','joint_tracking_all_commands_v2','joint_tracking_all_commands_v3', 'joint_tracking_all_commands_v4','joint_tracking_all_commands_v5','joint_tracking_all_commands_v6']}
    if name=='low_band':return {**common,
        'sampling':'original draws; nonzero vx -> sign(vx)*(0.25+0.25*clip(abs(vx)/2,0,1))',
        'zero_commands':'unchanged','height_yaw_holds_moving_starts':'unchanged'}
    if name in STARTUP_SAMPLERS:return {**common,
        'sampling':('each24s episode:0-3s zero,3-24s held goal; rank-offset cyclic eight-goal strata, two zero slots'
                    if name=='startup_stratified' else 'each24s episode:0-3s zero,3-24s held goal; independent stand episodes'),
        'required_stages':list(STARTUP_STAGES),
        'goals_m_s':STARTUP_GOALS[name],
        'goal_probabilities':STARTUP_PROBABILITIES[name],
        'height_m':.27,'yaw_rad_s':0.,'moving_start_probability':0.,
        'pushes':'disabled by startup stage; not a single-factor ablation',
        'reference':('50% step / 50% ramp at0.25m/s^2, selected once at launch; reward tracks observed reference'
                     if name=='startup_mixed_ramp' else 'step, no smoothing'),
        'interpretation':'foundation task distribution; all six PPO actions free, no action smoothing'}
    return {**common,'sampling':'each24s episode:0-3s zero,3-24s held goal',
        'goals_m_s':[-.5,-.25,.25,.5],'goal_probabilities':[.25]*4,
        'height_m':.27,'yaw_rad_s':0.,'moving_start_probability':0.,
        'remaining_initial_state_distribution':'unchanged',
        'interpretation':'bundled launch-task and reset sampling; not a speed-only ablation'}


class SamplingEnv(UZ05Env):
    def __init__(self,*args,command_sampling,sampling_rank=0,**kwargs):
        if command_sampling not in ('all_commands','all_commands_motion','low_band','launch_focus',*STARTUP_SAMPLERS,*PHASE_SAMPLERS):raise ValueError(command_sampling)
        self.command_sampling=command_sampling
        self.sampling_rank=int(sampling_rank)
        self._sampling_episode=-1
        self._retained_episode=-1
        self._steady_speed_episode=-1
        self._arc_direction_probabilities=arc_direction_probabilities()
        self._arc_schedule_probabilities=arc_schedule_probabilities()
        if self._arc_direction_probabilities is not None and self.sampling_rank==0:
            print('[sampling] arc direction probabilities '
                  '[forward_left,forward_right,reverse_left,reverse_right]='
                  f'{[round(float(p),4) for p in self._arc_direction_probabilities]}',flush=True)
        if self._arc_schedule_probabilities is not None and self.sampling_rank==0:
            print('[sampling] arc schedule probabilities '
                  f'[{",".join(ARC_SCHEDULES)}]='
                  f'{[round(float(p),4) for p in self._arc_schedule_probabilities]}',flush=True)
        self._launch_goal=None
        self._launch_ramp=None
        self._command_index=0
        super().__init__(*args,**kwargs)
        if not self.stage.continuous_position:raise ValueError('sampling experiments require continuous-position stage')
        if command_sampling in STARTUP_SAMPLERS and self.stage.name not in STARTUP_STAGES:
            raise ValueError('startup samplers require a startup stage')
        if command_sampling in PHASE_SAMPLERS and self.stage.name not in sampling_contract(command_sampling)['required_stages']:
            raise ValueError('phase sampler must match its phase stage')
        if command_sampling in ('all_commands','all_commands_motion') and self.stage.name not in ('joint_tracking_v16','joint_tracking_all_commands','joint_tracking_all_commands_coordinated','joint_tracking_all_commands_v2','joint_tracking_all_commands_v3', 'joint_tracking_all_commands_v4','joint_tracking_all_commands_v5','joint_tracking_all_commands_v6'):
            raise ValueError('all_commands requires a full-command tracking stage')
        if command_sampling=='launch_focus':
            self.stage=replace(self.stage,moving_start_probability=0.)

    def reset(self,**kwargs):
        self._sampling_episode+=1
        sampling=self.command_sampling
        episode=self._sampling_episode
        if sampling in JOINT_STANDUP_SAMPLERS:
            grounded=(self.sampling_rank%2==0 if sampling==FRAME_STANDUP_SAMPLER
                      else (self.sampling_rank+episode)%5==0)
            if not grounded:
                self._retained_episode+=1
            options=dict(kwargs.get('options') or {})
            if 'body_ground_start' in options:
                raise ValueError('joint standup sampler owns the reset mixture')
            kwargs['options']={**options,'body_ground_start':grounded}
            sampling='phased_motion_height160'
            episode=self._retained_episode
        self._launch_goal=None
        self._launch_ramp=None
        self._command_index=0
        self._switch_schedule=None
        fixed_case_rank = self.sampling_rank % 4
        if sampling == STANDUP_FIXED_CASES_SAMPLER and fixed_case_rank < len(STANDUP_FIXED_CASES):
            options = dict(kwargs.get('options') or {})
            if 'body_ground_start' in options:
                raise ValueError('fixed-case worker owns its ordinary start')
            kwargs['options'] = {**options, 'body_ground_start': False}
            vx, height = STANDUP_FIXED_CASES[fixed_case_rank]
            self._set_steady_speed_schedule(vx, height)
        obs,info=super().reset(**kwargs)
        recovery_slot=self.sampling_rank+episode
        if sampling in MOTION_SAMPLERS:recovery_slot//=2
        if sampling in ('phased_pose_control','phased_speed_track','phased_speed_recover',*EXPANSION_SPEEDS,*QUALITY_SPEEDS) and self._switch_task=='stand' and (
                self.sampling_rank+episode)%2==0:
            # Only the hold point changes. The actor observes its position error;
            # physical state, velocity command, and actuator actions are untouched.
            sign=1 if (recovery_slot//2)%2==0 else -1
            offset=sign*float(self.rng.uniform(.04,.10))
            self.hold_xy=self.nominal_xy+offset*np.array([np.cos(self.nominal_yaw),np.sin(self.nominal_yaw)])
            self._switch_task='stand_recover'
            obs=self._obs()
        return obs,info

    def step(self,action):
        obs,reward,terminated,truncated,info=super().step(action)
        if self.command_sampling in SWITCH_SAMPLERS:
            info['training_task']=self._switch_task
        elif (self.command_sampling in (STANDUP_STEADY_SPEED_SAMPLER, STANDUP_FIXED_CASES_SAMPLER)
              and self._switch_schedule is not None and len(self._switch_schedule)==2):
            _,vx,_,height = self._switch_schedule[-1]
            if abs(info['command_vx'] - vx) <= 1e-9:
                direction = 'forward' if vx > 0. else 'reverse'
                info['training_task'] = f'steady_{direction}_{round(100 * height)}cm'
        return obs,reward,terminated,truncated,info

    def _apply_switch_schedule(self):
        schedule=self._switch_schedule
        index=max(i for i,item in enumerate(schedule) if self.steps>=item[0])
        _,vx,yaw,*height=schedule[index]
        self.set_command_target([vx,0,yaw,height[0] if height else .27,0])
        end=schedule[index+1][0] if index+1<len(schedule) else self.stage.episode_steps+1
        self.command_steps_left=max(1,end-self.steps)

    def _set_steady_speed_schedule(self, vx, height):
        launch_step = round(STANDUP_STEADY_SPEED_LAUNCH_S / self.params.control_dt)
        self._switch_schedule = [(0, 0., 0., height), (launch_step, vx, 0., height)]

    def _sample_command(self):
        sampling=self.command_sampling
        sampling_episode=self._sampling_episode
        if sampling == STANDUP_FIXED_CASES_SAMPLER:
            sampling = STANDUP_HEIGHT_PRECISION_SAMPLER
        if sampling in (STATIONARY_STANDUP_SAMPLER, STANDUP_HEIGHT_PRECISION_SAMPLER,
                        STANDUP_STEADY_SPEED_SAMPLER, STANDUP_TRANSIENT_SAMPLER):
            if self._body_ground_start and self.steps==0:
                self.set_command_target([0., 0., 0., .27, 0.])
                self.command_steps_left = round(STATIONARY_GROUND_START_S / self.params.control_dt)
                return
            slot = self.sampling_rank + sampling_episode
            if not self._body_ground_start and self.steps==0 and self._switch_schedule is None:
                index = slot//3 + self.sampling_rank
                low, high = self.stage.base_height_range
                targets = [low, .5*(low + high), high]
                if sampling!=STATIONARY_STANDUP_SAMPLER and slot%3==0:
                    vx, yaw = STANDUP_HEIGHT_STEP_CYCLE[index%len(STANDUP_HEIGHT_STEP_CYCLE)]
                    vx *= self.stage.vx_range[1]
                    yaw *= self.stage.yaw_range[1]
                    heights = self.rng.permutation(targets)
                    times = (0., self.rng.uniform(6., 8.), self.rng.uniform(13., 15.))
                    self._switch_schedule = [(round(t/self.params.control_dt), vx, yaw, float(height))
                                             for t, height in zip(times, heights)]
                elif sampling==STANDUP_STEADY_SPEED_SAMPLER and slot%3==1:
                    self._steady_speed_episode += 1
                    goal_index = self.sampling_rank + self._steady_speed_episode
                    vx, height = STANDUP_STEADY_SPEED_GOALS[goal_index % len(STANDUP_STEADY_SPEED_GOALS)]
                    self._set_steady_speed_schedule(vx, height)
                elif sampling==STANDUP_TRANSIENT_SAMPLER and slot%3==1:
                    fractions = STANDUP_TRANSIENT_SPEED_FRACTIONS
                    fraction = fractions[(index//2)%len(fractions)]
                    signed_vx = fraction * self.stage.vx_range[index%2]
                    height = float(self.rng.choice(targets))
                    speeds = (0.,signed_vx,0.,-signed_vx,signed_vx,0.)
                    self._switch_schedule = [(round(t/self.params.control_dt), vx, 0., height)
                                             for t, vx in zip(STANDUP_TRANSIENT_TIMES_S, speeds)]
            if self._switch_schedule is not None:
                self._apply_switch_schedule()
                return
            return super()._sample_command()
        if sampling in JOINT_STANDUP_SAMPLERS:
            if self._body_ground_start:
                if self._switch_schedule is None:
                    index=(self.sampling_rank//2+self._sampling_episode if sampling==FRAME_STANDUP_SAMPLER
                           else (self.sampling_rank+self._sampling_episode)//5)
                    kind=index%len(GROUND_STANDUP_GOALS)
                    name,vx,yaw=GROUND_STANDUP_GOALS[kind]
                    path=[(0,0.,0.,.27),(6,vx,yaw,.27),(20,0.,0.,.27)]
                    if name=='height':
                        path=[(0,0.,0.,.27),(6,0.,0.,.24),(12,0.,0.,.30),(20,0.,0.,.27)]
                    self._switch_schedule=[(round(t/self.params.control_dt),v,y,h) for t,v,y,h in path]
                    self._switch_task='ground_'+name
                self._apply_switch_schedule()
                return
            sampling='phased_motion_height160'
            sampling_episode=self._retained_episode
        if sampling=='phased_standup':
            self.set_command_target([0.,0.,0.,.27,0.])
            self.command[:] = [0.,0.,0.,.27,0.]
            self.command_steps_left = self.stage.episode_steps + 1
            return
        if sampling=='phased_recover' and getattr(self, '_low_crouch_start', False):
            # Give recovery starts a full episode of the same zero-speed stand
            # command, so PPO learns the crouch-to-stand transition itself.
            self.set_command_target([0., 0., 0., .27, 0.])
            self.command[:] = [0., 0., 0., .27, 0.]
            self.command_steps_left = self.stage.episode_steps + 1
            return
        if sampling=='phased_height_response160':
            if self._switch_schedule is None:
                low,high=self.stage.base_height_range
                if self.rng.random()<.5:
                    low=float(self.rng.uniform(low,.265));high=float(self.rng.uniform(.275,high))
                first,second=(low,high) if self.rng.random()<.5 else (high,low)
                self._switch_schedule=[(round(t/self.params.control_dt),0.,0.,h)
                    for t,h in ((0,.27),(3,first),(10,second),(17,.27))]
                self._switch_task='height_response'
            self._apply_switch_schedule()
            return
        if sampling in SWITCH_SAMPLERS:
            if self._switch_schedule is None:
                sampling_index=self.sampling_rank+sampling_episode
                if sampling=='phased_motion_height160':sampling_index//=2
                slot=sampling_index%10
                if sampling in ('phased_pose_fresh','phased_pose_repair','phased_pose_control'):
                    # 8 stand, 4 steady, 4 yaw and 4 transition slots.
                    slot=(0,1,0,2,4,0,3,0,7,9,5,6,5,2,4,5,8,5,7,9)[
                        (self.sampling_rank+sampling_episode)%20]
                mag=(float(self.rng.choice([.5,EXPANSION_SPEEDS[sampling]])) if sampling in EXPANSION_SPEEDS else
                     .5 if self.rng.random()<.5 else float(self.rng.uniform(.1,.5)))
                if sampling=='phased_speed_track':mag=.5
                turn=.5 if self.rng.random()<.5 else float(self.rng.uniform(.2,.5))
                if sampling=='phased_motion_expand200':turn=float(self.rng.choice([.5,1.]))
                if slot in (0,5):schedule=[(0,0.,0.)]
                elif slot in (1,6):
                    # Both signed endpoint resets are explicit training tasks.
                    sign=1 if slot==1 else -1
                    schedule=[(0,sign*mag,0.),(6,0.,0.),(10,-sign*mag,0.),
                              (16,sign*mag,0.),(21,0.,0.)]
                elif slot in (2,7):schedule=[(0,0.,turn*(1 if slot==2 else -1))]
                elif slot in (3,8):
                    sign=1 if slot==3 else -1
                    schedule=[(0,0.,0.),(3,sign*mag,0.),(9,-sign*mag,0.),
                              (15,sign*mag,0.),(21,0.,0.)]
                else:schedule=[(0,mag*(-1 if self.rng.random()<.6 else 1),0.)]
                if sampling=='phased_coordinate_refine' and slot in (1,6):
                    schedule=[(0,sign*mag,0.),(3,0.,0.),(6,-sign*mag,0.),(9,0.,0.),
                              (12,sign*mag,0.),(15,-sign*mag,0.),(18,sign*mag,0.),(21,0.,0.)]
                elif sampling=='phased_coordinate_refine' and slot in (3,8):
                    schedule=[(0,0.,0.),(3,sign*mag,0.),(6,0.,0.),(9,-sign*mag,0.),
                              (12,0.,0.),(15,sign*mag,0.),(18,-sign*mag,0.),(21,0.,0.)]
                self._switch_task={0:'stand',5:'stand',1:'direct_forward',6:'direct_reverse',
                    2:'yaw_positive',7:'yaw_negative',3:'forward_reverse',8:'reverse_forward',
                    4:'steady_translation',9:'steady_translation'}[slot]
                if sampling in EXPANSION_SPEEDS:
                    if slot in (1,6):
                        schedule=[(0,0.,0.),(3,sign*.5,0.),(6,sign*mag,0.),(13,sign*.5,0.),(16,0.,0.)]
                        self._switch_task='high_stop_forward' if sign>0 else 'high_stop_reverse'
                    elif slot in (3,8):
                        schedule=[(0,0.,0.),(3,sign*.25,0.),(9,0.,0.),(17,-sign*.25,0.)]
                        self._switch_task='low_transition_forward' if sign>0 else 'low_transition_reverse'
                    elif slot in (4,9):
                        direction=np.sign(schedule[0][1])
                        schedule=[(0,0.,0.),(3,direction*.5,0.),(6,direction*mag,0.)]
                if sampling=='phased_speed_recover' or sampling in QUALITY_SPEEDS:
                    cap=QUALITY_SPEEDS.get(sampling)
                    def high_magnitude():
                        band=self.rng.random()
                        if sampling=='phased_motion_expand200':
                            return .8 if band<.2 else 1.2 if band<.4 else 2. if band<.6 else float(self.rng.uniform(1.2,2.))
                        return .8 if band<.25 else cap if band<.5 else float(self.rng.uniform(.8,cap))
                    task_slot=(sampling_index//2 if sampling in MOTION_SAMPLERS else sampling_index)%20
                    if task_slot in (0,5,10,15):
                        schedule=[(0,0.,0.)];self._switch_task='stand'
                    elif task_slot in (2,12):
                        schedule=[(0,0.,turn*(1 if task_slot==2 else -1))]
                        self._switch_task='yaw_positive' if task_slot==2 else 'yaw_negative'
                    else:
                        if task_slot in (1,6,11,16):
                            sign=1 if task_slot<10 else -1;mag=high_magnitude() if cap else float(self.rng.choice([.5,.8]))
                            path=[(0,0.),(3,sign*mag),(16 if cap else 17,0.)];task='direct_launch'
                        elif task_slot in (3,8,13,18):
                            sign=1 if task_slot<10 else -1;mag=(.45 if self.rng.random()<.2 else high_magnitude()) if cap else float(self.rng.choice([.45,.8]))
                            path=[(0,0.),(3,sign*mag),(10,-sign*mag),(16 if cap else 18,0.)];task='moving_reversal'
                        elif task_slot in (4,14):
                            sign=1 if task_slot==4 else -1
                            path=([(0,0.),(3,sign*.8),(7,sign*cap)] if cap else [(0,0.),(3,sign*.5),(6,sign*.8)]);task='staged_steady'
                        elif task_slot in (9,19):
                            sign=1 if task_slot==9 else -1
                            path=([(0,0.),(3,sign*.8),(7,sign*cap),(14,sign*.8),(16,0.)] if cap else [(0,0.),(3,sign*.5),(6,sign*.8),(13,sign*.5),(16,0.)]);task='staged_stop'
                        else:
                            sign=1 if task_slot==7 else -1
                            path=[(0,0.),(3,sign*.25),(9,0.),(17,-sign*.25)];task='low_transition'
                        schedule=[(t,v,0.) for t,v in path]
                        self._switch_task=task+('_forward' if sign>0 else '_reverse')
                if sampling in MOTION_SAMPLERS:
                    cycle_slot=sampling_index%40
                    mixed_slot=cycle_slot//2
                    if cycle_slot%2==1:
                        kind=(mixed_slot//4 if self._arc_schedule_probabilities is None else
                              int(self.rng.choice(len(ARC_SCHEDULES),p=self._arc_schedule_probabilities)))
                        quadrant=(mixed_slot%4 if self._arc_direction_probabilities is None else
                                  int(self.rng.choice(4,p=self._arc_direction_probabilities)))
                        direction=1 if quadrant<2 else -1
                        turn_direction=1 if quadrant%2==0 else -1
                        vx=direction*high_magnitude()
                        yaw=turn_direction*float(self.rng.choice(MOTION_ARC_YAW[sampling]))
                        if kind==0:schedule=[(0,0.,0.),(3,vx,yaw),(16,0.,0.)]
                        elif kind==1:schedule=[(0,0.,0.),(3,vx,0.),(8,vx,yaw),(16,0.,0.)]
                        elif kind==2:schedule=[(0,0.,0.),(3,vx,yaw),(10,vx,-yaw),(16,0.,0.)]
                        elif kind==3:schedule=[(0,0.,0.),(3,vx,yaw),(10,-vx,yaw),(16,0.,0.)]
                        else:schedule=[(0,0.,0.),(3,vx,yaw),(11,vx,0.),(16,0.,0.)]
                        self._switch_task=ARC_SCHEDULES[kind]+f'_vx{direction:+d}_yaw{turn_direction:+d}'
                dt=self.params.control_dt
                # Every refinement before this one pinned the height command, so
                # the actor never learned to follow it. Give half the 1.6 m/s
                # episodes a sampled height and keep the rest at the nominal so
                # the speed tracking that already works is not disturbed.
                if sampling=='phased_motion_height160' and (self.sampling_rank+sampling_episode)%2==1:
                    # The operating scene holds height while translating and
                    # retargets it while standing or yawing in place: two
                    # slots in five train a standing height change and two
                    # an in-place yaw height change, while one keeps a small
                    # translation-height fraction. The nominal half keeps
                    # the original motion tasks.
                    hslot=sampling_index%20
                    hkind=('stand','stand','yaw','yaw','translation')[hslot%5]
                    direction=1 if (hslot//5)%2==0 else -1
                    turn_direction=1 if (hslot//10)%2==0 else -1
                    vx=direction*high_magnitude() if hkind=='translation' else 0.
                    yaw=turn_direction*float(self.rng.choice([.375,.75])) if hkind=='yaw' else 0.
                    low,high=self.stage.base_height_range
                    if self.rng.random()<.5:
                        low=float(self.rng.uniform(low,.265));high=float(self.rng.uniform(.275,high))
                    heights=(low,high) if self.rng.random()<.5 else (high,low)
                    schedule=[(0,0.,0.,.27),(3,vx,yaw,.27),
                        (8,vx,yaw,heights[0]),(14,vx,yaw,heights[1]),(20,0.,0.,.27)]
                    self._switch_task='height_'+hkind
                    self._switch_schedule=[(round(t/dt),v,y,h) for t,v,y,h in schedule]
                elif (sampling=='phased_motion_expand200'
                                  or (sampling=='phased_motion_noise160'
                                      and self.rng.random()<.5)):
                    low,high=self.stage.base_height_range
                    height=float(self.rng.choice([low,.27,high,self.rng.uniform(low,high)]))
                    expanded=[(t,v,y,height if v or y else .27) for t,v,y in schedule]
                    if self._switch_task=='stand' and task_slot in (5,15):
                        expanded=[(0,0.,0.,.27),(3,0.,0.,low),(10,0.,0.,high),(17,0.,0.,.27)]
                        self._switch_task='stand_height'
                    elif self._switch_task.startswith('staged_steady'):
                        v=expanded[-1][1]
                        expanded += [(10,v,0.,low),(17,v,0.,high)]
                    elif self._switch_task.startswith('arc_stop'):
                        _,v,y,h=expanded[1]
                        expanded.insert(2,(10,v,y,high if h<.27 else low))
                    self._switch_schedule=[(round(t/dt),v,y,h) for t,v,y,h in expanded]
                else:
                    self._switch_schedule=[(round(t/dt),vx,yaw) for t,vx,yaw in schedule]
            self._apply_switch_schedule()
            return
        if sampling in PHASE_SAMPLERS:
            slot=self.sampling_rank+sampling_episode+self._command_index
            self._command_index+=1
            mode=PHASE_MODES[sampling][slot%20]
            target=np.zeros(5,dtype=np.float64)
            lo,hi=self.stage.base_height_range;draw=self.rng.random()
            target[3]=lo if draw<.1 else hi if draw<.2 else self.rng.uniform(lo,hi)
            if mode in (1,3):
                if sampling in ('phased_balance','phased_recover'):mag=self.rng.uniform(.1,.5)
                else:
                    band=self.rng.random()
                    mag=(self.rng.uniform(1.,1.5) if band<.8 else
                         self.rng.uniform(.1,1.) if band<.9 else self.rng.uniform(1.5,2.))
                target[0]=(-1. if self.rng.random()<.6 else 1.)*mag
            if sampling=='phased_recover' and mode in (2,4):
                target[2]=(1. if mode==2 else -1.)*self.rng.uniform(.2,.5)
            elif mode in (2,3):target[2]=self.rng.uniform(*self.stage.yaw_range)
            self.command_target[:]=target;self.command[:]=target
            self.command_steps_left=int(self.rng.integers(*self.stage.long_command_hold_steps))
            return
        if sampling in ('all_commands','all_commands_motion'):
            # Eight workers cover all four modes in their very first rollout.
            slot=self.sampling_rank+sampling_episode+self._command_index
            motion=sampling=='all_commands_motion'
            mode=(0,1,1,1,1,2,3,3)[slot%8] if motion else slot%4
            self._command_index+=1
            target=np.zeros(5,dtype=np.float64)
            lo,hi=self.stage.base_height_range
            draw=self.rng.random()
            target[3]=lo if draw<.1 else hi if draw<.2 else self.rng.uniform(lo,hi)
            if mode in (1,3):
                if motion:
                    sign=1 if slot%2==0 else -1
                    bound=self.stage.vx_range[1] if sign>0 else -self.stage.vx_range[0]
                    target[0]=sign*(bound if self.rng.random()<.2 else self.rng.uniform(0.,bound))
                else:
                    target[0]=self.rng.uniform(*self.stage.vx_range)
            if mode in (2,3):target[2]=self.rng.uniform(*self.stage.yaw_range)
            self.command_target[:]=target
            self.command[:]=target
            # The acceptance protocol measures 21 s of a constant command, so part
            # of the episodes must hold one command long enough to reach steady
            # state; short holds alone leave the steady-state offset untaught.
            if self.stage.long_command_prob>0 and self.rng.random()<self.stage.long_command_prob:
                self.command_steps_left=int(self.rng.integers(*self.stage.long_command_hold_steps))
            else:
                self.command_steps_left=int(self.rng.integers(*self.stage.command_hold_steps))
            return
        if sampling=='low_band':
            super()._sample_command()
            vx=float(self.command_target[0])
            if abs(vx)>1e-12:
                vx=float(np.sign(vx)*(.25+.25*np.clip(abs(vx)/2.,0.,1.)))
                self.command_target[0]=vx
                self.command[0]=vx
            return
        if self._launch_goal is None:
            self._launch_goal=(STRATIFIED_GOALS[(self.sampling_rank+sampling_episode)%len(STRATIFIED_GOALS)]
                               if sampling=='startup_stratified' else
                               float(self.rng.choice(STARTUP_GOALS[sampling],
                                p=STARTUP_PROBABILITIES[sampling]))
                               if sampling in STARTUP_SAMPLERS else
                               float(self.rng.choice([-.5,-.25,.25,.5])))
        launch_step=round(3./self.params.control_dt)
        vx=0. if self.steps<launch_step else self._launch_goal
        ramping=False
        if sampling=='startup_mixed_ramp' and self.steps>=launch_step:
            if self._launch_ramp is None:self._launch_ramp=bool(self.rng.random()<.5)
            if self._launch_ramp:
                vx=float(np.sign(vx)*min(abs(vx),RAMP_ACCEL_M_S2*(self.steps-launch_step)*self.params.control_dt))
                ramping=abs(vx)<abs(self._launch_goal)
        self.command_target[:]=[0. if self.steps<launch_step else self._launch_goal,0.,0.,.27,0.]
        self.command[:]=[vx,0.,0.,.27,0.]
        self.command_steps_left=max(1,(launch_step-self.steps) if self.steps<launch_step
                                    else 1 if ramping else self.stage.episode_steps-self.steps+1)
