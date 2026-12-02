"""Check measured readiness to change curriculum phase; not final acceptance."""
import argparse
import json
import hashlib
from pathlib import Path


def check(result, phase):
    errors=[]
    if result.get('diagnostic_slew_override') is not None or result.get('probe_speed') is not None:
        errors.append('Diagnostic speed/reference probes cannot authorize curriculum advancement')
    if phase=='standup':
        seeds=result.get('seeds',[])
        if len(set(seeds))<3:errors.append('Require at least three distinct evaluation seeds')
        start=result.get('standup_start')
        if start not in ('ground','standing') or result.get('initial_body_ground_probability')!=(1. if start=='ground' else 0.):
            errors.append('Missing forced standup initial state')
        if not result.get('noise') or result.get('noise_scale')!=1. or result.get('fall_only') or result.get('diagnostic_no_target_filter'):
            errors.append('Standup gate requires original noise, filters and terminations')
        if result.get('command_profiles')!={'stand':[[0,0.]]}:errors.append('Standup gate requires a held zero-speed command')
        for seed in seeds:
            rows=[r for r in result.get('episodes',[]) if r.get('seed')==seed and r.get('profile')=='stand']
            if len(rows)!=1 or not rows[0].get('standup',{}).get('pass_standup'):
                errors.append(f'standup/{seed}: rise/standing gate failed or missing')
        return errors
    if phase in ('speed_quality','motion_noise','motion_expand','stance_repair','height_tracking'):
        from diagnose_replay_transitions import quality_profiles,QUALITY_LIMITS,motion_profiles,MOTION_LIMITS,motion_expansion_profiles,STANCE_LIMITS,height_tracking_profiles
        expanded=phase=='motion_expand'
        height=phase=='height_tracking'
        motion=phase in ('motion_noise','motion_expand','stance_repair','height_tracking')
        cap=result.get('motion_speed') if motion else result.get('quality_speed')
        if cap not in ((2.,) if expanded else (1.2,1.5,1.6)):return errors+['Invalid quality curriculum speed']
        allowed=('joint_tracking_phase_motion_noise120','joint_tracking_phase_motion_support120') if motion else ('joint_tracking_phase_speed_quality'+str(round(cap*100)),
                'joint_tracking_phase_speed_quality_repair'+str(round(cap*100)))
        if expanded:allowed=('joint_tracking_phase_motion_expand200',)
        if phase=='stance_repair' or height:
            from uz05.spec import MOTION_REFINE_STAGES
            allowed=('joint_tracking_phase_stance_repair120',*MOTION_REFINE_STAGES.values())
            if not result.get('height_tracking' if height else 'stance_repair') or result.get('stance_limits')!=STANCE_LIMITS:
                errors.append('Physical stance protocol/limits missing or changed')
        if result.get('trained_stage') not in allowed:
            errors.append('Quality evaluation must match its trained stage')
        if result.get('quality_limits')!=QUALITY_LIMITS:errors.append('Motion-quality thresholds missing or changed')
        reference=result.get('command_reference',{})
        expected_reference={'vx_slew_rate_m_s2':.8,'height_target_m':.27}
        if expanded:expected_reference={'vx_slew_rate_m_s2':1.,'height_range_m':[.24,.30],'height_nominal_m':.27}
        if height:expected_reference={'vx_slew_rate_m_s2':.8,'height_range_m':[.24,.30],'height_nominal_m':.27}
        if motion:
            from uz05.ppo import training_objective_contract
            expected_reference['yaw_slew_rate_rad_s2']=1.
            motion_cap_ok=cap==2. if expanded else cap in (1.2,1.6)
            if not motion_cap_ok or result.get('motion_limits')!=MOTION_LIMITS:errors.append('Motion coverage/limits missing or changed')
            if expanded and not result.get('motion_expansion'):errors.append('Expanded motion protocol required')
            if result.get('training_objective')!=training_objective_contract('joint_tracking_phase_motion_noise120'):errors.append('Sensor-consistency training objective missing or changed')
        if reference!=expected_reference or result.get('height_tolerance_m')!=.005:
            errors.append('Require trained command reference and 5mm height tolerance')
        if result.get('noise_scale')!=1. or not result.get('noise') or result.get('diagnostic_no_target_filter') or result.get('fall_only'):
            errors.append('Require original observation noise, target filters and terminations')
        if not result.get('priority_by_speed'):errors.append('Speed-priority evaluation required')
        seeds=result.get('seeds',[])
        if len(set(seeds))<3:errors.append('Require at least three distinct evaluation seeds')
        arc_yaw = .75 if cap == 1.6 else .5
        if motion and not (height or expanded) and result.get('arc_yaw_rate',arc_yaw)!=arc_yaw:
            errors.append('Require the trained motion yaw envelope')
        profiles=height_tracking_profiles(cap,result.get('arc_yaw_rate',.75)) if height else motion_expansion_profiles() if expanded else motion_profiles(cap,arc_yaw) if motion else quality_profiles(cap)
        if height and (cap!=1.6 or result.get('arc_yaw_rate')!=.75):errors.append('Require trained 1.6m/s and 0.75rad/s height protocol')
        if height and result.get('command_profiles')!=json.loads(json.dumps(profiles)):
            errors.append('Height command profiles missing or changed')
        for name,schedule in profiles.items():
            stationary=len(schedule)==1
            required_schedule=schedule if stationary else schedule[1:]
            for seed in seeds:
                rows=[r for r in result.get('episodes',[]) if r['profile']==name and r['seed']==seed]
                if len(rows)!=1:errors.append(f'Missing/duplicate {name}/{seed}');continue
                row=rows[0]
                if row['survival_s']<24. or row['reason']!='time_limit':errors.append(f'{name}/{seed}: did not survive 24s')
                required=[s for s in row.get('segment_metrics',[]) if stationary or s['start_s']>=3.]
                observed=[(s['start_s'],s['command_vx_m_s'],s.get('command_yaw_rate_rad_s')) for s in required] if motion else [(s['start_s'],s['command_vx_m_s']) for s in required]
                expected=[(item[0],item[1],item[2] if len(item)==3 else 0.) for item in required_schedule] if motion else required_schedule
                if expanded or height:
                    observed=[(s['start_s'],s['command_vx_m_s'],s.get('command_yaw_rate_rad_s'),s.get('command_height_m')) for s in required]
                    expected=[(item[0],item[1],item[2] if len(item)>=3 else 0.,item[3] if len(item)>=4 else .27) for item in required_schedule]
                if observed!=expected:
                    errors.append(f'{name}/{seed}: incomplete command coverage')
                for segment in required:
                    if any(not segment.get(key,False) for key in ('progression_pass','height_tracking_pass','motion_quality_pass','leg_length_pass')):
                        errors.append(f'{name}/{seed}/{segment["start_s"]}: tracking/motion quality failed')
                    if phase=='stance_repair' or height:
                        if not segment.get('stance_alignment_pass',False) or any(
                                window_value is None or not (0.<=window_value<=limit)
                                for key,limit in STANCE_LIMITS.items()
                                for window_value in [(segment.get('last5s') or {}).get(key)]):
                            errors.append(f'{name}/{seed}: physical fore/aft coordination failed')
                    if (expanded or height or name.startswith('arc_')) and not segment.get('combined_tracking_pass',False):errors.append(f'{name}/{seed}: simultaneous vx/yaw tracking failed')
                    window=segment.get('last5s') or {}
                    if height and not window.get('height_inband_fraction',0.)>=.95:
                        errors.append(f'{name}/{seed}: height within 5mm less than 95%')
                    if window.get('wheel_current_limit_fraction',1.)>.01 or window.get('leg_saturation_fraction',1.)>.01:
                        errors.append(f'{name}/{seed}: steady actuator limiting exceeds 1%')
        return errors
    if phase in ('speed_expand','speed_recover'):
        if phase=='speed_recover':
            reference=result.get('command_reference',{})
            if result.get('expand_speed')!=.8 or reference.get('vx_slew_rate_m_s2')!=.4:
                errors.append('speed_recover requires +/-0.8m/s with the trained 0.4m/s^2 reference')
            if reference.get('height_target_m')!=.27 or result.get('height_tolerance_m')!=.005:
                errors.append('speed_recover requires 0.27m height and 5mm height evaluation')
        seeds=result.get('seeds',[])
        if len(set(seeds))<3:errors.append('Require at least three distinct evaluation seeds')
        if not result.get('priority_by_speed'):errors.append('Speed-priority evaluation required')
        cap=result.get('expand_speed')
        if cap not in (.8,1.,1.25,1.5):errors.append('Missing/invalid curriculum speed')
        starts_by_task={'recover':[0],'steady':[3,6],'stop':[3,6,13,16],
                        'low':[3,9,17],'launch':[3],'reversal':[3,10],'reversal_high':[3,10]}
        names=['expand_stand']+[f'expand_{task}_{direction}' for direction in ('forward','reverse') for task in starts_by_task]
        for name in names:
            for seed in seeds:
                rows=[r for r in result.get('episodes',[]) if r['profile']==name and r['seed']==seed]
                if len(rows)!=1:errors.append(f'Missing/duplicate {name}/{seed}');continue
                row=rows[0]
                if row['survival_s']<24. or row['reason']!='time_limit':errors.append(f'{name}/{seed}: did not survive 24s')
                segments=row.get('segment_metrics',[])
                stationary=name=='expand_stand' or name.startswith('expand_recover_')
                required=[s for s in segments if s['start_s']>=3. or stationary]
                starts=[0] if stationary else starts_by_task[name.split('_')[1]]
                if sorted(s['start_s'] for s in required)!=starts:errors.append(f'{name}/{seed}: incomplete transition coverage')
                for s in required:
                    goal=abs(s['command_vx_m_s'])
                    priority='stand_recover' if goal==0 else 'transition_stability' if goal<.8 else 'high_speed_precision'
                    if s.get('priority')!=priority:errors.append(f'{name}/{seed}: incorrect speed priority')
                    if phase=='speed_recover' and not s.get('height_tracking_pass',False):errors.append(f'{name}/{seed}: height tracking failed or missing')
                if not required or any(not s.get('progression_pass',False) for s in required):errors.append(f'{name}/{seed}: priority-specific criteria failed')
                if ('_steady_' in name or '_launch_' in name) and not any(abs(s['command_vx_m_s'])==cap and s.get('priority')=='high_speed_precision' for s in required):errors.append(f'{name}/{seed}: high-speed tracking not evaluated')
        return errors
    rows=result['episodes']
    expected=({'stand'} if phase=='move' else
              {'stand','launch_p0.5','launch_m0.5'} if phase=='track' else
              {'stand','launch_p1.25','launch_m1.25'})
    seeds=result['config']['seeds']
    if len(set(seeds))<3:errors.append('Require at least three distinct evaluation seeds')
    for task in expected:
        for seed in seeds:
            found=[r for r in rows if r['task']==task and r['seed']==seed]
            if len(found)!=1:
                errors.append(f'Missing/duplicate {task} seed {seed}');continue
            r=found[0]
            # Track is explicitly corrective training for a surviving tilted
            # policy. Requiring already-corrected roll would prevent entry.
            limits={'pitch_rms_deg':10.,'roll_rms_deg':20. if phase=='track' else 5.,'height_mae_m':.04}
            if r['survival_s']<24. or not r['success']:
                errors.append(f'{task}/{seed}: did not survive 24 s')
            for name,limit in limits.items():
                if not 0<=r[name]<=limit:errors.append(f'{task}/{seed}: {name}={r[name]:.4g} > {limit}')
            if task=='stand' and not 0<=r['vx_rmse_m_s']<=.1:
                errors.append(f'{task}/{seed}: stationary vx RMSE > 0.1 m/s')
    if phase in ('refine','track'):
        speed='0.5' if phase=='track' else '1.25'
        minimum_vx=.25 if phase=='track' else .625
        for task,sign in [('launch_p'+speed,1),('launch_m'+speed,-1)]:
            for seed in seeds:
                s=[s for s in result['segments'] if s['task']==task and s['seed']==seed and s['start_s']==3.]
                if len(s)!=1 or not s[0]['complete'] or s[0]['steady_vx'] is None or not sign*s[0]['steady_vx']>=minimum_vx:
                    errors.append(f'{task}/{seed}: steady motion has not reached half the command')
    return errors


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('--phase',choices=['move','track','refine','speed_expand','speed_recover','speed_quality','motion_noise','motion_expand','stance_repair','height_tracking','standup'],required=True)
    p.add_argument('--domain',choices=['nominal','randomized'])
    p.add_argument('--checkpoint',type=Path);p.add_argument('--max-speed',type=float)
    a=p.parse_args();result=json.loads(a.results.read_text());errors=check(result,a.phase)
    if a.domain is not None and result.get('nominal')!=(a.domain=='nominal'):errors.append('Evaluation domain mismatch')
    if a.max_speed is not None and result.get('expand_speed')!=a.max_speed:errors.append('Evaluation speed does not match source curriculum')
    if a.checkpoint is not None:
        cp=a.checkpoint.with_suffix('')
        if hashlib.sha256(Path(str(cp)+'.zip').read_bytes()).hexdigest()!=result.get('checkpoint_sha256'):errors.append('Evaluation checkpoint identity mismatch')
    print(json.dumps({'phase':a.phase,'ready':not errors,'errors':errors},indent=2))
    raise SystemExit(bool(errors))
