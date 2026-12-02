"""A completed run must not be mistaken for a retained-skill improvement."""
import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_refinement import assess

def fixture():
 config=dict(tasks=['stand','forward','reverse'],seeds=[1],thresholds={'relative_speed_band':.05},model_xml_sha256='same',schedules={},domain_randomization=False,observation_noise=True,moving_starts=False,pushes=False,duration_s=24)
 return dict(config=config,task_metrics=[dict(task=t,seed=1,posture_success=int(t!='reverse'),composite_success=int(t!='reverse')) for t in config['tasks']])
class RefinementGateTests(unittest.TestCase):
 def test_standup_gate_requires_rise_deadline_and_complete_stable_tail(self):
  import numpy as np
  from diagnose_replay_transitions import standup_metrics
  dt=.008;t=np.arange(1,3001)*dt
  a={key:np.zeros_like(t) for key in ('vx','yaw_rate','pitch','roll','body_contact')}
  a.update(time=t,height=np.full_like(t,.27),support=np.ones_like(t))
  a['height'][t<1.]=.109
  self.assertTrue(standup_metrics(a,dt,24.,True)['pass_standup'])
  short={key:value[:200] for key,value in a.items()}
  self.assertFalse(standup_metrics(short,dt,24.,True)['pass_standup'])
  a['height'][t<4.]=.109
  self.assertFalse(standup_metrics(a,dt,24.,True)['pass_standup'])
  a['height'][:]=.27;a['body_contact'][t>19.]=1.
  self.assertFalse(standup_metrics(a,dt,24.,True)['pass_standup'])

 def test_standup_gate_requires_both_protocol_and_each_seed(self):
  from check_phased_gate import check
  result=dict(seeds=[1,2,3],standup_start='ground',initial_body_ground_probability=1.,
              noise=True,noise_scale=1.,command_profiles={'stand':[[0,0.]]},
              episodes=[dict(profile='stand',seed=s,standup={'pass_standup':True}) for s in [1,2,3]])
  self.assertEqual(check(result,'standup'),[])
  missing=copy.deepcopy(result);missing['episodes'].pop()
  self.assertTrue(check(missing,'standup'))
  mixed=copy.deepcopy(result);mixed['initial_body_ground_probability']=.2
  self.assertTrue(check(mixed,'standup'))

 def test_parallel_worker_failure_cancels_peers_without_publishing_summary(self):
  import tempfile
  from types import SimpleNamespace
  from unittest.mock import Mock,patch
  from diagnose_replay_transitions import parallel_evaluation
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);(root/'checkpoint.zip').write_bytes(b'checkpoint')
   args=SimpleNamespace(workers=2,output=root/'eval',checkpoint=str(root/'checkpoint'),seeds=[1],no_plots=True)
   failed=Mock();failed.poll.return_value=1
   running=Mock();running.poll.return_value=None
   with patch('subprocess.Popen',side_effect=[failed,running]),patch('os.sched_getaffinity',return_value={0,1}):
    with self.assertRaisesRegex(RuntimeError,'worker 0 failed'):
     parallel_evaluation(args,{'stand':[(0,0.)],'forward':[(0,1.)]})
   running.terminate.assert_called_once()
   self.assertFalse((args.output/'summary.json').exists())
   self.assertTrue((args.output/'evaluation_error.log').exists())

 def test_parallel_merge_preserves_order_and_rejects_incomplete_or_mixed_results(self):
  from diagnose_replay_transitions import merge_evaluation_parts
  profiles={'stand':[(0,0.)],'forward':[(0,0.),(3,1.2)]};seeds=[1,2,3]
  parts=[dict(checkpoint_sha256='same',noise=True,seeds=seeds,command_profiles={name:[list(item) for item in schedule]},
      episodes=[dict(profile=name,seed=seed,survival_s=24.) for seed in seeds]) for name,schedule in profiles.items()]
  merged=merge_evaluation_parts(parts[::-1],profiles,seeds,'same')
  self.assertEqual([(r['profile'],r['seed']) for r in merged['episodes']],[(n,s) for n in profiles for s in seeds])
  bad=copy.deepcopy(parts);bad[0]['episodes'].pop()
  with self.assertRaisesRegex(ValueError,'coverage'):merge_evaluation_parts(bad,profiles,seeds,'same')
  bad=copy.deepcopy(parts);bad[0]['episodes'].append(bad[0]['episodes'][0])
  with self.assertRaisesRegex(ValueError,'Duplicate episode'):merge_evaluation_parts(bad,profiles,seeds,'same')
  bad=copy.deepcopy(parts);bad[1]['checkpoint_sha256']='other'
  with self.assertRaisesRegex(ValueError,'identity'):merge_evaluation_parts(bad,profiles,seeds,'same')
  bad=copy.deepcopy(parts);bad[1]['noise']=False
  with self.assertRaisesRegex(ValueError,'protocol'):merge_evaluation_parts(bad,profiles,seeds,'same')

 def test_expanded_motion_gate_requires_height_and_full_range_coverage(self):
  from check_phased_gate import check
  from diagnose_replay_transitions import motion_expansion_profiles,QUALITY_LIMITS,MOTION_LIMITS
  from uz05.ppo import training_objective_contract
  stage='joint_tracking_phase_motion_expand200'
  result=dict(seeds=[1,2,3],priority_by_speed=True,motion_speed=2.,motion_expansion=True,
    trained_stage=stage,quality_limits=QUALITY_LIMITS,motion_limits=MOTION_LIMITS,
    training_objective=training_objective_contract(stage),
    command_reference={'vx_slew_rate_m_s2':1.,'yaw_slew_rate_rad_s2':1.,'height_range_m':[.24,.30],'height_nominal_m':.27},
    noise=True,noise_scale=1.,height_tolerance_m=.005,episodes=[])
  profiles=motion_expansion_profiles()
  self.assertEqual(len(profiles),92)
  for name,schedule in profiles.items():
   segments=[dict(start_s=item[0],command_vx_m_s=item[1],command_yaw_rate_rad_s=item[2] if len(item)>=3 else 0.,
     command_height_m=item[3] if len(item)>=4 else .27,progression_pass=True,height_tracking_pass=True,
     motion_quality_pass=True,leg_length_pass=True,combined_tracking_pass=True,
     last5s={'wheel_current_limit_fraction':0.,'leg_saturation_fraction':0.}) for item in schedule]
   result['episodes'].extend(dict(profile=name,seed=seed,survival_s=24.,reason='time_limit',segment_metrics=copy.deepcopy(segments)) for seed in result['seeds'])
  self.assertEqual(check(result,'motion_expand'),[])
  bad=copy.deepcopy(result);bad['episodes']=[r for r in bad['episodes'] if not r['profile'].startswith('wide_height')]
  self.assertTrue(check(bad,'motion_expand'))
  bad=copy.deepcopy(result);bad['episodes'][-1]['segment_metrics'][1]['command_height_m']=.27
  self.assertTrue(check(bad,'motion_expand'))
  bad=copy.deepcopy(result);bad['episodes'][-1]['segment_metrics'][1]['combined_tracking_pass']=False
  self.assertTrue(check(bad,'motion_expand'))

 def test_motion_cli_accepts_support_stage_before_creating_environment(self):
  import json,tempfile
  from unittest.mock import patch
  from diagnose_replay_transitions import main
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);checkpoint=root/'checkpoint';output=root/'eval'
   for stage,protocol in (('joint_tracking_phase_motion_support120',['--motion-speed','1.2']),
                          ('joint_tracking_phase_stance_repair120',['--stance-repair']),
                          *((f'joint_tracking_phase_motion_refine_{target}120',['--stance-repair']) for target in ('yaw','leg','joint','plateau')),
                          ('joint_tracking_phase_motion_expand200',['--motion-expand']),
                          ('joint_tracking_phase_motion_refine_speed160',['--height-tracking']),
                          ('joint_tracking_phase_motion_refine_priority160',['--stance-repair']),
                          ('joint_tracking_phase_motion_refine_height160',['--stance-repair']),
                          ('joint_tracking_phase_motion_refine_leg160',['--stance-repair'])):
    Path(str(checkpoint)+'_contract.json').write_text(json.dumps({'stage':stage}))
    with patch.object(sys,'argv',['diagnose_replay_transitions',str(checkpoint),'--output',str(output),*protocol]), \
         patch('diagnose_replay_transitions.require_compatible_contract'), \
         patch('diagnose_replay_transitions.env_params_for_stage',side_effect=RuntimeError('stage accepted')):
     with self.assertRaisesRegex(RuntimeError,'stage accepted'):main()

 def test_height_gate_requires_full_protocol_and_occupancy(self):
  import json
  from check_phased_gate import check
  from diagnose_replay_transitions import height_tracking_profiles,QUALITY_LIMITS,MOTION_LIMITS,STANCE_LIMITS
  from uz05.ppo import training_objective_contract
  stage='joint_tracking_phase_motion_refine_speed160';profiles=height_tracking_profiles()
  result=dict(seeds=[1,2,3],height_tracking=True,priority_by_speed=True,motion_speed=1.6,arc_yaw_rate=.75,
    trained_stage=stage,quality_limits=QUALITY_LIMITS,motion_limits=MOTION_LIMITS,stance_limits=STANCE_LIMITS,
    training_objective=training_objective_contract(stage),
    command_reference={'vx_slew_rate_m_s2':.8,'yaw_slew_rate_rad_s2':1.,'height_range_m':[.24,.30],'height_nominal_m':.27},
    noise=True,noise_scale=1.,height_tolerance_m=.005,command_profiles=json.loads(json.dumps(profiles)),episodes=[])
  for name,schedule in profiles.items():
   segments=[dict(start_s=t,command_vx_m_s=v,command_yaw_rate_rad_s=y,command_height_m=h,
      progression_pass=True,height_tracking_pass=True,motion_quality_pass=True,leg_length_pass=True,
      combined_tracking_pass=True,stance_alignment_pass=True,
      last5s={'height_inband_fraction':1.,'wheel_current_limit_fraction':0.,'leg_saturation_fraction':0.,
              'fore_aft_difference_rms_m':0.,'fore_aft_difference_p95_m':0.}) for t,v,y,h in schedule]
   result['episodes'].extend(dict(profile=name,seed=seed,survival_s=24.,reason='time_limit',segment_metrics=copy.deepcopy(segments)) for seed in result['seeds'])
  self.assertEqual(check(result,'height_tracking'),[])
  result['episodes'][0]['segment_metrics'][2]['last5s']['height_inband_fraction']=.94
  self.assertTrue(check(result,'height_tracking'))
  result['episodes'].pop()
  self.assertTrue(check(result,'height_tracking'))
 def test_direction_tradeoff_is_rejected(self):
  a=fixture();b=copy.deepcopy(a);b['task_metrics'][1]['composite_success']=0;b['task_metrics'][2].update(posture_success=1,composite_success=1)
  r=assess(a,b);self.assertFalse(r['candidate_passes_gate']);self.assertEqual(len(r['regressions']),1)
 def test_unchanged_is_not_an_upgrade_and_retained_gain_passes(self):
  a=fixture();self.assertFalse(assess(a,a)['candidate_passes_gate']);b=copy.deepcopy(a);b['task_metrics'][2].update(posture_success=1,composite_success=1);self.assertTrue(assess(a,b)['candidate_passes_gate'])
 def test_unmatched_or_incomplete_data_rejected(self):
  a=fixture();b=copy.deepcopy(a);b['config']['seeds']=[2]
  with self.assertRaises(ValueError):assess(a,b)
  b=copy.deepcopy(a);b['task_metrics'].pop()
  with self.assertRaises(ValueError):assess(a,b)
 def test_quality_gate_requires_noise_geometry_and_both_speed_levels(self):
  from check_phased_gate import check
  from diagnose_replay_transitions import quality_profiles,QUALITY_LIMITS
  result=dict(seeds=[1,2,3],priority_by_speed=True,quality_speed=1.2,
    trained_stage='joint_tracking_phase_speed_quality120',quality_limits=QUALITY_LIMITS,
    command_reference={'vx_slew_rate_m_s2':.8,'height_target_m':.27},
    noise=True,noise_scale=1.,height_tolerance_m=.005,episodes=[])
  for name,schedule in quality_profiles(1.2).items():
   segments=[dict(start_s=t,command_vx_m_s=v,progression_pass=True,height_tracking_pass=True,
     motion_quality_pass=True,leg_length_pass=True,last5s={'wheel_current_limit_fraction':0.,'leg_saturation_fraction':0.}) for t,v in schedule]
   result['episodes'].extend(dict(profile=name,seed=seed,survival_s=24.,reason='time_limit',segment_metrics=copy.deepcopy(segments)) for seed in result['seeds'])
  self.assertEqual(check(result,'speed_quality'),[])
  self.assertEqual(check({**result,'trained_stage':'joint_tracking_phase_speed_quality_repair120'},'speed_quality'),[])
  for field,value in (('noise_scale',0.),('quality_limits',{}),('probe_speed',1.2)):
   self.assertTrue(check({**result,field:value},'speed_quality'))
  for key in ('motion_quality_pass','leg_length_pass','height_tracking_pass'):
   bad=copy.deepcopy(result);bad['episodes'][0]['segment_metrics'][0][key]=False
   self.assertTrue(check(bad,'speed_quality'))
  bad=copy.deepcopy(result);bad['episodes']=[r for r in bad['episodes'] if '_080_' not in r['profile']]
  self.assertTrue(check(bad,'speed_quality'))

 def test_motion_gate_requires_four_quadrants_and_simultaneous_tracking(self):
  from check_phased_gate import check
  from diagnose_replay_transitions import motion_profiles,QUALITY_LIMITS,MOTION_LIMITS
  from uz05.ppo import training_objective_contract
  result=dict(seeds=[1,2,3],priority_by_speed=True,motion_speed=1.2,
    trained_stage='joint_tracking_phase_motion_noise120',quality_limits=QUALITY_LIMITS,motion_limits=MOTION_LIMITS,
    training_objective=training_objective_contract('joint_tracking_phase_motion_noise120'),
    command_reference={'vx_slew_rate_m_s2':.8,'height_target_m':.27,'yaw_slew_rate_rad_s2':1.},
    noise=True,noise_scale=1.,height_tolerance_m=.005,episodes=[])
  for name,schedule in motion_profiles(1.2).items():
   segments=[dict(start_s=item[0],command_vx_m_s=item[1],command_yaw_rate_rad_s=item[2] if len(item)==3 else 0.,
     progression_pass=True,height_tracking_pass=True,motion_quality_pass=True,leg_length_pass=True,combined_tracking_pass=True,
     last5s={'wheel_current_limit_fraction':0.,'leg_saturation_fraction':0.}) for item in schedule]
   result['episodes'].extend(dict(profile=name,seed=seed,survival_s=24.,reason='time_limit',segment_metrics=copy.deepcopy(segments)) for seed in result['seeds'])
  self.assertEqual(check(result,'motion_noise'),[])
  self.assertEqual(check({**result,'trained_stage':'joint_tracking_phase_motion_support120'},'motion_noise'),[])
  from diagnose_replay_transitions import STANCE_LIMITS
  stance=copy.deepcopy(result)
  stance.update(trained_stage='joint_tracking_phase_stance_repair120',stance_repair=True,stance_limits=STANCE_LIMITS)
  for row in stance['episodes']:
   for segment in row['segment_metrics']:
    segment['stance_alignment_pass']=True
    segment['last5s'].update(fore_aft_difference_rms_m=.003,fore_aft_difference_p95_m=.006)
  self.assertEqual(check(stance,'stance_repair'),[])
  for target in ('yaw','leg','joint','plateau'):
   self.assertEqual(check({**stance,'trained_stage':f'joint_tracking_phase_motion_refine_{target}120'},'stance_repair'),[])
  self.assertTrue(check({**stance,'stance_limits':{}},'stance_repair'))
  stance['episodes'][0]['segment_metrics'][0]['last5s']['fore_aft_difference_rms_m']=.047
  self.assertTrue(check(stance,'stance_repair'))  # reject even if stored pass flags claim success
  bad=copy.deepcopy(result);bad['episodes']=[row for row in bad['episodes'] if not row['profile'].startswith('arc_')]
  self.assertTrue(check(bad,'motion_noise'))
  bad=copy.deepcopy(result);row=next(row for row in bad['episodes'] if row['profile'].startswith('arc_'))
  row['segment_metrics'][1]['combined_tracking_pass']=False
  self.assertTrue(check(bad,'motion_noise'))
  row['segment_metrics'][1]['combined_tracking_pass']=True;row['segment_metrics'][1]['command_yaw_rate_rad_s']=0.
  self.assertTrue(check(bad,'motion_noise'))
  self.assertTrue(check({**result,'training_objective':None},'motion_noise'))

 def test_motion_metrics_reject_straight_motion_with_missing_yaw(self):
  import numpy as np
  from diagnose_replay_transitions import motion_segment_metrics
  t=np.arange(1,3001)*.008;n=len(t);moving=(t>3)&(t<=16)
  a=dict(time=t,vx=moving.astype(float)*1.2,yaw_rate=moving.astype(float)*.5,body_vy=np.zeros(n),
    wheel_current_samples_a=np.zeros((n,4,2)),com_forward_offset_m=np.zeros(n),pitch=np.zeros(n),height=np.full(n,.27),
    tilt_rate_rad_s=np.zeros(n),hold_error_m=np.zeros(n),raw=np.zeros((n,4)),leg_lengths_m=np.full((n,2),.21),
    joint_velocity=np.zeros((n,4)),actual=np.zeros((n,4)),tendon_upper_margin_m=np.ones(n),saturation=np.zeros(n),body_contact=np.zeros(n))
  schedule=[(0,0.,0.),(3,1.2,.5),(16,0.,0.)]
  result=motion_segment_metrics(a,schedule,.008,10,arc=True)
  self.assertTrue(result[1]['progression_pass']);self.assertTrue(result[1]['combined_tracking_pass'])
  a['yaw_rate'][:]=0.
  result=motion_segment_metrics(a,schedule,.008,10,arc=True)
  self.assertTrue(result[1]['stable_speed_last5s']);self.assertFalse(result[1]['combined_tracking_pass']);self.assertFalse(result[1]['progression_pass'])
  a['yaw_rate']=moving.astype(float)*.5;a['body_vy'][:]=.1
  self.assertFalse(motion_segment_metrics(a,schedule,.008,10,arc=True)[1]['combined_tracking_pass'])
  # A commanded height change must be graded against its time-varying target,
  # rather than treating every legitimate 0.24/0.30m hold as a 0.27m error.
  a['vx']=(t>3).astype(float)*1.2;a['yaw_rate']=(t>3).astype(float)*.5;a['body_vy'][:]=0
  a['height_target']=np.where((t>3)&(t<=10),.24,np.where((t>10)&(t<=17),.30,.27))
  a['height']=a['height_target']+.002
  schedule=[(0,0.,0.,.27),(3,1.2,.5,.24),(10,1.2,.5,.30),(17,1.2,.5,.27)]
  segments=motion_segment_metrics(a,schedule,.008,10,arc=True)
  for segment in segments[1:]:
   self.assertTrue(segment['height_tracking_pass']);self.assertTrue(segment['progression_pass'])
   self.assertAlmostEqual(segment['last5s']['height_mae_m'],.002)
  a['height'][:]=.27
  self.assertFalse(motion_segment_metrics(a,schedule,.008,10,arc=True)[1]['height_tracking_pass'])
  from diagnose_replay_transitions import STANCE_LIMITS
  a['height']=a['height_target']+.002
  a['fore_aft']=np.tile([.02,.02],(n,1))
  good=motion_segment_metrics(a,schedule,.008,10,arc=True,stance_limits=STANCE_LIMITS)
  self.assertTrue(good[1]['stance_alignment_pass'])
  a['fore_aft'][:]=[.0235,-.0235]
  bad=motion_segment_metrics(a,schedule,.008,10,arc=True,stance_limits=STANCE_LIMITS)
  self.assertFalse(bad[1]['stance_alignment_pass']);self.assertFalse(bad[1]['progression_pass'])
  a['leg_lengths_m'][moving,1]+=.008
  changed=motion_segment_metrics(a,schedule,.008,10,arc=True)
  self.assertAlmostEqual(changed[1]['last5s']['leg_length_difference_peak_m'],.008)
  self.assertEqual(changed[1]['last5s']['leg_length_difference_inband_fraction'],0.)

 def test_expansion_requires_direct_launch_and_reversal_evidence(self):
  from check_phased_gate import check
  from diagnose_replay_transitions import expansion_profiles
  result=dict(seeds=[1,2,3],priority_by_speed=True,expand_speed=.8,episodes=[])
  for name,schedule in expansion_profiles(.8).items():
   segments=[dict(start_s=t,command_vx_m_s=v,progression_pass=True,
                  priority='stand_recover' if v==0 else 'transition_stability' if abs(v)<.8 else 'high_speed_precision')
             for t,v in schedule]
   result['episodes'].extend(dict(profile=name,seed=seed,survival_s=24.,reason='time_limit',segment_metrics=copy.deepcopy(segments)) for seed in result['seeds'])
  self.assertEqual(check(result,'speed_expand'),[])
  self.assertTrue(check({**result,'probe_speed':.8},'speed_expand'))
  self.assertTrue(check({**result,'diagnostic_slew_override':.8},'speed_expand'))
  self.assertTrue(check(result,'speed_recover'))
  smooth=copy.deepcopy(result)
  smooth.update(command_reference={'vx_slew_rate_m_s2':.4,'height_target_m':.27},height_tolerance_m=.005)
  for row in smooth['episodes']:
   for segment in row['segment_metrics']:segment['height_tracking_pass']=True
  self.assertEqual(check(smooth,'speed_recover'),[])
  smooth['episodes'][0]['segment_metrics'][0]['height_tracking_pass']=False
  self.assertTrue(check(smooth,'speed_recover'))
  missing=copy.deepcopy(result)
  missing['episodes']=[r for r in missing['episodes'] if '_launch_' not in r['profile'] and '_reversal_' not in r['profile']]
  self.assertTrue(check(missing,'speed_expand'))
  failed=next(r for r in result['episodes'] if r['profile']=='expand_reversal_forward')
  failed['segment_metrics'][-1]['progression_pass']=False
  self.assertTrue(check(result,'speed_expand'))


class TransientWindowTests(unittest.TestCase):
 def test_transient_requires_joint_occupancy_and_sustained_speed_endpoint(self):
  import numpy as np
  from diagnose_replay_transitions import transient_windows
  dt=.008
  t=dt*np.arange(1,251)
  ref=np.minimum(1.6*t,.8)
  a=dict(time=t,command=ref,vx=ref.copy(),height=np.full_like(t,.27),
         height_target=np.full_like(t,.27),pitch=np.zeros_like(t),
         support=np.ones_like(t),body_contact=np.zeros_like(t))
  schedule=[(-1.,0.),(0.,.8)]
  self.assertTrue(transient_windows(a,schedule,dt,1.6)[0]['pass_transient'])
  a['pitch'][20:34]=9.
  a['height'][40:54]=.285
  a['height'][54:64]=.250
  row=transient_windows(a,schedule,dt,1.6)[0]
  self.assertAlmostEqual(row['height_overshoot_peak_m'],.015)
  self.assertAlmostEqual(row['height_undershoot_peak_m'],.020)
  self.assertAlmostEqual(row['height_above_band_fraction'],14/187)
  self.assertLess(row['joint_inband_fraction'],.90)
  self.assertTrue(row['endpoint_held'])
  self.assertFalse(row['pass_transient'])
  a['pitch'][:]=0.
  a['height'][:]=.27
  a['vx'][175]=.70
  row=transient_windows(a,schedule,dt,1.6)[0]
  self.assertGreater(row['joint_inband_fraction'],.90)
  self.assertFalse(row['endpoint_held'])
  self.assertFalse(row['pass_transient'])


if __name__=='__main__':unittest.main()
