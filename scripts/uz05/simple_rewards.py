"""Bounded full-command rewards and frozen simple-reward experiments."""
import numpy as np

PHASE_SCHEMAS = ('all_commands_phase_balance_v1','all_commands_phase_move_v1',
                 'all_commands_phase_drive_v1','all_commands_phase_track_v1',
                 'all_commands_phase_refine_v1','all_commands_phase_recover_v1','all_commands_phase_standup_v1',
                 'all_commands_phase_switch_v1','all_commands_phase_coordinate_v1',
                 'all_commands_phase_coordinate_refine_v1','all_commands_phase_pose_fresh_v1','all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1')


def huber_square(x):
    x = np.abs(np.asarray(x, dtype=float))
    return np.where(x <= 1, x*x, 2*x-1)


def bounded_band_error(error, band, scale, cap, *, tail_headroom=0.):
    excess = max(0., abs(error) - band)
    cost = float(huber_square(excess / scale))
    if tail_headroom > 0. and cost > cap:
        # Continue from the old cap at unit slope, then approach the new bound.
        overshoot = cost - cap
        return cap + tail_headroom * overshoot / (tail_headroom + overshoot)
    return min(cost, cap)


def leg_rise_terms(p, *, base_pitch, tilt_lift, wheel_contact, dt,
                   planar_speed=0., vertical_speed=0., pitch_rate=0.):
    """Price tilt-assisted lift and excessive motion during ground recovery."""
    pitch_cost = bounded_band_error(base_pitch, p.rise_pitch_band_rad,
                                    p.rise_pitch_scale_rad, p.rise_pitch_huber_cap)
    # Average over both wheel positions, so unloading a wheel can remove at
    # most its own bounded cost. The other loaded wheel still counts.
    lift_cap = p.rise_tilt_lift_huber_cap
    soft_cap = getattr(p, 'rise_tilt_lift_soft_cap', False)
    lift_cost = 0.
    for lift, loaded in zip(tilt_lift, wheel_contact):
        if loaded:
            excess = max(0., lift - p.rise_tilt_lift_band_m) / p.rise_tilt_lift_scale_m
            cost = float(huber_square(excess))
            lift_cost += lift_cap * cost / (lift_cap + cost) if soft_cap else min(cost, lift_cap)
    terms = {
        'rise_pitch': -p.rise_pitch_weight * pitch_cost * dt,
        'rise_tilt_lift': -.5 * p.rise_tilt_lift_weight * lift_cost * dt,
    }
    if hasattr(p, 'rise_rate_weight'):
        for name, value, band, scale in (
            ('planar_speed', planar_speed, p.rise_planar_speed_band_m_s, p.rise_planar_speed_scale_m_s),
            ('vertical_speed', vertical_speed, p.rise_vertical_speed_band_m_s, p.rise_vertical_speed_scale_m_s),
            ('pitch_rate', pitch_rate, p.rise_pitch_rate_band_rad_s, p.rise_pitch_rate_scale_rad_s),
        ):
            terms[f'rise_{name}'] = -p.rise_rate_weight * bounded_band_error(
                value, band, scale, p.rise_rate_huber_cap) * dt
    return terms


def height_tracking_potential(p, height_error, turning):
    """Negative bounded potential; use gamma*Phi(next)-Phi(now), without dt."""
    deadband = (p.height_progress_turn_deadband_m if turning
                else p.height_progress_deadband_m)
    excess = max(0., abs(height_error)-deadband)/p.height_progress_scale_m
    return -p.height_progress_weight*min(excess, p.height_progress_cap)


def motion_transient_terms(p, *, vx_error, vx_band, height_error, pitch, dual_support, dt):
    """Bounded independent terms, all evaluated on the same control step."""
    vx_cost = bounded_band_error(
        vx_error, vx_band, p.transient_vx_scale_m_s, p.transient_huber_cap,
        tail_headroom=getattr(p, 'transient_vx_tail_headroom', 0.))
    terms = {'transient_vx': -p.transient_vx_weight * vx_cost * dt}
    for name, error, band, scale, weight in (
        ('height', height_error, p.transient_height_band_m, p.transient_height_scale_m,
         p.transient_height_weight),
        ('pitch', pitch, p.transient_pitch_band_rad, p.transient_pitch_scale_rad,
         p.transient_pitch_weight),
    ):
        terms[f'transient_{name}'] = -weight * bounded_band_error(
            error, band, scale, p.transient_huber_cap) * dt
    terms['transient_support'] = 0. if dual_support else -p.transient_support_weight * dt
    return terms


def stair_speed_error(command_vx, actual_vx, minimum_fraction):
    """Distance to a positive climbing-speed interval; no runtime target change."""
    lower = minimum_fraction * command_vx
    return max(lower - actual_vx, 0., actual_vx - command_vx)


def stair_speed_fraction(command_vx, actual_vx, minimum_fraction, overspeed_scale):
    """Zero stopped/reverse reward, linear slow progress, then a speed plateau."""
    lower = minimum_fraction * command_vx
    if command_vx <= 0 or lower <= 0 or overspeed_scale <= 0:
        raise ValueError('Climbing speed reward requires positive command, lower bound and scale')
    if actual_vx < lower:
        return float(np.clip(actual_vx / lower, 0., 1.))
    return float(np.exp(-max(0., actual_vx-command_vx) / overspeed_scale))


def tracking_terms(p, *, vx_error, yaw_rate_error, height_error, roll,
                   pitch_error, heading_error, stop_distance, action_delta,
                   terminated, axle_offset, axle_enabled, dt,
                   wheel_support=1.0, vertical_velocity=0.0, command_vx=0.0,
                   lateral_velocity=0.0, tilt_rate_sq=0.0, support_common_x=0.0, leg_drop_difference=0.0, command_age_s=float("inf"),
                   straight_active=False, straight_lateral_velocity=0.0,
                   pitch_rate_error=0.0, leg_length_difference=0.0, joint_velocity=None,
                   fore_aft_offsets=None, command_yaw_rate=0., command_reference_settled=False,
                   base_pitch=0., command_height_m=0., wheel_velocities=None):
    """Independent task rewards without posture gates.

    Full-command versions use bounded outcome rewards and ground support;
    legacy experiments retain their Huber errors. Failure is a one-off cost.
    """
    if p.schema in ('all_commands_bounded_v2', 'all_commands_coordinated_v2',
                    'all_commands_roll_tight_v1', 'all_commands_roll_tight_v2',
                    'all_commands_balanced_v3', 'all_commands_tracking_support_v4',
                    'all_commands_motion_v1') + PHASE_SCHEMAS:
        # All command dimensions retain an independent reward, even in a poor pose.
        # Lower bound .65/s; balanced's two extra bounded costs make it .45/s.
        # There is no accumulating negative living budget to escape by falling.
        attitude = p.attitude_weight*np.exp(
            -(roll/p.roll_scale_rad)**2-(pitch_error/p.pitch_scale_rad)**2)
        terms = {
            'body_attitude': float(attitude)*dt,
            'wheel_support': p.wheel_support_weight*float(np.clip(wheel_support,0.,1.))*dt,
            'vertical_motion': -p.vertical_motion_weight*float(
                1.-1./(1.+(vertical_velocity/p.vertical_velocity_scale_m_s)**2))*dt,
            'action_smoothness': -p.smoothness_weight*float(np.clip(np.square(
                np.asarray(action_delta)/p.action_delta_scale).mean(),0.,1.))*dt,
            'failure': -p.failure_cost if terminated else 0.0,
        }
        if p.schema in ('all_commands_balanced_v3', 'all_commands_tracking_support_v4',
                        'all_commands_motion_v1') + PHASE_SCHEMAS:
            # Independent axes: a large pitch must not erase the roll incentive.
            terms.pop('body_attitude')
            for axis, error, scale, weight in (
                ('roll', roll, p.roll_scale_rad, p.roll_weight),
                ('pitch', pitch_error, p.pitch_scale_rad, p.pitch_weight),
                ('heading', heading_error, p.heading_scale_rad, p.heading_weight),
            ):
                terms[f'attitude_{axis}'] = weight/(1.+(error/scale)**2)*dt
            # A persistent anchor applies to standing AND in-place yaw. It is
            # never recaptured because of a push, height change or yaw command.
            terms['hold_position'] = (p.hold_position_weight/(
                1.+(stop_distance/p.stop_position_scale_m)**2)*dt
                if abs(command_vx) <= .01 else 0.)
            terms['lateral_motion'] = -p.lateral_motion_weight*(
                1.-1./(1.+(lateral_velocity/p.lateral_velocity_scale_m_s)**2))*dt
            terms['tilt_oscillation'] = -p.oscillation_weight*(
                1.-1./(1.+tilt_rate_sq/p.tilt_rate_scale_rad_s**2))*dt
        if p.schema in PHASE_SCHEMAS:
            if hasattr(p,'stance_alignment_weight'):
                offsets=np.asarray(fore_aft_offsets,dtype=float)
                if offsets.shape!=(2,) or not np.all(np.isfinite(offsets)):
                    raise ValueError('Stance repair requires two finite physical wheel-to-hip offsets')
                excess=max(0.,abs(offsets[0]-offsets[1])-p.stance_deadband_m)/p.stance_scale_m
                cost=min(2.*(np.hypot(1.,excess)-1.),p.stance_huber_cap)
                terms['stance_coordination']=-p.stance_alignment_weight*cost*dt
            terms.pop('action_smoothness')
            delta=np.asarray(action_delta)
            for name,values,weight in (
                ('wheel',delta[:2],p.wheel_smoothness_weight),
                ('joint',delta[2:],p.joint_smoothness_weight),
            ):
                if name=='joint' and hasattr(p,'joint_smoothness_scale'):
                    square=np.square(values/p.joint_smoothness_scale)
                    if hasattr(p,'joint_smoothness_huber_cap'):
                        # Pseudo-Huber grows linearly through the observed 3-8deg
                        # jumps. A distant cap bounds the total living-cost budget.
                        cost=float(np.mean(np.minimum(2.*(np.sqrt(1.+square)-1.),p.joint_smoothness_huber_cap)))
                    else:
                        cost=float(np.mean(square/(1.+square)))
                else:
                    cost=float(np.clip(np.square(values/p.action_delta_scale).mean(),0.,1.))
                terms[f'{name}_smoothness']=-weight*cost*dt
            if hasattr(p,'joint_velocity_weight'):
                if joint_velocity is None:
                    raise ValueError('Measured joint velocity is required by the quality repair objective')
                speed=np.asarray(joint_velocity,dtype=float)
                if speed.shape!=(4,) or not np.all(np.isfinite(speed)):
                    raise ValueError('Measured joint velocity must contain four finite physical rates')
                square=np.square(speed/p.joint_velocity_scale_rad_s)
                if hasattr(p,'joint_velocity_huber_cap'):
                    # Huber equals .5 at the .07rad/s target and keeps a linear
                    # slope above it. Bound recovery/transient cost explicitly.
                    cost=float(np.mean(np.minimum(.5*huber_square(speed/p.joint_velocity_scale_rad_s),
                                                   p.joint_velocity_huber_cap)))
                else:
                    cost=float(np.mean(square/(1.+square)))
                terms['joint_motion']=-p.joint_velocity_weight*cost*dt
            if hasattr(p,'leg_length_weight'):
                # True Euclidean hip-to-wheel lengths, independent of motor angles
                # and chassis-frame vertical projections. A soft preference only.
                excess=max(0.,abs(leg_length_difference)-p.leg_length_deadband_m)/p.leg_length_scale_m
                if hasattr(p,'leg_length_huber_cap'):
                    # Keep correction pressure through the observed 5-10mm
                    # failures, with a finite budget and the same 3mm deadband.
                    cost=min(2.*(np.hypot(1.,excess)-1.),p.leg_length_huber_cap)
                else:
                    cost=excess**2/(1.+excess**2)
                terms['leg_length_alignment']=-p.leg_length_weight*cost*dt
        if p.schema == 'all_commands_motion_v1' or p.schema in PHASE_SCHEMAS:
            terms['alive'] = p.alive_weight*dt
            terms['track_vx'] = p.vx_weight*float(np.exp(-abs(vx_error)/p.vx_scale_m_s))*dt
            terms['track_yaw'] = p.yaw_weight/(1.+(yaw_rate_error/p.yaw_rate_scale_rad_s)**2)*dt
            terms['track_height'] = (p.height_weight*float(np.exp(-abs(height_error)/p.height_scale_m))*dt
                if p.schema in PHASE_SCHEMAS else
                p.height_weight/(1.+(height_error/p.height_scale_m)**2)*dt)
        elif p.schema == 'all_commands_tracking_support_v4':
            # No bonus for merely moving: only reduce actual command error.
            # Finite budget preserves positive living rewards without a flat
            # rational tail at 1-2 m/s error. Other task/support terms are intact.
            terms['alive'] = p.alive_weight*dt
            terms['track_vx'] = p.vx_weight*(1.-float(np.clip(
                abs(vx_error)/p.vx_scale_m_s, 0., 1.)))*dt
            terms['track_yaw'] = p.yaw_weight/(1.+(yaw_rate_error/p.yaw_rate_scale_rad_s)**2)*dt
            terms['track_height'] = p.height_weight/(1.+(height_error/p.height_scale_m)**2)*dt
        elif p.schema == 'all_commands_coordinated_v2':
            # Separate outcome rewards: no wheel/leg action targets or pose gates.
            # Rates lose 3 per m/s and 3 per rad/s throughout the error envelope;
            # height loses at most .25/s for an additional 5 mm error.
            terms['alive'] = p.alive_weight * dt
            for name, error, scale, weight in (
                ('vx', abs(vx_error), p.vx_scale_m_s, p.vx_weight),
                ('yaw', abs(yaw_rate_error), p.yaw_rate_scale_rad_s, p.yaw_weight),
                ('height', max(0., abs(height_error)-p.height_deadband_m),
                 p.height_scale_m, p.height_weight),
            ):
                terms[f'track_{name}'] = weight * (1.-float(np.clip(error/scale, 0., 1.))) * dt
        else:
            task = (p.alive_weight
                    + p.vx_weight/(1.+(vx_error/p.vx_scale_m_s)**2)
                    + p.yaw_weight/(1.+(yaw_rate_error/p.yaw_rate_scale_rad_s)**2)
                    + p.height_weight/(1.+(height_error/p.height_scale_m)**2))
            terms['task_tracking'] = float(task)*dt
        if p.schema in ('all_commands_phase_recover_v1','all_commands_phase_standup_v1','all_commands_phase_switch_v1','all_commands_phase_coordinate_v1','all_commands_phase_coordinate_refine_v1','all_commands_phase_pose_fresh_v1','all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1'):
            # Positive bounded budgets avoid paying the policy to terminate.
            # Keep a useful height slope through the observed 3-10 cm errors.
            error=max(0.,abs(height_error)-p.height_deadband_m)
            terms['track_height']=p.height_weight*(1.-float(np.clip(error/p.height_scale_m,0.,1.)))*dt
            if hasattr(p, 'height_error_weight'):
                weight = p.height_error_weight
                if height_error > 0.:
                    weight += getattr(p, 'height_overshoot_weight', 0.)
                terms['height_error'] = -weight * bounded_band_error(
                    height_error, p.height_error_band_m, p.height_error_scale_m,
                    p.height_error_huber_cap) * dt
            if hasattr(p,'height_precision_weight'):
                # Real base height relative to its independent command. Keep
                # the original broad recovery term; price the observed 5mm
                # sag without prescribing common leg length or motor targets.
                terms['height_precision']=p.height_precision_weight/(
                    1.+(error/p.height_precision_scale_m)**2)*dt
            terms['attitude_pitch']=p.pitch_weight*(1.-float(np.clip(
                abs(pitch_error)/p.pitch_scale_rad,0.,1.)))*dt
            terms['support_center']=p.support_center_weight/(1.+(support_common_x/p.support_center_scale_m)**2)*dt
        if axle_enabled:
            excess=max(0.,axle_offset-p.axle_deadband_m)/p.axle_scale_m
            terms['axle_alignment']=-p.axle_weight*float(np.clip(excess*excess,0.,1.))*dt
            if p.schema in ('all_commands_phase_switch_v1','all_commands_phase_coordinate_v1','all_commands_phase_coordinate_refine_v1','all_commands_phase_pose_fresh_v1','all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1'):
                terms['axle_alignment']=p.axle_weight/(1.+excess**2)*dt
        if p.schema in ('all_commands_phase_switch_v1','all_commands_phase_coordinate_v1','all_commands_phase_coordinate_refine_v1','all_commands_phase_pose_fresh_v1','all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1'):
            # Actual chassis-frame geometry; no equality of motor angles.
            excess=max(0.,abs(leg_drop_difference)-p.leg_drop_deadband_m)/p.leg_drop_scale_m
            terms['leg_drop_alignment']=p.leg_drop_weight/(1.+excess**2)*dt
        if p.schema in ('all_commands_phase_coordinate_v1','all_commands_phase_coordinate_refine_v1','all_commands_phase_pose_fresh_v1','all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1'):
            # pitch_error has already subtracted the acceleration-aware reference.
            excess=max(0.,abs(pitch_error)-p.pitch_deadband_rad)
            fine=p.pitch_weight/(1.+(excess/p.pitch_scale_rad)**2)*dt
            terms['attitude_pitch']=fine
            if p.schema == 'all_commands_phase_coordinate_refine_v1':
                from .coordination import velocity_reward_fraction
                # Only reward weighting changes. The command and all PPO actions
                # retain their original step trajectories and actuator mapping.
                terms['track_vx']*=velocity_reward_fraction(p,command_age_s)
                blend=p.coordination_coarse_fraction*float(np.clip(
                    1.-command_age_s/p.coordination_transient_s,0.,1.))
                coarse=p.pitch_weight*(1.-float(np.clip(
                    excess/p.coordination_pitch_coarse_scale_rad,0.,1.)))*dt
                terms['attitude_pitch']=(1.-blend)*fine+blend*coarse
        if p.schema in ('all_commands_phase_pose_fresh_v1','all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1'):
            excess=max(0.,abs(pitch_error)-p.pitch_deadband_rad)
            fine=p.pitch_weight/(1.+(excess/p.pitch_scale_rad)**2)
            coarse=p.pitch_weight*(1.-float(np.clip(excess/p.coordination_pitch_coarse_scale_rad,0.,1.)))
            blend=p.coordination_coarse_fraction
            terms['attitude_pitch']=((1.-blend)*fine+blend*coarse)*dt
            # No age-dependent task discount: standing cannot extend preparation.
            fraction=p.heading_coarse_fraction
            fine=p.heading_weight/(1.+(heading_error/p.heading_scale_rad)**2)
            coarse=p.heading_weight*(1.-abs(heading_error)/np.pi)
            terms['attitude_heading']=((1.-fraction)*fine+fraction*coarse)*dt
            fine=p.yaw_weight/(1.+(yaw_rate_error/p.yaw_rate_scale_rad_s)**2)
            coarse=p.yaw_weight*(1.-float(np.clip(abs(yaw_rate_error)/p.yaw_coarse_scale_rad_s,0.,1.)))
            terms['track_yaw']=((1.-p.yaw_coarse_fraction)*fine+p.yaw_coarse_fraction*coarse)*dt
        if p.schema in ('all_commands_phase_pose_repair_v1','all_commands_phase_pose_control_v1'):
            # Local 0-30deg correction plus a global recovery slope; the old
            # 180deg coarse span made 5-20deg heading errors too inexpensive.
            error=abs(heading_error)
            fine=1./(1.+(error/p.heading_scale_rad)**2)
            local=1.-float(np.clip(error/p.heading_local_scale_rad,0.,1.))
            global_term=1.-min(error/np.pi,1.)
            terms['attitude_heading']=p.heading_weight*(.2*fine+.6*local+.2*global_term)*dt
            # Anchor-frame lateral speed detects curved travel despite good
            # body-frame vx and body-frame vy. In-place turns remain free.
            terms['straight_direction']= (p.straight_lateral_weight/(
                1.+(straight_lateral_velocity/p.straight_lateral_scale_m_s)**2)*dt
                if straight_active else 0.)
        if p.schema == 'all_commands_phase_pose_control_v1':
            # Increase signed task incentive without weakening posture/height.
            multiplier=p.reverse_tracking_multiplier if command_vx < -.01 else 1.
            terms['track_vx']*=multiplier
            if (hasattr(p, 'steady_straight_vx_weight') and straight_active
                    and abs(command_vx) > .01 and abs(command_yaw_rate) <= .01
                    and command_reference_settled and command_age_s >= p.steady_straight_vx_wait_s):
                band = p.steady_straight_vx_band_relative * abs(command_vx)
                terms['steady_straight_vx'] = -p.steady_straight_vx_weight * bounded_band_error(
                    vx_error, band, p.steady_straight_vx_scale_m_s, p.steady_straight_vx_huber_cap) * dt
            if (straight_active and command_reference_settled
                    and command_age_s >= 1. and abs(command_yaw_rate) <= .01):
                if (hasattr(p, 'forward_fixed_vx_weight') and abs(command_vx - .8) <= 1e-9
                        and abs(command_height_m - .27) <= 1e-9):
                    terms['forward_fixed_vx'] = -p.forward_fixed_vx_weight * bounded_band_error(
                        vx_error, 0., p.forward_fixed_vx_scale_m_s, p.forward_fixed_vx_cap) * dt
                if (hasattr(p, 'reverse_fixed_height_weight') and abs(command_vx + .8) <= 1e-9
                        and abs(command_height_m - .24) <= 1e-9):
                    terms['reverse_fixed_height'] = -p.reverse_fixed_height_weight * bounded_band_error(
                        max(0., height_error), p.reverse_fixed_height_band_m,
                        p.reverse_fixed_height_scale_m, p.reverse_fixed_height_cap) * dt
            transient_yaw_heading = bool(getattr(p, 'enforce_transient_yaw_heading', False))
            if hasattr(p, 'yaw_error_weight') and (command_reference_settled or transient_yaw_heading):
                band = max(p.arc_yaw_guard_absolute_band_rad_s,
                           p.arc_yaw_guard_relative_band * abs(command_yaw_rate))
                terms['yaw_error'] = -p.yaw_error_weight * bounded_band_error(
                    yaw_rate_error, band, p.yaw_error_scale_rad_s, p.yaw_error_huber_cap) * dt
            if abs(command_yaw_rate) > 1.0 and abs(command_vx) <= .01:
                if (wheel_velocities is not None
                        and getattr(p, 'spin_wheel_symmetry_weight', 0.) > 0.):
                    w_common = .5 * (float(wheel_velocities[0]) + float(wheel_velocities[1]))
                    terms['spin_wheel_symmetry'] = -p.spin_wheel_symmetry_weight * bounded_band_error(
                        w_common, .5, p.spin_wheel_symmetry_scale_rad_s,
                        p.spin_wheel_symmetry_huber_cap) * dt
                if getattr(p, 'spin_pose_weight', 0.) > 0.:
                    terms['spin_pitch_stability'] = -p.spin_pose_weight * bounded_band_error(
                        base_pitch, p.spin_pitch_band_rad, p.spin_pose_scale_rad,
                        p.spin_pose_huber_cap) * dt
                    terms['spin_roll_stability'] = -p.spin_pose_weight * bounded_band_error(
                        roll, p.spin_roll_band_rad, p.spin_pose_scale_rad,
                        p.spin_pose_huber_cap) * dt
                if getattr(p, 'spin_tilt_rate_weight', 0.) > 0.:
                    terms['spin_tilt_rate'] = -p.spin_tilt_rate_weight * float(
                        1. - 1. / (1. + tilt_rate_sq / (p.spin_tilt_rate_scale_rad_s ** 2))) * dt
                if getattr(p, 'spin_height_weight', 0.) > 0.:
                    terms['spin_height_stability'] = -p.spin_height_weight * bounded_band_error(
                        height_error, p.spin_height_band_m, p.spin_height_scale_m,
                        p.spin_height_huber_cap) * dt
            if hasattr(p, 'pose_error_weight'):
                # Absolute pitch envelope supplements the acceleration-relative pitch reward.
                for name, error, band, scale in (
                    ('roll', roll, p.roll_limit_rad, p.roll_excess_scale_rad),
                    ('pitch', base_pitch, p.pitch_limit_rad, p.pitch_excess_scale_rad),
                ):
                    terms[f'{name}_envelope'] = -p.pose_error_weight * bounded_band_error(
                        error, band, scale, p.pose_error_huber_cap) * dt
                if (command_reference_settled or transient_yaw_heading) and abs(command_yaw_rate) <= .01:
                    terms['heading_envelope'] = -p.pose_error_weight * bounded_band_error(
                        heading_error, p.heading_limit_rad, p.heading_excess_scale_rad,
                        p.pose_error_huber_cap) * dt
            if (hasattr(p,'arc_speed_plateau_relative') and abs(command_vx)>.01
                    and abs(command_yaw_rate)>.01 and command_reference_settled
                    and command_age_s>=p.arc_speed_plateau_settle_s):
                # Cap the existing curve at the inner band's boundary. Outside
                # that band its original value and recovery slope stay exact.
                band=max(p.arc_speed_plateau_absolute_m_s,
                         p.arc_speed_plateau_relative*abs(command_vx))
                ceiling=(p.vx_weight*float(np.exp(-band/p.vx_scale_m_s))*dt)*multiplier
                terms['track_vx']=min(terms['track_vx'],float(ceiling))
                if hasattr(p, 'arc_vx_error_weight'):
                    # Keep speed pressure after the existing arc transition term expires.
                    terms['arc_vx_error'] = -p.arc_vx_error_weight * bounded_band_error(
                        vx_error, p.arc_vx_error_band_relative * abs(command_vx),
                        p.arc_vx_error_scale_m_s, p.arc_vx_error_huber_cap) * dt
                if hasattr(p,'arc_yaw_plateau_weight'):
                    # Steady arc yaw error was almost free: the blended coarse
                    # slope is 4/s, so a 10% undershoot barely changes reward.
                    # Add a bounded squared term inside the same settled window.
                    excess=yaw_rate_error/p.arc_yaw_plateau_scale_rad_s
                    terms['track_yaw']-=p.arc_yaw_plateau_weight*float(np.log1p(excess*excess))*dt
                if hasattr(p,'arc_yaw_guard_weight'):
                    # Additional finite loss outside the same 5% evaluation
                    # band. Preserve independent height and support gradients;
                    # do not gate geometry rewards on tracking success.
                    band=max(p.arc_yaw_guard_absolute_band_rad_s,
                             p.arc_yaw_guard_relative_band*abs(command_yaw_rate))
                    excess=max(0.,abs(yaw_rate_error)-band)/band
                    terms['arc_yaw_guard']=-p.arc_yaw_guard_weight*(
                        excess*excess/(1.+excess*excess))*dt
            if (hasattr(p,'arc_transition_vx_weight') and abs(command_yaw_rate)>.01
                    and command_reference_settled
                    and command_age_s<p.arc_transition_window_s):
                # A 2.4 m/s reversal error sits in the flat tail of the
                # exp-shaped vx reward, so slow settling was free and
                # reversal segments spent ~3s crossing zero. Charge the
                # shortfall linearly (capped) until the command matures.
                terms['track_vx']-=p.arc_transition_vx_weight*min(
                    abs(vx_error),p.arc_transition_vx_cap_m_s)*dt
            terms['pitch_rate_coordination']=p.pitch_rate_coordination_weight/(
                1.+(pitch_rate_error/p.pitch_rate_scale_rad_s)**2)*dt
            if abs(command_vx)<=.01:
                local=1./(1.+(stop_distance/p.stop_position_scale_m)**2)
                coarse=1./(1.+abs(stop_distance)/p.hold_position_coarse_scale_m)
                terms['hold_position']=p.hold_position_weight*(.3*local+.7*coarse)*dt
        return terms
    if p.schema.startswith('all_commands_'):
        raise ValueError(f'Unsupported full-command reward schema: {p.schema}')
    task = (3.0 - getattr(p,'vx_weight',1.0)*huber_square(vx_error/p.vx_scale_m_s)
            - .5*huber_square(yaw_rate_error/p.yaw_rate_scale_rad_s)
            - huber_square(height_error/p.height_scale_m)
            - .5*huber_square(stop_distance/p.stop_position_scale_m))
    attitude = (1.0 - .5*huber_square(roll/p.roll_scale_rad)
                - .5*huber_square(pitch_error/p.pitch_scale_rad)
                - .3*huber_square(heading_error/p.heading_scale_rad))
    terms = {'task_tracking': float(task)*dt, 'body_attitude': float(attitude)*dt,
             'action_smoothness': -p.smoothness_weight*float(np.square(
                 np.asarray(action_delta)/p.action_delta_scale).mean())*dt,
             'failure': -p.failure_cost if terminated else 0.0}
    if axle_enabled:
        excess = max(0., axle_offset-p.axle_deadband_m)/p.axle_scale_m
        terms['axle_alignment'] = -p.axle_weight*float(huber_square(excess))*dt
    return terms
