"""Soft chassis-pitch reference for acceleration/braking, never an actuator command."""
import math


def update_pitch_reference(p, *, command_vx, actual_vx, previous_accel, dt):
    """Velocity-error feedback avoids differentiating discontinuous commands.

    The short reference filter is updated once per control step. The resulting
    bounded angle is a task preference, not a multibody dynamics identity.
    Positive chassis lean means forward, matching support_posture_metrics.
    """
    error=float(command_vx)-float(actual_vx)
    excess=max(0.,abs(error)-p.coordination_velocity_deadband_m_s)
    request=math.copysign(excess/p.coordination_response_s,error)
    bound=p.coordination_accel_limit_m_s2
    request=max(-bound,min(bound,request))
    alpha=-math.expm1(-float(dt)/p.coordination_filter_tau_s)
    acceleration=float(previous_accel)+alpha*(request-float(previous_accel))
    angle=math.atan2(acceleration,9.81)
    limit=p.coordination_pitch_limit_rad
    return acceleration,max(-limit,min(limit,angle))


def velocity_reward_fraction(p, command_age_s):
    """Short posture preparation, then full tracking reward by 0.60 seconds."""
    progress=(float(command_age_s)-p.coordination_prepare_s)/p.coordination_velocity_ramp_s
    progress=max(0.,min(1.,progress))
    return p.coordination_initial_vx_fraction+(1.-p.coordination_initial_vx_fraction)*progress


def measured_pitch_reference(p, *, estimated_vx, previous_vx, previous_accel, dt,
                             frame_correction=0.):
    """Filtered sensor acceleration, independent of command tracking error.

    d(v_body)/dt + omega cross v estimates inertial acceleration in body axes.
    This is a chassis preference; atan(a/g) is not a multibody identity.
    """
    if previous_vx is None:
        request=0.
    else:
        request=(float(estimated_vx)-float(previous_vx))/float(dt)+float(frame_correction)
    limit=p.coordination_accel_limit_m_s2
    request=max(-limit,min(limit,request))
    alpha=-math.expm1(-float(dt)/p.coordination_filter_tau_s)
    accel=float(previous_accel)+alpha*(request-float(previous_accel))
    angle=math.atan2(accel,9.81)
    bound=p.coordination_pitch_limit_rad
    return accel,max(-bound,min(bound,angle))


def hold_return_velocity(p, forward_position_error):
    """Reward-only return target; never sent to an actuator or command field."""
    bound=p.hold_return_speed_limit_m_s
    return max(-bound,min(bound,-p.hold_return_kp_s*float(forward_position_error)))
