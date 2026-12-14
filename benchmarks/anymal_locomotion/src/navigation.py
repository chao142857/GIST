"""Goal-navigation labels, Appendix A.3.1 reward coefficients, and gait recipes."""

import math


GOAL_RADIUS = .40
GOAL_HEIGHT_TOLERANCE = .36
BASE_HEIGHT = .60
MIN_CONTACT_FORCE = 15.
BASE_CONTACT_FORCE = 30.
DROP_HEIGHT = -1.05
ACTION_SCALE = .50
SUCCESS_HOLD = 20
CONTROL_DT = .02
MAX_STEPS = 1000
TERMS = (
    "success", "failure", "work", "posture", "touchdown", "nonfoot_contact", "forward",
    "action_rate", "flat_orientation", "low_height",
)

# Fixed 13-terrain environment and reward parameters.
TASK = {'family': 'v5_upright',
 'alive_bonus_w': 0.0,
 'fwd_floor_ratio': 0.2,
 'exact_telescoping_fwd': True,
 'fwd_speed_cap': 0.85,
 'yaw_rate_cap': 1.4,
 'yaw_prog_coef': 0.12,
 'overspeed_thresh': 1.45,
 'overspeed_w': -0.2,
 'step_urgency_w': -0.02,
 'goal_height_tolerance': 0.16,
 'min_arrival_stance_feet': 3,
 'require_zero_nonfoot_arrival': True,
 'vertical_foot_contact': True,
 'terrain_friction': 1.0,
 'void_mode': 'drop_pos',
 'scan_offset_x': 0.35,
 'scan_size': (2.2, 1.4),
 'reg_soft_cap': 0.11,
 'reg_cap_mode': 'leaky',
 'reg_leaky_slope': 0.08,
 'reg_hard_ceiling': 0.145,
 'default_haa_limit_pen_weight': 0.25,
 'default_haa_soft_factor': 0.95,
 'stance_height_min': 0.515,
 'stance_height_max': 0.64,
 'step_straddle_compliance': True,
 'air_crouch_min_height': 0.4,
 'uncomp_height_wall_w': 5.0,
 'uncomp_pose_cap': 0.14,
 'uncomp_action_rate_w': -0.0008,
 'global_posture_l2_w': 0.003,
 'haa_deadzone_rad': 0.5,
 'haa_posture_w': 0.0,
 'shank_world_cos_min_stance': 0.0,
 'shank_world_stance_w': 0.0,
 'shank_world_cos_min_swing': 0.0,
 'shank_world_swing_w': 0.0,
 'fh_shank_cos_min': -1.0,
 'fh_shank_splay_w': 0.0,
 'near_ramp_outer_m': 0.5,
 'near_ramp_inner_m': 0.22,
 'near_stand_posture_w': 0.08,
 'near_min_feet_w': 0.05,
 'near_vel_damp_w': 0.04,
 'hfe_kfe_soft_limit_w': -0.15,
 'lat_vel_w': 0.0,
 'lat_vel_cap': 0.64,
 'back_vel_w': -0.04,
 'lin_vel_z_w': -0.015,
 'lin_vel_z_cap': 0.8,
 'ang_vel_xy_w': -0.012,
 'ang_vel_xy_cap': 4.0,
 'dof_acc_w': -1e-07,
 'dof_acc_cap': 250000.0,
 'action_rate_cap': 25.0,
 'torque_sq_cap': 30000.0,
 'feet_slide_w': -0.008,
 'feet_slide_cap': 1.5,
 'feet_air_time_w': 0.04,
 'feet_air_time_target': 0.12,
 'base_contact_weight': -55.0,
 'weights': (150.0, -22.0, -1e-06, -1.0, -0.008, -0.25, 0.3, -0.002, -0.14, 0.0)}


def reward_weights(iteration):
    """Apply the forward shaping schedule of the 13-terrain environment."""
    weights = list(TASK["weights"])
    ramp = min(max((iteration - 500) / 500.0, 0.), 1.)
    weights[6] *= 1. - ramp * (1. - TASK["fwd_floor_ratio"])
    return tuple(weights)


def terminal(root_z, base_force, near_steps, steps):
    if root_z < DROP_HEIGHT:
        return "drop"
    if base_force > BASE_CONTACT_FORCE:
        return "base_contact"
    if near_steps >= SUCCESS_HOLD:
        return "success"
    if steps >= MAX_STEPS:
        return "timeout"
    return None


def goal_metrics(root, goal, *, height_tolerance=GOAL_HEIGHT_TOLERANCE):
    dx, dy = goal[0] - root[0], goal[1] - root[1]
    distance = math.hypot(dx, dy)
    height_error = abs(goal[2] + BASE_HEIGHT - root[2])
    return distance, height_error, distance <= GOAL_RADIUS and height_error <= height_tolerance
