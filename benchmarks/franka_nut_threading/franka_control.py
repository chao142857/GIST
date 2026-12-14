"""V3 policy action scaling and incremental gripper targets."""

import torch


IK_ACTION_CLAMP = 1.5
IK_POSE_SCALE = (0.015, 0.015, 0.015, 0.03, 0.03, 0.08)
GRIPPER_PRELOAD_M = -0.020
GRIPPER_MAX_OPEN_M = 0.04
GRIPPER_STEP_M = 0.0055
GRIPPER_DEADZONE = 0.55
HAND_VELOCITY_LIMIT = 0.04


def scale_ik_command(raw_pose_action, ik_scale):
    """Map normalized policy pose deltas to bounded task-space (m, rad) increments."""
    return raw_pose_action.clamp(-IK_ACTION_CLAMP, IK_ACTION_CLAMP) * ik_scale


def init_gripper_state(grasp_command, gripper_mode="binary"):
    """Initialize latent finger target, latching negative preload when reset already holds a part."""
    if gripper_mode == "incremental":
        return torch.where(grasp_command <= 0.001, GRIPPER_PRELOAD_M, grasp_command)
    if gripper_mode == "binary":
        return grasp_command
    raise ValueError(f"Unsupported gripper_mode: {gripper_mode!r}")


def step_gripper_state(grip_state, raw_grip_action, gripper_mode="binary"):
    """Update latent finger state with deadzone + preload in incremental mode, or zero-threshold in legacy binary mode."""
    if gripper_mode == "incremental":
        excess = (raw_grip_action.abs() - GRIPPER_DEADZONE).clamp(min=0., max=1.)
        delta = GRIPPER_STEP_M * torch.sign(raw_grip_action) * excess
        return (grip_state + delta).clamp(GRIPPER_PRELOAD_M, GRIPPER_MAX_OPEN_M)
    if gripper_mode == "binary":
        return (GRIPPER_MAX_OPEN_M * (raw_grip_action > 0)).expand(-1, 2)
    raise ValueError(f"Unsupported gripper_mode: {gripper_mode!r}")


def finger_joint_target(grip_state):
    """Project latent gripper state onto physical prismatic finger targets [0.0, 0.04] m."""
    return grip_state.clamp(0., GRIPPER_MAX_OPEN_M)
