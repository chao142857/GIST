"""Franka scene with the v3 scaled pose actions and incremental gripper."""

import torch

from franka_protocol_v6 import POSITION_ITERATIONS, SLIM_ASSETS, SLIM_CAPS

from franka_scene import FrankaScene
from franka_control import (
    HAND_VELOCITY_LIMIT, IK_POSE_SCALE, finger_joint_target, init_gripper_state, scale_ik_command,
    step_gripper_state,
)


class FrankaIKScene(FrankaScene):
    def __init__(self, task, count, render=False, position_iterations=POSITION_ITERATIONS,
                 control="relative_ik", gripper_mode="incremental", parts=None):
        if (control, gripper_mode) != ("relative_ik", "incremental"):
            raise ValueError("The v3 scene requires relative_ik and the incremental gripper")
        super().__init__(task, count, render=render, position_iterations=position_iterations, control=control,
                         slim_assets=SLIM_ASSETS if parts is not None or not render else None,
                         physx_capacities=None if render else SLIM_CAPS, parts=parts)
        self.gripper_mode = gripper_mode
        self.ik_scale = self.tensor(IK_POSE_SCALE)
        self.grip_state = self.grip_goal.clone()
        self.robot.write_joint_velocity_limit_to_sim(HAND_VELOCITY_LIMIT, joint_ids=self.fingers)

    def step(self, action, keep_initial_targets=False, substep_callback=None, keep_joint_mask=None):
        if not keep_initial_targets:
            tip = self.tip_pose()
            position = self.robot.data.joint_pos[:, self.arm]
            jacobian = self.robot.root_physx_view.get_jacobians()[:, self.tip_jacobian_idx][:, :, self.arm]
            scaled_cmd = scale_ik_command(action[:, :6], self.ik_scale)
            self.ik.set_command(scaled_cmd, tip[:, :3], tip[:, 3:])
            arm_goal = self.ik.compute(tip[:, :3], tip[:, 3:], jacobian, position)
            limits = self.robot.data.soft_joint_pos_limits[:, self.arm]
            arm_goal = arm_goal.clamp(limits[..., 0], limits[..., 1])
            grip_state = step_gripper_state(self.grip_state, action[:, -1:], self.gripper_mode)
            if keep_joint_mask is not None:
                arm_goal = torch.where(keep_joint_mask[:, None], self.joint_goal[:, self.arm], arm_goal)
                grip_state = torch.where(keep_joint_mask[:, None], self.grip_state, grip_state)
            self.joint_goal[:, self.arm] = arm_goal
            self.grip_state.copy_(grip_state)
            self.grip_goal.copy_(finger_joint_target(grip_state))
        return super().step(action, keep_initial_targets=True, substep_callback=substep_callback)
