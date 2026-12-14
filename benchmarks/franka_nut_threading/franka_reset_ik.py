"""Damped reset IK, hex-flat selection and clockwise wrist travel checks."""

import math


def clockwise_headroom(q7, lower, upper, turns, world_axis_z, margin=.065):
    """Down-facing joint 7 advances world yaw clockwise as q7 increases.

    Compare the required world yaw against the projected available travel.
    This form works for both scalar audits and batched Jacobians.
    """
    return ((world_axis_z < -.98) & (q7 >= lower + margin) & (turns > 0)
            & ((upper - margin - q7) * (-world_axis_z) >= turns * math.tau))


def quaternion_xyz(angles):
    import torch
    x, y, z = (angles * 0.5).unbind(-1)
    cx, cy, cz, sx, sy, sz = x.cos(), y.cos(), z.cos(), x.sin(), y.sin(), z.sin()
    return torch.stack((
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ), dim=-1)


def aim(scene, target_world, rotation, opening, iterations=32, seed=None):
    import torch
    from franka_geometry import conjugate, product
    robot = scene.robot
    joints = (robot.data.default_joint_pos if seed is None else seed).clone()
    joints[:, scene.fingers] = opening[:, None]
    limits = robot.data.soft_joint_pos_limits[:, scene.arm, :]
    velocity = torch.zeros_like(joints)
    identity = torch.eye(6, device=scene.device) * 0.025**2
    jacobian_index = scene.tip - int(robot.is_fixed_base)
    for _ in range(iterations):
        robot.write_joint_state_to_sim(joints, velocity)
        scene.sim.forward()
        robot.data.update(1.e-6)
        tip = scene.tip_pose()
        orientation = product(rotation, conjugate(tip[:, 3:7]))
        rotation_error = 2.0 * orientation[:, 1:] * torch.where(orientation[:, :1] < 0, -1., 1.)
        error = torch.cat((target_world - tip[:, :3], rotation_error), dim=-1)
        jac = robot.root_physx_view.get_jacobians()[:, jacobian_index][:, :, scene.arm]
        transpose = jac.transpose(-1, -2)
        delta = transpose @ torch.linalg.solve(jac @ transpose + identity, error.unsqueeze(-1))
        joints[:, scene.arm] = (joints[:, scene.arm] + delta.squeeze(-1).clamp(-0.15, 0.15)).clamp(
            limits[..., 0], limits[..., 1],
        )
    robot.write_joint_state_to_sim(joints, velocity)
    scene.sim.forward()
    robot.data.update(1.e-6)
    actual = scene.tip_pose().clone()
    acceptable = (actual[:, :3] - target_world).norm(dim=-1) < 0.001
    acceptable &= (actual[:, 3:] * rotation).sum(dim=-1).abs() > math.cos(math.radians(2.0) / 2)
    return joints, actual, acceptable


def phase_wrap(angle, period=2 * math.pi):
    return (angle + period / 2).remainder(period) - period / 2


def grasp_rotation(held_q, reference_yaw):
    import torch
    from franka_geometry import axis, product
    from franka_variants_v6 import twist
    yaw = reference_yaw + phase_wrap(twist(held_q) + math.pi / 2 - reference_yaw, math.pi / 3)
    angles = yaw.new_zeros((len(yaw), 3))
    angles[:, 0], angles[:, 2] = math.pi, yaw
    normal = axis(held_q)
    vertical = normal.new_tensor((0., 0., 1.)).expand_as(normal)
    align = torch.cat((1. + normal[:, 2:], torch.linalg.cross(vertical, normal)), -1)
    return product(torch.nn.functional.normalize(align, dim=-1), quaternion_xyz(angles))


def wound_grasp(scene, target, held_q, opening, attitude):
    """Choose the nearest of six equivalent flat pairs to a wound wrist."""
    import torch
    from franka_geometry import product, rotate
    seed = scene.robot.data.default_joint_pos.clone()
    last = scene.arm[-1]
    seed[:, last] = scene.robot.data.soft_joint_pos_limits[:, last, 0] + .32
    scene.robot.write_joint_state_to_sim(seed, torch.zeros_like(seed))
    scene.sim.forward()
    scene.robot.data.update(1.e-6)
    # For Rz(yaw) Rx(pi), world yaw is the azimuth of the local X axis.
    seed_q = scene.tip_pose()[:, 3:]
    x = rotate(seed_q, seed_q.new_tensor((1., 0., 0.)))
    rotation = product(grasp_rotation(held_q, torch.atan2(x[:, 1], x[:, 0])), attitude)
    return aim(scene, target, rotation, opening, seed=seed)


def wrist_ok(scene, joints, turns):
    last = scene.arm[-1]
    limits = scene.robot.data.soft_joint_pos_limits[:, last]
    jac = scene.robot.root_physx_view.get_jacobians()[:, scene.tip - int(scene.robot.is_fixed_base)]
    return clockwise_headroom(joints[:, last], limits[:, 0], limits[:, 1], turns, jac[:, 5, last])
