"""Task frames, symmetry, termination and the five reward terms."""

import torch


HOLD_STEPS = 10
TERMINAL_SUCCESS = 1
TERMINAL_SAFETY = 2
TERMINAL_TIMEOUT = 3


def rotate(q, v):
    xyz = q[..., 1:]
    twice_cross = 2 * torch.linalg.cross(xyz, v.expand_as(xyz))
    return v + q[..., :1] * twice_cross + torch.linalg.cross(xyz, twice_cross)


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def product(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return torch.cat((
        aw * bw - (av * bv).sum(dim=-1, keepdim=True),
        aw * bv + bw * av + torch.linalg.cross(av, bv),
    ), dim=-1)


def point(pose, offset):
    return pose[..., :3] + rotate(pose[..., 3:7], torch.as_tensor(offset, dtype=pose.dtype, device=pose.device))


def relative(source, parent):
    inverse = conjugate(parent[..., 3:7])
    return (
        rotate(inverse, source[..., :3] - parent[..., :3]),
        product(inverse, source[..., 3:7]),
    )


def axis(q):
    return rotate(q, q.new_tensor((0., 0., 1.)))


def safety_violation(held_pose, arm_velocity, velocity_limit):
    # Table boundaries match assets/local/franka_table.usda.
    x, y, z = held_pose[..., :3].unbind(-1)
    outside = (x < -0.16) | (x > 0.92) | (y.abs() > 0.58) | (z < -0.02)
    overspeed = (arm_velocity.abs() > 2 * velocity_limit).any(dim=-1)
    finite = torch.isfinite(held_pose).all(dim=-1) & torch.isfinite(arm_velocity).all(dim=-1)
    return outside | overspeed | ~finite


def reward_terms(action, previous, arm_velocity, reason):
    def squared_norm(value):
        # A failed simulation must still return finite reward terms.
        return value.nan_to_num(nan=100., posinf=100., neginf=-100.).square().sum(dim=-1).clamp(max=1.e4)

    return torch.stack((
        100. * (reason == TERMINAL_SUCCESS),
        -1. * (reason == TERMINAL_SAFETY),
        -1.e-5 * squared_norm(action),
        -1.e-4 * squared_norm(action - previous),
        -1.e-4 * squared_norm(arm_velocity),
    ), dim=-1)
