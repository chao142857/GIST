"""Randomized reset proposals, physical validation, and common SGS descriptors."""

import math

import numpy as np
import torch

from franka_geometry import TERMINAL_SAFETY, TERMINAL_SUCCESS, axis, conjugate, point, product, rotate, safety_violation
from franka_protocol_v6 import PHYSICS_DT
from franka_reset_ik import aim, grasp_rotation, quaternion_xyz, wrist_ok, wound_grasp, phase_wrap
from franka_variants_v6 import NUT_LEAD_YAW, VARIANTS, twist

ROW_DTYPE = np.dtype([
    ("variant_id", "u1"), ("tier", "u1"), ("joint_pos", "<f4", (9,)),
    ("held_local_pose", "<f4", (7,)), ("fixed_local_pose", "<f4", (7,)),
    ("finger_target", "<f4", (2,)), ("goal_depth_m", "<f4"), ("mass_scale", "<f4"),
])
FEATURES_V6 = ("fixture_x_norm", "fixture_y_norm", "fixture_yaw_cos", "fixture_yaw_sin",
               "radial_over_clearance_log", "azimuth_cos", "azimuth_sin", "axial_over_pitch_signed_log",
               "tilt_over_limit_log", "helical_phase_cos", "helical_phase_sin", "grasp_xy_over_clearance_log",
               "grasp_z_over_height", "grasp_tilt_over_limit", "finger_clearance_signed_log",
               "size_scale", "pitch_over_diam", "clearance_over_diam", "goal_turns")
DISCRETE_DIMS = tuple(FEATURES_V6.index(name) for name in
                      ("size_scale", "pitch_over_diam", "clearance_over_diam"))
OVERLAP_LIMIT_M = 50e-6
ENGAGED_MARGIN_FLOOR_M = 250e-6  # Unified V7 Engaged axial margin floor (0.25 mm along bolt axis)


def z_rotation(theta):
    half = theta * 0.5
    z = torch.zeros_like(half)
    return torch.stack((half.cos(), z, z, half.sin()), -1)


def propose(scene, variant_id, tier, rng):
    v = VARIANTS[variant_id]
    u = scene.tensor(rng.random((scene.count, 19), dtype=np.float32))
    turns = .42 + .36 * u[:, 0]
    depth = v.thread_pitch * turns
    mass_scale = .75 + .60 * u[:, 1]
    fixed = u.new_zeros((scene.count, 7))
    fixed[:, 0], fixed[:, 1] = .42 + .24 * u[:, 2], -.20 + .40 * u[:, 3]
    fixed_yaw = (2 * u[:, 4] - 1) * math.pi
    fixed[:, 3:] = z_rotation(fixed_yaw)
    azimuth = math.tau * u[:, 5]
    direction = torch.stack((azimuth.cos(), azimuth.sin()), -1)
    z_goal = v.goal_z(depth)
    interval_ok = torch.ones(scene.count, dtype=torch.bool, device=u.device)
    if tier == 0:
        radius = .20 * v.radial_limit * u[:, 8]
        ceil_z = .03275 * v.s_z
        floor = z_goal + v.axial_limit + ENGAGED_MARGIN_FLOOR_M
        interval_ok = ceil_z > floor + 1.e-5
        z = floor + (ceil_z - floor).clamp_min(0.) * u[:, 9]
        phase = NUT_LEAD_YAW + (z - v.chamfer_z) * v.thread_angle_per_m + .02 * (2 * u[:, 6] - 1)
        tilt = .003 * u[:, 7]
    elif tier == 1:
        radius = .012 * u[:, 8]
        z = v.entry_height + (.0005 + .0115 * u[:, 9] ** 1.5)
        phase = NUT_LEAD_YAW + math.radians(12.) * (2 * u[:, 6] - 1)
        tilt = math.radians(1.5) * u[:, 7]
    elif tier == 2:
        radius = .055 * u[:, 8]
        z = v.entry_height + (.010 + .065 * u[:, 9])
        phase = NUT_LEAD_YAW + .18 * (2 * u[:, 6] - 1)
        tilt = .05 * u[:, 7]
    else:
        raise ValueError(f"Unknown tier {tier}")

    lean = quaternion_xyz(torch.stack((tilt * azimuth.cos(), tilt * azimuth.sin(), 0 * tilt), -1))
    q = product(z_rotation(fixed_yaw + phase), lean)
    bottom = torch.cat((fixed[:, :2] + radius[:, None] * direction, z[:, None]), -1)
    held = torch.cat((bottom - rotate(q, scene.tensor(v.held_bottom)), q), -1)
    grasp = point(held, v.held_grasp) + scene.scene.env_origins
    attitude = quaternion_xyz((2 * u[:, 10:13] - 1) * u.new_tensor((2., 2., 8.)) * math.pi / 180.)
    local = (2 * u[:, 13:16] - 1) * u.new_tensor((.00035*v.s_xy, .00035*v.s_xy, .0012*v.s_z))
    shift = rotate(q, local)
    opening = v.grasp_width / 2 + .00022 + .0002 * u[:, 16]
    grip = torch.zeros_like(opening)
    joints, tip, ok = wound_grasp(scene, grasp + shift, q, opening, attitude)
    ok &= interval_ok & wrist_ok(scene, joints, turns)
    # Transport can change IK redundancy. Independently solve the aligned
    # engagement pose, keeping the same nut-to-gripper transform/flat pair.
    engaged = tier == 0
    start_phase = phase if engaged else torch.full_like(phase, NUT_LEAD_YAW)
    entry_q = z_rotation(fixed_yaw + start_phase)
    hand_rel = product(conjugate(q), tip[:, 3:])
    hand_shift = local
    key = scene.tensor(v.held_grasp) - scene.tensor(v.held_bottom) + hand_shift
    at = fixed[:, :3] + scene.scene.env_origins
    at[:, 2] += z if engaged else v.chamfer_z
    entry_joints, _, converged = aim(scene, at + rotate(entry_q, key), product(entry_q, hand_rel),
                                     opening, seed=joints)
    ok &= converged & wrist_ok(scene, entry_joints, turns)
    # Follow the continuous clockwise branch to the task goal; reject jumps to
    # another IK branch or intermediate soft-limit saturation.
    travel = (at[:, 2] - scene.scene.env_origins[:, 2] - z_goal) * v.thread_angle_per_m
    for fraction in (.25, .5, .75, 1.):
        phase_q = z_rotation(fixed_yaw + start_phase - fraction * travel)
        center = at.clone()
        center[:, 2] -= fraction * travel / v.thread_angle_per_m
        next_joints, solved_tip, converged = aim(scene, center + rotate(phase_q, key), product(phase_q, hand_rel),
                                        opening, iterations=16, seed=entry_joints)
        limits = scene.robot.data.soft_joint_pos_limits[:, scene.arm[-1]]
        q7 = next_joints[:, scene.arm[-1]]
        ok &= converged & (q7 > limits[:, 0] + .035) & (q7 < limits[:, 1] - .035)
        ok &= (next_joints[:, scene.arm] - entry_joints[:, scene.arm]).abs().amax(-1) < 1.55
        entry_joints = next_joints
    # Map the final solved tip back through the grasp. The generic IK tolerance
    # is coarser than the smallest M12 axial success window.
    solved_q = product(solved_tip[:, 3:], conjugate(hand_rel))
    solved_bottom = solved_tip[:, :3] - rotate(solved_q, key) - scene.scene.env_origins
    error_xy = (solved_bottom[:, :2] - fixed[:, :2]).norm(dim=-1)
    ok &= (error_xy < .5 * v.radial_limit) & ((solved_bottom[:, 2] - z_goal).abs() < .5 * v.axial_limit)
    ok &= axis(solved_q)[:, 2] > math.cos(v.tilt_limit)
    ok &= (bottom[:, 0] >= .30) & (bottom[:, 0] <= .70) & (bottom[:, 1].abs() <= .40)
    tip[:, :3] -= scene.scene.env_origins
    return joints, held, fixed, grip[:, None].expand(-1, 2), tip, depth, mass_scale, ok


def features(variant_id, held, fixed, tip, gap, depth):
    v = VARIANTS[variant_id]
    local_goal = torch.zeros_like(fixed[:, :3])
    local_goal[:, 2] = v.goal_z(depth)
    offset = rotate(conjugate(fixed[:, 3:]), point(held, v.held_bottom) - point(fixed, local_goal))
    qrel = product(conjugate(fixed[:, 3:]), held[:, 3:])
    yaw = twist(fixed[:, 3:])
    x, y, z = offset.unbind(-1)
    r = torch.hypot(x, y)
    denom = (r.square() + 1.e-12).sqrt()
    normal = axis(qrel)
    tilt = torch.atan2(normal[:, :2].norm(dim=-1), normal[:, 2])
    # z = z_bottom - (chamfer_z - depth), so z - depth = z_bottom - chamfer_z on the physical bolt helix.
    phase = twist(qrel) - (z - depth) * v.thread_angle_per_m - NUT_LEAD_YAW
    grasp = rotate(conjugate(held[:, 3:]), tip[:, :3] - point(held, v.held_grasp))
    tip_x = rotate(tip[:, 3:], tip.new_tensor((1., 0., 0.)))
    ideal = grasp_rotation(held[:, 3:], torch.atan2(tip_x[:, 1], tip_x[:, 0]))
    err = product(conjugate(ideal), tip[:, 3:])
    attitude = 2 * torch.atan2(err[:, 1:].norm(dim=-1), err[:, 0].abs())
    gap_ratio = (gap - v.grasp_width) / (.001 * v.s_xy)
    ones = torch.ones_like(depth)
    return torch.stack(((fixed[:, 0] - .54) / .12, fixed[:, 1] / .20, yaw.cos(), yaw.sin(),
                        torch.log1p(r / v.nominal_radial_clearance_m), x / denom, y / denom,
                        z.sign() * torch.log1p(z.abs() / v.thread_pitch), torch.log1p(tilt / v.tilt_limit),
                        phase.cos(), phase.sin(), torch.log1p(grasp[:, :2].norm(dim=-1) / v.nominal_radial_clearance_m),
                        torch.asinh(grasp[:, 2] / v.held_height), attitude / .15,
                        gap_ratio.sign() * torch.log1p(gap_ratio.abs()), ones * v.s_xy,
                        ones * (v.thread_pitch / (.016 * v.s_xy)),
                        ones * (v.nominal_radial_clearance_m / (.016 * v.s_xy)), depth / v.thread_pitch), -1)


def rigid_actor_paths(scene, label):
    from pxr import Usd, UsdPhysics

    env = "/World/envs/env_0"
    root = scene.sim.stage.GetPrimAtPath(env + "/" + label)
    paths = set()
    for shape in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not shape.HasAPI(UsdPhysics.CollisionAPI):
            continue
        body = shape
        while body != root and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if body.HasAPI(UsdPhysics.RigidBodyAPI):
            paths.add(str(body.GetPath()).replace(env, "/World/envs/env_*", 1))
    return sorted(paths)


class NutBoltForces:
    """One force view per baked nut, filtered to its matching bolt body."""

    def __init__(self, scene):
        self.views = []
        for i, v in enumerate(VARIANTS):
            nut, = rigid_actor_paths(scene, f"Held_{i}")
            slot = scene.fixed_names.index(v.fixed)
            bolt, = rigid_actor_paths(scene, f"Fixture_{slot}")
            view = scene.sim.physics_sim_view.create_rigid_contact_view(nut, [bolt])
            if view.sensor_count != scene.count or view.filter_count != 1:
                raise RuntimeError(f"Invalid nut-to-bolt mapping for {v.name}")
            self.views.append(view)

    def peak_sample(self, variant_ids):
        forces = torch.stack([v.get_contact_force_matrix(dt=PHYSICS_DT)[:, 0].norm(dim=-1)
                              for v in self.views], dim=1)
        return forces.gather(1, variant_ids[:, None]).squeeze(1)


def pad_nut_views(scene, nuts):
    views = [scene.sim.physics_sim_view.create_rigid_contact_view(
        f"/World/envs/env_*/Robot/panda_{side}finger", nuts) for side in ("left", "right")]
    if any(v.sensor_count != scene.count or v.filter_count != len(VARIANTS) for v in views):
        raise RuntimeError("Invalid pad-to-nut contact mapping")
    return views


def nut_actor_paths(scene):
    nuts = []
    for i in range(len(VARIANTS)):
        path, = rigid_actor_paths(scene, f"Held_{i}")
        nuts.append(path)
    return nuts


class InitialContacts:
    """Read first-substep penetration and the settling contact pairs in each tile."""

    def __init__(self, scene, max_per_sensor=128):
        nuts = nut_actor_paths(scene)
        held_actors = {path: i for i, path in enumerate(nuts)}
        moving = [*nuts, *rigid_actor_paths(scene, "Robot")]
        self.pad_views = pad_nut_views(scene, nuts)
        fixtures = [path for i in range(len(scene.fixtures)) for path in rigid_actor_paths(scene, f"Fixture_{i}")]
        if len(fixtures) != len(scene.fixtures) or len(moving) <= len(VARIANTS):
            raise RuntimeError(f"Could not identify all collision actors: {moving}, {fixtures}")
        filters = [*moving, *fixtures, "/World/envs/env_*/Table/Surface"]
        self.scene = scene
        self.views = []
        self.bolt_pairs = {}
        for actor in moving:
            if actor.endswith("/panda_link0"):
                continue
            selected = [other for other in filters if other != actor]
            variant = held_actors.get(actor)
            # Long SDF-on-SDF shaft engagement registers many contact-offset
            # pairs even for coaxial parts separated by nominal clearance.
            capacity = max_per_sensor if variant is None else 768
            view = scene.sim.physics_sim_view.create_rigid_contact_view(actor, selected, capacity * scene.count)
            if view.sensor_count != scene.count or view.filter_count != len(selected):
                raise RuntimeError(f"Invalid contact-view mapping for {actor}")
            self.views.append((actor, variant, view))
            if variant is not None:
                bolt = fixtures[scene.fixed_names.index(VARIANTS[variant].fixed)]
                self.bolt_pairs[variant] = view, selected.index(bolt)

    def nut_bolt_contact(self, variant_id):
        view, column = self.bolt_pairs[variant_id]
        _, _, _, separations, counts, _ = view.get_contact_data(dt=PHYSICS_DT)
        if int(counts.sum()) >= separations.numel():
            raise RuntimeError("Overflow reading nut-to-bolt contacts")
        return counts[:, column] > 0

    def pads(self, variant_id):
        return torch.stack([v.get_contact_force_matrix(dt=PHYSICS_DT)[:, variant_id].norm(dim=-1)
                            for v in self.pad_views], -1)

    def __call__(self, variant_id=None):
        depth = torch.zeros(self.scene.count, device=self.scene.device)
        for actor, variant, view in self.views:
            if variant_id is not None and variant is not None and variant != variant_id:
                continue
            _, _, _, separation, counts, starts = view.get_contact_data(dt=PHYSICS_DT)
            width = int(counts.max())
            total = int(counts.sum())
            if total >= separation.numel() and total:
                raise RuntimeError(f"Contact readback overflow for {actor}: {total} > {separation.numel()}")
            if width:
                offsets = torch.arange(width, device=self.scene.device)
                samples = (starts.long()[..., None] + offsets).clamp(0, separation.numel() - 1)
                penetration = torch.where(offsets < counts[..., None], -separation.flatten()[samples], 0.)
                depth = torch.maximum(depth, penetration.amax(dim=(1, 2)))
        return depth


def reset_rows(scene, ids, rows):
    joints = torch.empty((len(ids), 9), device=scene.device)
    joints[:, scene.arm + scene.fingers] = scene.tensor(rows["joint_pos"].copy())
    scene.reset(ids, joints, scene.tensor(rows["held_local_pose"].copy()), scene.tensor(rows["finger_target"].copy()),
                scene.tensor(rows["fixed_local_pose"].copy()),
                torch.as_tensor(rows["variant_id"].copy(), device=scene.device, dtype=torch.long),
                scene.tensor(rows["goal_depth_m"].copy()))
    scene.sim.forward()
    scene.robot.data.update(1.e-6)


def audit(scene, variant_id, tier, candidates, contacts):
    joints, held, fixed, grip, tip, depth, mass, ik_ok = candidates
    variants = torch.full_like(scene.ids, variant_id)
    scene.reset(scene.ids, joints, held, grip, fixed, variants, depth)
    scene.sim.forward()
    scene.robot.data.update(1.e-6)
    born, _, _ = scene.measure()
    safety = safety_violation(scene.local_held(), scene.robot.data.joint_vel[:, scene.arm], scene.velocity_limit)
    ever_geometric = born.clone()
    passive_success = torch.zeros_like(born)
    initial_depth = held.new_zeros(scene.count)

    bolt_contact = torch.zeros_like(born)

    def settling_contacts(substep):
        if tier == 2:
            bolt_contact.logical_or_(contacts.nut_bolt_contact(variant_id))
        if k == 0 and substep == 0:
            initial_depth.copy_(contacts(variant_id))

    for k in range(10):
        reason, _, _, _, _ = scene.step(torch.zeros_like(scene.action), keep_initial_targets=True,
                                        substep_callback=settling_contacts if k == 0 or tier == 2 else None)
        ever_geometric |= scene.measure()[0]
        passive_success |= reason == TERMINAL_SUCCESS
        safety |= reason == TERMINAL_SAFETY
    displacement = (scene.local_held()[:, :3] - held[:, :3]).norm(dim=-1)
    speed = scene.held_velocity()[:, :3].norm(dim=-1)
    stable = (displacement < .005) & (speed < .06) & (contacts.pads(variant_id) > .01).all(dim=-1)
    v = VARIANTS[variant_id]
    bottom = point(scene.local_held(), v.held_bottom)
    settled_z = rotate(conjugate(fixed[:, 3:]), bottom - fixed[:, :3])[:, 2]
    finite = (torch.isfinite(joints).all(-1) & torch.isfinite(tip).all(-1)
              & torch.isfinite(held).all(-1) & torch.isfinite(initial_depth))
    rejected = {"nonfinite": ~finite, "ik": ~ik_ok, "initial_overlap": initial_depth > OVERLAP_LIMIT_M,
                "born": born, "passive_geometric": ever_geometric, "passive_success": passive_success,
                "safety": safety, "unstable": ~stable}
    if tier == 0:
        init_bottom = point(held, v.held_bottom)
        init_z = rotate(conjugate(fixed[:, 3:]), init_bottom - fixed[:, :3])[:, 2]
        init_margin = init_z - (v.chamfer_z - depth + v.axial_limit)
        rejected["shallow_margin"] = init_margin < ENGAGED_MARGIN_FLOOR_M
        rejected["not_engaged"] = ~(settled_z < v.chamfer_z)
    elif tier == 1:
        rejected["premature_engaged"] = ~(settled_z >= v.chamfer_z + .0002)
    else:
        rejected["air_gap"] = ~(settled_z >= v.entry_height + .006)
        rejected["bolt_contact"] = bolt_contact
    keep = ~torch.stack(tuple(rejected.values())).any(dim=0)
    chosen = keep.cpu().numpy()
    rows = np.empty(int(chosen.sum()), dtype=ROW_DTYPE)
    rows["variant_id"], rows["tier"] = variant_id, tier
    rows["joint_pos"] = joints[keep][:, scene.arm + scene.fingers].cpu().numpy()
    rows["held_local_pose"] = held[keep].cpu().numpy()
    rows["fixed_local_pose"] = fixed[keep].cpu().numpy()
    rows["finger_target"] = grip[keep].cpu().numpy()
    rows["goal_depth_m"] = depth[keep].cpu().numpy()
    rows["mass_scale"] = mass[keep].cpu().numpy()
    raw = features(variant_id, held, fixed, tip, joints[:, scene.fingers].sum(dim=-1), depth)
    return rows, raw[keep].cpu().numpy(), {k: int(v.sum()) for k, v in rejected.items()}
