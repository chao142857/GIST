"""One robot and table per tile, with any of twelve switchable nut variants."""

import math
from types import SimpleNamespace

import torch

from franka_geometry import axis, conjugate, point, product, relative, rotate
from franka_protocol_v6 import EPISODE_STEPS
from franka_scene import part_config
from franka_control import finger_joint_target, init_gripper_state
from franka_ik_scene import FrankaIKScene
from franka_variants_v6 import NUT_LEAD_YAW, VARIANTS, condition, measure, pose_features, twist


def _phase_wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class FrankaV6Scene(FrankaIKScene):
    def __init__(self, count, render=False, position_iterations=64, audit_contacts=False):
        self.fixed_names = tuple(dict.fromkeys(variant.fixed for variant in VARIANTS))
        parts = {}
        for i, name in enumerate(self.fixed_names):
            parts[f"fixed_{i}"] = part_config(name, f"Fixture_{i}", 0.05, self.park(i), True, position_iterations)
        for i, variant in enumerate(VARIANTS):
            parts[f"held_{i}"] = part_config(
                variant.held, f"Held_{i}", variant.held_mass,
                self.park(self.held_slot(i)), False, position_iterations,
            )
            parts[f"held_{i}"].spawn.activate_contact_sensors = audit_contacts
            # The generic Factory contact envelope is wider than a whole thread.
            # Generate contacts only on nearby flanks of these SDF mesh pairs.
            for part in (parts[f"fixed_{self.fixed_names.index(variant.fixed)}"], parts[f"held_{i}"]):
                part.spawn.collision_props.contact_offset = .00035 * min(variant.s_xy, variant.s_z)
        super().__init__(SimpleNamespace(steps=EPISODE_STEPS), count, render=render,
                         position_iterations=position_iterations, parts=parts)
        self.fixtures = tuple(self.scene[f"fixed_{i}"] for i in range(len(self.fixed_names)))
        self.objects = tuple(self.scene[f"held_{i}"] for i in range(len(VARIANTS)))
        self.fixture_slots = torch.tensor(
            [self.fixed_names.index(v.fixed) for v in VARIANTS], device=self.device)
        self.variant = torch.full((count,), -1, device=self.device, dtype=torch.long)
        self.grasp_symmetries = torch.tensor([v.grasp_symmetry for v in VARIANTS], device=self.device)
        self.thread_angle_per_m = self.tensor([v.thread_angle_per_m for v in VARIANTS])
        self.bottoms = self.tensor([v.held_bottom for v in VARIANTS])
        self.chamfer_z = self.tensor([v.chamfer_z for v in VARIANTS])
        self.pitch = self.tensor([v.thread_pitch for v in VARIANTS])
        self.goal_depth_m = self.tensor([0.]).expand(count).clone()
        self.fixed_goal_local = self.tensor((0., 0., 0.)).expand(count, -1).clone()
        self.grasps = self.tensor([v.held_grasp for v in VARIANTS])
        self.conditions = self.tensor([condition(v, 0.) for v in VARIANTS])
        self.task_condition = self.conditions.new_zeros((count, self.conditions.shape[1]))
        self.limits = self.conditions[:, -3:]
        self.inactive = tuple(self.ids for _ in self.objects)
        self.parked_poses = tuple(
            self.tensor((*self.park(self.held_slot(i)), 1., 0., 0., 0.)).expand(count, -1)
            for i in range(len(VARIANTS))
        )
        # V7 online kinematic helical verification state (zero extra contact-view overhead).
        self.helical_last_z = torch.zeros(count, device=self.device)
        self.helical_last_yaw = torch.zeros(count, device=self.device)
        self.helical_deepest_z = torch.zeros(count, device=self.device)
        self.helical_cw_entry = torch.zeros(count, device=self.device)
        self.helical_desc_entry = torch.zeros(count, device=self.device)
        self.helical_max_coupling_err = torch.zeros(count, device=self.device)
        self.helical_total_cw = torch.zeros(count, device=self.device)
        self.helical_desc_total = torch.zeros(count, device=self.device)
        self.helical_init_z_to_goal = torch.zeros(count, device=self.device)
        self.helical_start_engaged = torch.zeros(count, dtype=torch.bool, device=self.device)
        self.helical_prev_engaged = torch.zeros(count, dtype=torch.bool, device=self.device)
        self.helical_thread_engaged = torch.zeros(count, dtype=torch.bool, device=self.device)

    @staticmethod
    def park(slot):
        return 0., 0., -2. - 0.35 * slot

    def held_slot(self, variant):
        return len(self.fixed_names) + variant

    def _active(self, bodies, mapping, field):
        values = torch.stack([getattr(body.data, field) for body in bodies], dim=1)
        return values[self.ids, mapping.clamp_min(0)]

    def held_pose(self):
        return self._active(self.objects, self.variant, "root_link_pose_w")

    def held_velocity(self):
        return self._active(self.objects, self.variant, "root_com_vel_w")

    def fixed_pose(self):
        return self._active(self.fixtures, self.fixture_slots[self.variant], "root_link_pose_w")

    def measure(self):
        i = self.variant
        return measure(self.held_pose(), self.fixed_pose(), self.bottoms[i], self.fixed_goal_local, self.limits[i])

    def _place(self, body, ids, local):
        if not ids.numel():
            return
        world = local.clone()
        world[:, :3] += self.scene.env_origins[ids]
        body.write_root_pose_to_sim(world, env_ids=ids)
        body.write_root_velocity_to_sim(world.new_zeros((len(ids), 6)), env_ids=ids)

    def _park(self, body, ids, slot):
        if ids.numel():
            pose = self.tensor((*self.park(slot), 1., 0., 0., 0.)).expand(len(ids), -1)
            self._place(body, ids, pose)

    def reset(self, ids, joints, held_local_pose, grasp_command, fixed_local_pose, variant_id, goal_depth_m):
        self.goal_depth_m[ids] = goal_depth_m
        self.fixed_goal_local[ids, 2] = self.chamfer_z[variant_id] - goal_depth_m
        self.task_condition[ids] = self.conditions[variant_id]
        self.task_condition[ids, 3] = goal_depth_m / self.pitch[variant_id]
        previous = self.variant[ids]
        old_fixture = self.fixture_slots[previous.clamp_min(0)]
        new_fixture = self.fixture_slots[variant_id]
        self.scene.reset(ids)
        self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
        # Transfer active and retiring index groups with one device synchronization.
        groups = torch.stack((
            *( (previous == i) & (variant_id != i) for i in range(len(self.objects))),
            *(variant_id == i for i in range(len(self.objects))),
            *((previous >= 0) & (old_fixture == i) & (new_fixture != i) for i in range(len(self.fixtures))),
            *(new_fixture == i for i in range(len(self.fixtures))),
        )).cpu().numpy()
        width = len(self.objects)
        fixtures = len(self.fixtures)
        for i, body in enumerate(self.objects):
            park_ids = ids[groups[i].nonzero()[0]]
            self._park(body, park_ids, self.held_slot(i))
            active = groups[width + i].nonzero()[0]
            self._place(body, ids[active], held_local_pose[active])
        for i, body in enumerate(self.fixtures):
            park_ids = ids[groups[2 * width + i].nonzero()[0]]
            self._park(body, park_ids, i)
            active = groups[2 * width + fixtures + i].nonzero()[0]
            self._place(body, ids[active], fixed_local_pose[active])
        self.variant[ids] = variant_id
        self.inactive = tuple(self.ids[self.variant != i] for i in range(len(self.objects)))
        self.joint_goal[ids] = joints
        self.grip_state[ids] = init_gripper_state(grasp_command, self.gripper_mode)
        self.grip_goal[ids] = finger_joint_target(self.grip_state[ids])
        self.action[ids] = self.previous_action[ids] = 0.
        self.hold[ids] = self.elapsed[ids] = 0
        self.peak_abs_joint_vel[ids] = 0.
        self.ik.reset(ids)
        # Initialize V7 helical verification state directly in bolt-axis frame (valid before sim.forward()).
        bottom_local = point(held_local_pose, self.bottoms[variant_id])
        fixed_q = fixed_local_pose[:, 3:]
        inv_fq = conjugate(fixed_q)
        local_bottom = rotate(inv_fq, bottom_local - fixed_local_pose[:, :3])
        z_in_bolt = local_bottom[:, 2]
        r_xy = local_bottom[:, :2].norm(dim=-1)
        rel_q = product(inv_fq, held_local_pose[:, 3:])
        rel_yaw = _phase_wrap(twist(rel_q))
        z_ax = axis(rel_q)
        tilt = torch.atan2(z_ax[:, :2].norm(dim=-1), z_ax[:, 2])
        coaxial = (r_xy <= 2.5 * self.limits[variant_id, 0]) & (tilt <= 2.5 * self.limits[variant_id, 2])
        chamfer_v = self.chamfer_z[variant_id]
        pitch_v = self.pitch[variant_id]
        in_thread = coaxial & (z_in_bolt <= chamfer_v + 0.05 * pitch_v)
        z_to_goal = z_in_bolt - self.fixed_goal_local[ids, 2]
        self.helical_last_z[ids] = z_in_bolt
        self.helical_last_yaw[ids] = rel_yaw
        self.helical_deepest_z[ids] = torch.where(in_thread, z_in_bolt, chamfer_v + pitch_v)
        self.helical_cw_entry[ids] = 0.
        self.helical_desc_entry[ids] = 0.
        self.helical_max_coupling_err[ids] = 0.
        self.helical_total_cw[ids] = 0.
        self.helical_desc_total[ids] = 0.
        self.helical_init_z_to_goal[ids] = z_to_goal
        self.helical_start_engaged[ids] = coaxial & (z_in_bolt < chamfer_v)
        self.helical_prev_engaged[ids] = coaxial
        self.helical_thread_engaged[ids] = in_thread

    def _update_helical_progress(self):
        i = self.variant
        held, fixed = self.held_pose(), self.fixed_pose()
        inv_fq = conjugate(fixed[:, 3:])
        bottom = point(held, self.bottoms[i])
        local_bottom = rotate(inv_fq, bottom - fixed[:, :3])
        cur_z = local_bottom[:, 2]
        r_xy = local_bottom[:, :2].norm(dim=-1)
        rel_q = product(inv_fq, held[:, 3:])
        cur_yaw = _phase_wrap(twist(rel_q))
        z_ax = axis(rel_q)
        tilt = torch.atan2(z_ax[:, :2].norm(dim=-1), z_ax[:, 2])
        pitch = self.pitch[i]
        chamfer = self.chamfer_z[i]
        coaxial = (r_xy <= 2.5 * self.limits[i, 0]) & (tilt <= 2.5 * self.limits[i, 2])
        in_thread = coaxial & (cur_z <= chamfer + 0.05 * pitch)

        # Continuous engaged segment rule:
        # 1. Leaving coaxial alignment or withdrawing above chamfer + 0.05*pitch clears all
        #    segment accumulators and clears start_engaged (prevents banking/off-axis undo/air spin).
        # 2. Entering continuously from coaxial above chamfer accumulates the in-thread fraction.
        # 3. Re-entering from off-axis starts cleanly from 0 at cur_z.
        engaged_step = self.helical_prev_engaged & coaxial
        continuing = self.helical_thread_engaged & in_thread
        fresh_coaxial_entry = (~self.helical_thread_engaged) & in_thread & engaged_step
        active_accum = continuing | fresh_coaxial_entry

        old_depth = (chamfer - self.helical_last_z).clamp_min(0.)
        new_depth = (chamfer - cur_z).clamp_min(0.)
        dz = new_depth - old_depth
        travel = (cur_z - self.helical_last_z).abs()
        fraction = torch.where(travel > 0., dz.abs() / travel.clamp_min(1.e-15),
                               (cur_z <= chamfer).to(cur_z.dtype))
        dyaw = _phase_wrap(self.helical_last_yaw - cur_yaw)

        base_cw = torch.where(continuing, self.helical_cw_entry, 0.)
        base_desc = torch.where(continuing, self.helical_desc_entry, 0.)
        base_max_err = torch.where(continuing, self.helical_max_coupling_err, 0.)
        base_deepest = torch.where(continuing, self.helical_deepest_z, chamfer + pitch)

        step_cw = torch.where(active_accum, dyaw * fraction, 0.)
        step_desc = torch.where(active_accum, dz, 0.)
        new_cw = base_cw + step_cw
        new_desc = base_desc + step_desc
        inst_err = (new_desc - (new_cw / math.tau) * pitch).abs()
        new_max_err = torch.where(in_thread, torch.maximum(base_max_err, inst_err), 0.)

        self.helical_cw_entry = torch.where(in_thread, new_cw, 0.)
        self.helical_desc_entry = torch.where(in_thread, new_desc, 0.)
        self.helical_max_coupling_err = new_max_err
        self.helical_deepest_z = torch.where(in_thread, torch.minimum(base_deepest, cur_z), chamfer + pitch)
        self.helical_start_engaged = self.helical_start_engaged & in_thread
        self.helical_total_cw += torch.where(engaged_step, dyaw, 0.)
        self.helical_desc_total += torch.where(engaged_step, self.helical_last_z - cur_z, 0.)
        self.helical_last_z = cur_z
        self.helical_last_yaw = cur_yaw
        self.helical_prev_engaged = coaxial
        self.helical_thread_engaged = in_thread

    def _helical_verified(self, offset):
        i = self.variant
        pitch = self.pitch[i]
        axlim = self.limits[i, 1]
        chamfer = self.chamfer_z[i]
        entered = self.helical_thread_engaged & (self.helical_deepest_z < chamfer - 0.15 * pitch)
        # Near-Mouth & Free-Space (or re-entered Engaged): continuous post-entry coaxial helical screwing
        min_turns_nmfs = ((self.goal_depth_m - axlim) / pitch - 0.24).clamp_min(0.07)
        cw_entry_turns = self.helical_cw_entry / math.tau
        coupling_ok = (
            ((self.helical_desc_entry - cw_entry_turns * pitch).abs() <= 0.35 * pitch)
            & (self.helical_max_coupling_err <= 0.35 * pitch)
        )
        ok_nmfs = (cw_entry_turns >= min_turns_nmfs) & coupling_ok
        # Engaged (continuous without withdrawing): require >= 0.12 turns (43.2 deg) coupled in-thread
        min_turns_eng = ((self.helical_init_z_to_goal - axlim) / pitch - 0.24).clamp_min(0.12)
        ok_eng = (cw_entry_turns >= min_turns_eng) & coupling_ok
        return entered & torch.where(self.helical_start_engaged, ok_eng, ok_nmfs)

    def step(self, action, keep_initial_targets=False, substep_callback=None, keep_joint_mask=None):
        result = super().step(action, keep_initial_targets, substep_callback, keep_joint_mask)
        for body, ids, local in zip(self.objects, self.inactive, self.parked_poses, strict=True):
            self._place(body, ids, local[:len(ids)])
        return result

    def observations(self):
        tip, held, fixed = self.tip_pose(), self.held_pose(), self.fixed_pose()
        i = self.variant
        mount = self.robot.data.root_pose_w
        fixed_goal = torch.cat((point(fixed, self.fixed_goal_local), fixed[:, 3:]), dim=-1)
        held_goal = torch.cat((point(held, self.bottoms[i]), held[:, 3:]), dim=-1)
        held_grasp = torch.cat((point(held, self.grasps[i]), held[:, 3:]), dim=-1)
        offset, orientation = relative(held_goal, fixed_goal)
        thread_rate = self.thread_angle_per_m[i]
        policy = torch.cat((
            self.robot.data.joint_pos[:, self.arm + self.fingers], self.action,
            pose_features(*relative(tip, mount), 1),
            pose_features(*relative(held_grasp, tip), self.grasp_symmetries[i]),
            pose_features(*relative(fixed_goal, tip), 1),
            pose_features(offset, orientation, thread_rate > 0,
                          (offset[:, 2] - self.goal_depth_m) * thread_rate + NUT_LEAD_YAW),
            self.task_condition,
        ), dim=-1)
        critic = torch.cat((
            policy, self.robot.data.joint_vel[:, self.arm + self.fingers],
            self.robot.data.body_vel_w[:, self.tip], self.held_velocity(),
            (1. - self.elapsed[:, None] / EPISODE_STEPS).clamp(0., 1.), self.contact_signal(),
        ), dim=-1)
        return policy, critic
