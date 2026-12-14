"""Batched control-step rewards and outcomes in the moving palm frame."""

from __future__ import annotations

import math

import torch

from . import specs as s


TASK_COLUMN_INDEX = {
    task: {column: i for i, column in enumerate(s.TASK_SHARED_PREFIX + columns)}
    for task, columns in s.TASK_SPECIFIC_COLUMNS.items()
}
SHARED_COLUMN_INDEX = {column: i for i, column in enumerate(s.TASK_SHARED_PREFIX)}


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternions to body-to-palm rotation matrices."""
    w, x, y, z = q.unbind(-1)
    scale = 2.0 / q.square().sum(-1).clamp_min(torch.finfo(q.dtype).tiny)
    xx, yy, zz = scale * x * x, scale * y * y, scale * z * z
    xy, xz, yz = scale * x * y, scale * x * z, scale * y * z
    wx, wy, wz = scale * w * x, scale * w * y, scale * w * z
    return torch.stack((
        1 - yy - zz, xy - wz, xz + wy,
        xy + wz, 1 - xx - zz, yz - wx,
        xz - wy, yz + wx, 1 - xx - yy,
    ), dim=-1).unflatten(-1, (3, 3))


def rotation_6d(rot: torch.Tensor) -> torch.Tensor:
    return torch.cat((rot[..., :, 0], rot[..., :, 1]), dim=-1)


try:
    from .symmetry import get_padded_symmetry_tensor, nearest_symmetry_relative_rot6d_torch
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}.symmetry":
        raise

    # Keep CPU mechanics usable while the shared symmetry module is being built.
    def get_padded_symmetry_tensor(device="cpu"):
        from itertools import permutations, product

        eye = torch.eye(3)
        flip = torch.diag(torch.tensor((1., -1., -1.)))

        def about_z(count):
            half = torch.arange(count) * (math.pi / count)
            zero = torch.zeros_like(half)
            return quat_to_rotmat(torch.stack((half.cos(), zero, zero, half.sin()), -1))

        def dihedral(count):
            rot = about_z(count)
            return torch.cat((rot, rot @ flip))

        cube = []
        for axes in permutations(range(3)):
            for signs in product((-1., 1.), repeat=3):
                matrix = eye[list(axes)] * torch.tensor(signs)[:, None]
                if torch.linalg.det(matrix) > 0:
                    cube.append(matrix)
        groups = (eye[None], about_z(2), torch.cat((about_z(2), about_z(2) @ flip)),
                  dihedral(3), dihedral(6), torch.stack(cube))
        return torch.stack([group.repeat(24 // len(group), 1, 1) for group in groups]).to(device)

    def nearest_symmetry_relative_rot6d_torch(q_cur, q_goal, sym_group_ids, sym_tensor):
        current_to_goal = quat_to_rotmat(q_cur).transpose(-1, -2) @ quat_to_rotmat(q_goal)
        candidates = current_to_goal[:, None] @ sym_tensor[sym_group_ids].to(q_cur)
        traces = candidates.diagonal(dim1=-2, dim2=-1).sum(-1)
        best = traces.argmax(dim=1)
        rel = candidates[torch.arange(len(best), device=best.device), best]
        cosine = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
        skew = rel - rel.transpose(-1, -2)
        sine = 0.5 * skew[:, [2, 0, 1], [1, 2, 0]].norm(dim=-1)
        return torch.atan2(sine, cosine.clamp(-1.0, 1.0)), rotation_6d(rel)


class SharpaV3Mechanics:
    """Track one episode per row, with unified early-win termination and targeted rotation."""

    _FLOAT_STATE = (
        "cum_angle_rad", "goal_error", "continuous_progress", "secondary_metric",
        "_potential", "_spin_best_frac", "_orientation_scale_rad", "_spin_scale_rad", "_min_sym_rad",
        "_min_spin_err", "_min_xy_err", "_max_clean_lift", "_contact_finger_sum",
        "_ang_speed_ema", "_lin_speed_ema",
    )
    _COUNT_STATE = ("hold_steps", "post_goal_steps", "thumb_makes", "thumb_breaks", "ep_steps", "_samples")
    _BOOL_STATE = ("ever_dropped", "ever_out_of_plane", "win_latched", "terminated", "truncated",
                   "_prev_thumb_contact", "_prev_valid", "_palm_loaded")

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device = "cpu",
        *,
        translate_xy_tol_m: float = s.TRANSLATE_XY_TOL_M,
    ):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.translate_xy_tol_m = float(translate_xy_tol_m)
        self.episode_steps = s.EPISODE_STEPS
        self.task_rows = torch.zeros((num_envs, s.RAW_TASK_COLS), device=self.device)
        self.task_id = torch.full((num_envs,), -1, dtype=torch.long, device=self.device)
        self.asset_id = torch.zeros_like(self.task_id)
        self.tier_id = torch.zeros_like(self.task_id)
        for name in self._FLOAT_STATE:
            setattr(self, name, self.task_rows.new_zeros(num_envs))
        for name in self._COUNT_STATE:
            setattr(self, name, torch.zeros_like(self.task_id))
        for name in self._BOOL_STATE:
            setattr(self, name, torch.zeros_like(self.task_id, dtype=torch.bool))
        self.goal_quat_palm = self.task_rows.new_zeros((num_envs, 4))
        self.goal_quat_palm[:, 0] = 1.0
        self.sym_group_id = torch.zeros_like(self.task_id)
        self.goal_xy = self.task_rows.new_zeros((num_envs, 2))
        self.rest_z_palm = self.task_rows.new_zeros(num_envs)
        self.target_angle_rad = torch.zeros_like(self.rest_z_palm)
        self.target_lift_z_m = torch.zeros_like(self.rest_z_palm)
        self._prev_pos = self.task_rows.new_zeros((num_envs, 3))
        self._prev_rot = torch.eye(3, device=self.device).expand(num_envs, -1, -1).clone()
        self._init_rot = torch.eye(3, device=self.device).expand(num_envs, -1, -1).clone()
        self._linvel_ema = self.task_rows.new_zeros((num_envs, 3))
        self._angvel_ema = self.task_rows.new_zeros((num_envs, 3))
        self._sym_tensor = get_padded_symmetry_tensor(self.device)
        self._workspace_xy = self.task_rows.new_tensor((0.11, 0.0))
        self.rel_rot6d = self.task_rows.new_zeros((num_envs, 6))
        self._goal = self.task_rows.new_zeros((num_envs, 4))
        self._live = torch.zeros_like(self._goal)

    @property
    def total_turns(self):
        return self.cum_angle_rad / math.tau

    @property
    def goal_and_progress(self):
        hold_frac = (self.hold_steps / 30.0).clamp_max(1.0)
        return torch.cat((self.rel_rot6d, self._goal, self._live,
                          hold_frac[:, None], self.win_latched[:, None]), dim=-1)

    @torch.no_grad()
    def reset_idx(self, env_ids, task_rows, init_obj_pos_palm, init_obj_quat_palm):
        """Reset using the executed initial pose, including any translation offset."""
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        rows = torch.as_tensor(task_rows, device=self.device, dtype=self.task_rows.dtype)
        pos = torch.as_tensor(init_obj_pos_palm, device=self.device, dtype=rows.dtype)
        quat = torch.as_tensor(init_obj_quat_palm, device=self.device, dtype=rows.dtype)
        self.task_rows[ids] = rows
        shared = SHARED_COLUMN_INDEX
        tasks = rows[:, shared["task_id"]].long()
        self.task_id[ids] = tasks
        self.asset_id[ids] = rows[:, shared["asset_id"]].long()
        self.tier_id[ids] = rows[:, shared["tier_id"]].long()
        for name in (*self._FLOAT_STATE, *self._COUNT_STATE, *self._BOOL_STATE):
            getattr(self, name)[ids] = 0
        self._goal[ids] = 0
        self._live[ids] = 0

        def select(task, *columns):
            indices = [TASK_COLUMN_INDEX[task][name] for name in columns]
            return rows[:, indices]

        translation = s.TASK_INHAND_TRANSLATE
        lifting = s.TASK_FINGERTIP_LIFT
        planar, axial = tasks == s.TASK_PLANAR_SPIN, tasks == s.TASK_AXIAL_ROLL
        translate, lift = tasks == translation, tasks == lifting
        goal_angle = torch.where(
            planar, select(s.TASK_PLANAR_SPIN, "target_angle_rad").squeeze(-1),
            torch.where(axial, select(s.TASK_AXIAL_ROLL, "target_angle_rad").squeeze(-1), 0.0),
        )
        self.target_angle_rad[ids] = goal_angle
        target_lift = torch.where(lift, select(lifting, "target_lift_z_m").squeeze(-1), 0.0)
        self.target_lift_z_m[ids] = target_lift
        self.rest_z_palm[ids] = pos[:, 2]
        goal_xy = pos[:, :2] + (
            select(translation, "goal_dx_m", "goal_dy_m") - select(translation, "init_dx_m", "init_dy_m")
        )
        self.goal_xy[ids] = torch.where(translate[:, None], goal_xy, pos[:, :2])

        goal_quat = quat.clone()
        sym_id = torch.zeros_like(tasks)
        orientation = torch.zeros_like(tasks, dtype=torch.bool)
        for task in (s.TASK_POLY_REORIENT, lifting):
            mask = tasks == task
            orientation |= mask
            goal_quat = torch.where(mask[:, None], select(task, "goal_qw", "goal_qx", "goal_qy", "goal_qz"), goal_quat)
            sym_id = torch.where(mask, select(task, "sym_group_id").squeeze(-1).long(), sym_id)
        self.goal_quat_palm[ids] = goal_quat
        self.sym_group_id[ids] = sym_id
        distance, relative = nearest_symmetry_relative_rot6d_torch(quat, goal_quat, sym_id, self._sym_tensor)
        self.rel_rot6d[ids] = torch.where(orientation[:, None], relative, 0.0)
        self._min_sym_rad[ids] = distance
        self._orientation_scale_rad[ids] = (distance + 0.18).clamp_min(0.35)
        self._min_spin_err[ids] = goal_angle
        self._spin_scale_rad[ids] = (goal_angle + 0.18).clamp_min(0.35)
        xy_err = (pos[:, :2] - self.goal_xy[ids]).norm(dim=-1)
        self._min_xy_err[ids] = xy_err

        spin = planar | axial
        error = torch.where(orientation, distance, goal_angle)
        error = torch.where(translate, xy_err, torch.where(lift, torch.maximum(target_lift, distance), error))
        self.goal_error[ids] = error
        self.continuous_progress[ids] = torch.where(
            translate, -xy_err,
            torch.where(spin, -goal_angle, torch.where(orientation & ~lift, -distance, 0.0)),
        )
        self._prev_pos[ids] = pos
        init_rot = quat_to_rotmat(quat)
        self._prev_rot[ids] = init_rot
        self._init_rot[ids] = init_rot
        self._linvel_ema[ids] = 0.0
        self._angvel_ema[ids] = 0.0
        axis = init_rot[:, :, 0]
        init_valid = (
            (planar & (axis[:, :2].norm(dim=-1) >= s.PLANAR_MIN_PROJ_NORM))
            | (axial & (axis[:, 2].abs() <= s.AXIAL_MAX_Z_TILT_SIN))
        )
        self._prev_valid[ids] = init_valid

        proximity = 1.0 - distance / self._orientation_scale_rad[ids]
        spin_proximity = torch.exp(-goal_angle / self._spin_scale_rad[ids]) * init_valid.float()
        self._spin_best_frac[ids] = torch.where(spin, spin_proximity, 0.0)
        self._potential[ids] = torch.where(
            lift, 0.20 * proximity,
            torch.where(orientation, 0.65 * proximity,
                        torch.where(spin, 0.0,
                                    torch.where(translate, 0.75 * (1.0 - (xy_err / 0.035).clamp(0.0, 1.0)), 0.0))),
        )
        self._goal[ids] = torch.where(orientation[:, None], goal_quat, 0.0)
        self._goal[ids, :2] = torch.where(translate[:, None], self.goal_xy[ids], self._goal[ids, :2])
        self._goal[ids, 0] = torch.where(spin, goal_angle, self._goal[ids, 0])
        # Lift uses the relative rotation block for its orientation goal.
        self._goal[ids, 0] = torch.where(lift, target_lift, self._goal[ids, 0])
        self._goal[ids, 1:] = torch.where(lift[:, None], 0.0, self._goal[ids, 1:])
        self._live[ids, 0] = error
        self._live[ids, 1] = torch.where(spin, goal_angle, 0.0)
        self._live[ids, 2] = torch.where(lift, target_lift, 0.0)
        self._live[ids, 3] = torch.where(lift, distance, 0.0)

    @torch.no_grad()
    def step(self, obj_pos_palm, obj_quat_palm, obj_linvel_palm, obj_angvel_palm,
             finger_forces, palm_force, action, ep_step):
        """Advance a control tick using palm-frame poses, velocities and contact force magnitudes."""
        active = (self.task_id >= 0) & ~(self.terminated | self.truncated)
        tasks = self.task_id
        reorient = tasks == s.TASK_POLY_REORIENT
        planar, axial = tasks == s.TASK_PLANAR_SPIN, tasks == s.TASK_AXIAL_ROLL
        translate, lift = tasks == s.TASK_INHAND_TRANSLATE, tasks == s.TASK_FINGERTIP_LIFT
        spin = planar | axial
        palm_force = palm_force.reshape(self.num_envs)
        ep_step = torch.as_tensor(ep_step, device=self.device).reshape(-1).expand(self.num_envs)
        fingers = finger_forces > s.CONTACT_FORCE_THRESHOLD_N
        finger_count = fingers.sum(dim=-1)
        thumb = fingers[:, 0]
        palm_unloaded = palm_force <= s.CONTACT_FORCE_THRESHOLD_N
        self.thumb_makes += active & thumb & ~self._prev_thumb_contact
        self.thumb_breaks += active & ~thumb & self._prev_thumb_contact
        self._prev_thumb_contact.copy_(torch.where(active, thumb, self._prev_thumb_contact))
        self._palm_loaded.copy_(torch.where(active, ~palm_unloaded, self._palm_loaded))
        self._contact_finger_sum += torch.where(active, finger_count, 0)
        self._samples += active
        self.ep_steps.copy_(torch.where(active, ep_step, self.ep_steps))

        xy = obj_pos_palm[:, :2]
        dropped_now = ((obj_pos_palm[:, 2] < s.DROP_MIN_Z_PALM_M)
                       | ((xy - self._workspace_xy).norm(dim=-1) > s.DROP_MAX_RADIUS_PALM_M))
        new_drop = active & dropped_now & ~self.ever_dropped
        self.ever_dropped |= active & dropped_now
        alive = active & ~self.ever_dropped

        rot = quat_to_rotmat(obj_quat_palm)
        axis, prev_axis = rot[:, :, 0], self._prev_rot[:, :, 0]
        proj_norm = axis[:, :2].norm(dim=-1)
        prev_proj_norm = prev_axis[:, :2].norm(dim=-1)
        spin_out_of_plane = alive & spin & (axis[:, 2].abs() > s.SPIN_MAX_TILT_TERM_SIN)
        self.ever_out_of_plane |= spin_out_of_plane
        alive = alive & ~spin_out_of_plane
        x, y = axis[:, :2].unbind(-1)
        prev_x, prev_y = prev_axis[:, :2].unbind(-1)
        yaw_step = torch.atan2(prev_x * y - prev_y * x, prev_x * x + prev_y * y)
        body_step = self._prev_rot.transpose(-1, -2) @ rot
        roll_step = torch.atan2(body_step[:, 2, 1] - body_step[:, 1, 2],
                                body_step[:, 1, 1] + body_step[:, 2, 2])
        skew = body_step - body_step.transpose(-1, -2)
        skew_vec = 0.5 * skew[:, [2, 0, 1], [1, 2, 0]]
        step_sin = skew_vec.norm(dim=-1)
        step_cos = ((body_step.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
        step_angle = torch.atan2(step_sin, step_cos)
        rot_vec_palm = torch.einsum(
            "nij,nj->ni",
            self._prev_rot,
            skew_vec * (step_angle / step_sin.clamp_min(1e-8)).unsqueeze(-1),
        )
        inst_angvel = (rot_vec_palm / s.CONTROL_DT).clamp(-12.0, 12.0)
        inst_linvel = ((obj_pos_palm - self._prev_pos) / s.CONTROL_DT).clamp(-1.0, 1.0)
        new_angvel_ema = 0.92 * self._angvel_ema + 0.08 * inst_angvel
        new_linvel_ema = 0.92 * self._linvel_ema + 0.08 * inst_linvel
        self._angvel_ema.copy_(torch.where(active[:, None], new_angvel_ema, self._angvel_ema))
        self._linvel_ema.copy_(torch.where(active[:, None], new_linvel_ema, self._linvel_ema))
        step_ang_speed = self._angvel_ema.norm(dim=-1)
        step_lin_speed = self._linvel_ema.norm(dim=-1)

        # Scalar speed magnitude (cannot cancel under +/- jitter inside the hold window).
        inst_ang_speed = inst_angvel.norm(dim=-1)
        phys_ang_speed = obj_angvel_palm.norm(dim=-1).clamp_max(12.0)
        scalar_ang_speed = torch.maximum(inst_ang_speed, phys_ang_speed)
        inst_lin_speed = inst_linvel.norm(dim=-1)
        phys_lin_speed = obj_linvel_palm.norm(dim=-1).clamp_max(1.0)
        scalar_lin_speed = torch.maximum(inst_lin_speed, phys_lin_speed)
        self._ang_speed_ema.copy_(torch.where(active, 0.92 * self._ang_speed_ema + 0.08 * scalar_ang_speed, self._ang_speed_ema))
        self._lin_speed_ema.copy_(torch.where(active, 0.92 * self._lin_speed_ema + 0.08 * scalar_lin_speed, self._lin_speed_ema))
        spin_ang_speed = torch.maximum(scalar_ang_speed, self._ang_speed_ema)

        valid_proj = (proj_norm >= s.PLANAR_MIN_PROJ_NORM) & planar
        valid_axis = (axis[:, 2].abs() <= s.AXIAL_MAX_Z_TILT_SIN) & axial
        valid = valid_proj | valid_axis
        raw_spin_step = torch.where(planar, yaw_step, roll_step)
        # Always integrate true geometric rotation whenever the axis is well-defined
        # (including moderately tilted states < 65 deg) so turning while tilted cannot
        # hide overshoot from cum_angle_rad, and cross-check directly against _init_rot.
        planar_well_defined = planar & (proj_norm >= 0.25) & (prev_proj_norm >= 0.25)
        angle_step = torch.where(alive & (axial | planar_well_defined), raw_spin_step, 0.0)
        self.cum_angle_rad += angle_step

        init_axis = self._init_rot[:, :, 0]
        direct_yaw = torch.atan2(
            init_axis[:, 0] * axis[:, 1] - init_axis[:, 1] * axis[:, 0],
            init_axis[:, 0] * axis[:, 0] + init_axis[:, 1] * axis[:, 1],
        )
        rel_init = self._init_rot.transpose(-1, -2) @ rot
        # Minimal-geodesic swing-twist decomposition for axial_roll: align the current
        # roller axis v = rel_init[:, :, 0] back to e_1 = (1, 0, 0) before reading body +X
        # twist, eliminating holonomy/coupling from legal in-plane yaw drift while keeping
        # tilt-then-turn overshoot fully detected.
        vx, vy, vz = rel_init[:, 0, 0], rel_init[:, 1, 0], rel_init[:, 2, 0]
        one_plus_vx = 1.0 + vx
        safe_swing = one_plus_vx > 1e-4
        inv_swing = torch.where(safe_swing, 1.0 / one_plus_vx.clamp_min(1e-4), torch.zeros_like(vx))
        swing_mat = torch.zeros_like(rel_init)
        swing_mat[:, 0, 0] = vx
        swing_mat[:, 0, 1] = vy
        swing_mat[:, 0, 2] = vz
        swing_mat[:, 1, 0] = -vy
        swing_mat[:, 1, 1] = 1.0 - vy * vy * inv_swing
        swing_mat[:, 1, 2] = -vy * vz * inv_swing
        swing_mat[:, 2, 0] = -vz
        swing_mat[:, 2, 1] = -vy * vz * inv_swing
        swing_mat[:, 2, 2] = 1.0 - vz * vz * inv_swing
        swing_180 = torch.diag(rel_init.new_tensor((-1.0, -1.0, 1.0))).expand_as(rel_init)
        swing_align = torch.where(safe_swing[:, None, None], swing_mat, swing_180)
        twist_rel = swing_align @ rel_init
        direct_roll = torch.atan2(
            twist_rel[:, 2, 1] - twist_rel[:, 1, 2],
            twist_rel[:, 1, 1] + twist_rel[:, 2, 2],
        )
        direct_angle = torch.where(planar, direct_yaw, direct_roll)
        pose_angle_err = torch.atan2(
            torch.sin(self.target_angle_rad - direct_angle),
            torch.cos(self.target_angle_rad - direct_angle),
        ).abs()

        self._prev_pos.copy_(torch.where(active[:, None], obj_pos_palm, self._prev_pos))
        self._prev_rot.copy_(torch.where(active[:, None, None], rot, self._prev_rot))
        self._prev_valid.copy_(torch.where(active & spin, valid, self._prev_valid))
        spin_signed_err = self.target_angle_rad - self.cum_angle_rad
        cum_spin_err = spin_signed_err.abs()
        spin_error = torch.maximum(cum_spin_err, pose_angle_err)
        spin_control = (finger_count >= 2) & (valid_axis | (valid_proj & (palm_unloaded | (finger_count >= 3))))
        spin_held = (
            spin
            & spin_control
            & (cum_spin_err < s.SPIN_GOAL_TOL_RAD)
            & (pose_angle_err < s.SPIN_GOAL_TOL_RAD)
            & (spin_ang_speed < s.SPIN_MAX_ANGVEL_RADS)
        )

        distance, relative = nearest_symmetry_relative_rot6d_torch(
            obj_quat_palm, self.goal_quat_palm, self.sym_group_id, self._sym_tensor,
        )
        self.rel_rot6d.copy_(torch.where((active & (reorient | lift))[:, None], relative, self.rel_rot6d))
        speed = step_ang_speed
        rot_held = (reorient & (finger_count >= 2) & (distance < s.POLY_GOAL_TOL_RAD)
                    & (speed < s.POLY_MAX_ANGVEL_RADS))

        xy_delta = self.goal_xy - xy
        xy_err = xy_delta.norm(dim=-1)
        translate_lin_speed = torch.maximum(scalar_lin_speed, self._lin_speed_ema)
        translate_control = ((finger_count >= 2) | ((finger_count >= 1) & ~palm_unloaded))
        translate_control &= translate_lin_speed < s.TRANSLATE_MAX_LINVEL_MS
        translate_held = translate & translate_control & (xy_err < self.translate_xy_tol_m)

        lift_z = obj_pos_palm[:, 2] - self.rest_z_palm
        z_err = (lift_z - self.target_lift_z_m).abs()
        force_closure = thumb & (fingers[:, 1:].sum(dim=-1) >= s.LIFT_MIN_FINGERS - 1)
        lift_control = palm_unloaded & force_closure
        lift_held = (lift & lift_control & (z_err < s.LIFT_Z_TOL_M)
                     & (distance < s.LIFT_GOAL_TOL_RAD) & (speed < s.LIFT_MAX_ANGVEL_RADS))

        held = alive & (rot_held | spin_held | translate_held | lift_held)
        self.hold_steps.copy_(torch.where(active, torch.where(held, self.hold_steps + 1, 0), self.hold_steps))
        hold_target = torch.where(
            reorient, s.POLY_HOLD_STEPS,
            torch.where(spin, s.SPIN_HOLD_STEPS,
                        torch.where(translate, s.TRANSLATE_HOLD_STEPS, s.LIFT_HOLD_STEPS)),
        )
        early_win = held & (self.hold_steps >= hold_target)
        self.win_latched |= early_win
        self.terminated |= new_drop | early_win | spin_out_of_plane
        self.truncated |= active & ~self.terminated & (ep_step >= self.episode_steps)

        hold_frac = (self.hold_steps / hold_target).clamp_max(1.0)
        rot_frac = (1.0 - distance / self._orientation_scale_rad.clamp_min(0.35)).clamp_min(-1.0)
        orient_near = (1.0 - distance / (3 * s.POLY_GOAL_TOL_RAD)).clamp(0.0, 1.0)
        orient_slow = (1.0 - speed / (3 * s.POLY_MAX_ANGVEL_RADS)).clamp(0.0, 1.0)
        orient_support = (finger_count / 2).clamp_max(1.0)
        rot_potential = (0.65 * rot_frac + 0.15 * orient_near * orient_slow * orient_support
                         + 0.20 * hold_frac)

        # Option A (Targeted Roll / Spin-to-Angle):
        # 1) Bounded monotonic high-water-mark goal-error progress (zero per-step holding tax
        #    outside the target band, zero reward for backward motion / overshoot / repeat oscillation).
        # 2) Small-scale discount-consistent PBRS hold-progress potential (active only within
        #    3 * SPIN_GOAL_TOL_RAD of target; strictly non-positive over any closed hold oscillation).
        spin_frac = torch.where(
            alive & valid,
            torch.exp(-spin_error / self._spin_scale_rad.clamp_min(0.35)),
            0.0,
        )
        next_spin_best = torch.maximum(self._spin_best_frac, spin_frac)
        spin_goal_shaping = 12.0 * (next_spin_best - self._spin_best_frac)
        self._spin_best_frac.copy_(torch.where(active & spin, next_spin_best, self._spin_best_frac))

        spin_near = (1.0 - spin_error / (3.0 * s.SPIN_GOAL_TOL_RAD)).clamp(0.0, 1.0)
        spin_slow = (1.0 - spin_ang_speed / (3.0 * s.SPIN_MAX_ANGVEL_RADS)).clamp(0.0, 1.0)
        spin_support = (alive & spin_control).float()
        spin_hold_pot = torch.where(
            alive & valid,
            0.25 * spin_near * spin_slow * spin_support + 0.75 * hold_frac,
            0.0,
        )

        translate_potential = 0.75 * (1.0 - (xy_err / 0.035).clamp(0.0, 1.0)) + 0.25 * hold_frac
        # Returning toward the requested height must improve the potential on
        # either side of it. A saturated altitude bonus rewards overshoot.
        lift_frac = (1.0 - z_err / self.target_lift_z_m.clamp_min(0.005)).clamp_min(-2.0)
        unload_frac = (1.0 - (palm_force / 1.5).clamp(0.0, 1.0)) * force_closure
        lift_potential = 0.40 * lift_frac + 0.20 * unload_frac + 0.20 * rot_frac + 0.20 * hold_frac
        potential = torch.where(
            lift, lift_potential,
            torch.where(translate, translate_potential,
                        torch.where(spin, spin_hold_pot, rot_potential)),
        )
        spin_fail = new_drop | spin_out_of_plane
        spin_hold_next = torch.where(spin_fail, 0.0, spin_hold_pot)
        shaping = torch.where(
            spin,
            spin_goal_shaping + 4.0 * (s.SHAPING_DISCOUNT * spin_hold_next - self._potential),
            torch.where(reorient, 20.0, 22.0) * (potential - self._potential),
        )
        self._potential.copy_(torch.where(active, torch.where(spin, spin_hold_next, potential), self._potential))
        effort = 0.01 * action.square().mean(dim=-1).clamp_max(1.0)
        failure_penalty = torch.where(spin, 1.0, 4.0) * spin_fail
        reward = torch.where(active, shaping + 35.0 * early_win - failure_penalty - effort, 0.0)

        self._min_sym_rad.copy_(torch.where(alive & reorient, torch.minimum(self._min_sym_rad, distance),
                                            self._min_sym_rad))
        self._min_spin_err.copy_(torch.where(alive & spin, torch.minimum(self._min_spin_err, spin_error),
                                             self._min_spin_err))
        self._min_xy_err.copy_(torch.where(alive & translate, torch.minimum(self._min_xy_err, xy_err),
                                           self._min_xy_err))
        self._max_clean_lift.copy_(torch.where(alive & lift & lift_control,
                                               torch.maximum(self._max_clean_lift, lift_z), self._max_clean_lift))
        error = torch.where(spin, spin_error, torch.where(translate, xy_err,
                                                         torch.where(lift, torch.maximum(z_err, distance), distance)))
        progress = torch.where(
            spin, -self._min_spin_err,
            torch.where(translate, -self._min_xy_err,
                        torch.where(lift, self._max_clean_lift, -self._min_sym_rad)),
        )
        secondary = self.hold_steps * s.CONTROL_DT
        self.goal_error.copy_(torch.where(active, error, self.goal_error))
        self.continuous_progress.copy_(torch.where(active, progress, self.continuous_progress))
        self.secondary_metric.copy_(torch.where(active, secondary, self.secondary_metric))

        live = torch.stack((
            error,
            torch.where(lift, lift_z, torch.where(translate, xy_delta[:, 0], torch.where(spin, spin_signed_err, progress))),
            torch.where(lift, z_err, torch.where(translate, xy_delta[:, 1], torch.where(spin, self.cum_angle_rad, secondary))),
            torch.where(lift, distance, torch.where(spin, valid.float(), torch.where(translate, progress, rot_frac))),
        ), dim=-1)
        self._live.copy_(torch.where(active[:, None], live, self._live))
        return self._result(reward)

    def _result(self, reward):
        lift_loaded = (self.task_id == s.TASK_FINGERTIP_LIFT) & self._palm_loaded
        failure = torch.where(lift_loaded, 3, 2)
        failure = torch.where(self.ever_out_of_plane, 4, failure)
        failure = torch.where(self.ever_dropped, 1, failure)
        failure = torch.where(self.win_latched, 0, failure)
        survival = self.post_goal_steps * s.CONTROL_DT
        outcome = torch.stack((
            self.task_id, self.asset_id, self.tier_id, self.win_latched, self.goal_error,
            self.continuous_progress, self.secondary_metric, survival, failure,
            self.ep_steps, self.thumb_makes, self.thumb_breaks,
            self._contact_finger_sum / self._samples.clamp_min(1), self.ever_dropped,
        ), dim=-1)
        return {
            "reward": reward, "win": self.win_latched.clone(), "dropped": self.ever_dropped.clone(),
            "terminated": self.terminated.clone(), "truncated": self.truncated.clone(),
            "done": self.terminated | self.truncated, "goal_and_progress": self.goal_and_progress,
            "outcome": outcome, "outcomes": outcome, "failure_code": failure,
            "goal_error": self.goal_error.clone(), "continuous_progress": self.continuous_progress.clone(),
            "secondary_metric": self.secondary_metric.clone(), "total_turns": self.total_turns,
            "post_goal_survival_s": survival,
        }
