"""Isaac Lab scene and catalog-aligned evaluation for SharpaDexBench-V2."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from operator import index
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

from . import specs as s
from .mechanics import (
    SHARED_COLUMN_INDEX, TASK_COLUMN_INDEX, SharpaV3Mechanics, quat_to_rotmat, rotation_6d,
)
from .ppo_multitask import build_unified_observation

_SLOT_KEYS = ("poly", "planar", "axial", "translate", "lift")
_OBJECT_NAMES = ("Poly", "Planar", "Axial", "Translate", "Lift")
_OUTCOME = {name: i for i, name in enumerate(s.OUTCOME_COLUMNS)}
_PHYS_GEOM = (
    ("shape_id", "sym_group_id", "lx_m", "ly_m", "lz_m"),
    ("rod_type", "length_m", "shaft_radius_m", "end_radius_m", "signed_com_frac"),
    ("roller_type", "outer_radius_m", "core_radius_m", "length_m", "signed_com_frac"),
    ("shape_id", "lx_m", "ly_m", "lz_m"),
    ("shape_id", "sym_group_id", "lx_m", "ly_m", "lz_m"),
)
_NOMINAL_ANCHORS = (
    s.PALM_CENTER_OFFSET_PALM, s.PLANAR_ROD_ANCHOR_PALM, s.AXIAL_ROLLER_ANCHOR_PALM,
    s.PALM_CENTER_OFFSET_PALM, s.PALM_CENTER_OFFSET_PALM,
)


def _contact_group(name):
    if name in ("right_hand_C_MC", "right_pinky_MC"):
        return len(s.FINGERS)
    return next((i for i, finger in enumerate(s.FINGERS) if name.startswith(f"right_{finger}_")), None)


def _task_array(tasks):
    rows = np.asarray(tasks, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != s.RAW_TASK_COLS or not len(rows):
        raise ValueError(f"Expected a nonempty (N, {s.RAW_TASK_COLS}) task matrix")
    if not np.isfinite(rows).all():
        raise ValueError("Task rows must be finite")
    for name, count in (("task_id", s.NUM_TASKS), ("asset_id", s.ASSETS_PER_TASK), ("tier_id", len(s.TIER_NAMES))):
        if not np.isin(rows[:, SHARED_COLUMN_INDEX[name]], np.arange(count)).all():
            raise ValueError(f"Unknown {name} in task rows")
    return rows


def _slot_matrix(signature):
    if isinstance(signature, dict):
        for keys in (_SLOT_KEYS, s.TASK_NAMES, tuple(range(s.NUM_TASKS))):
            if all(key in signature for key in keys):
                return np.column_stack([signature[key] for key in keys])
        raise ValueError("Environment slot signature is missing a task family")
    slots = np.asarray(signature)
    if slots.ndim != 2 or slots.shape[1] != s.NUM_TASKS:
        raise ValueError("Expected one asset ID per slot and family")
    return slots


def _evaluation_assignments(tasks, signature):
    """Schedule each catalog row exactly once on a slot with the correct collider."""
    slots = _slot_matrix(signature)
    groups = {}
    columns = [SHARED_COLUMN_INDEX[name] for name in ("task_id", "asset_id")]
    for idx, pair in enumerate(tasks[:, columns].astype(np.int64)):
        groups.setdefault(tuple(pair), deque()).append(idx)
    candidates = {(t, a): np.flatnonzero(slots[:, t] == a) for t, a in groups}
    for (task, asset), matches in candidates.items():
        if not len(matches):
            raise ValueError(f"No environment slot for {s.TASK_NAMES[task]} asset {asset}")
    priority = sorted(groups, key=lambda pair: len(candidates[pair]))
    remaining = len(tasks)
    while remaining:
        assigned = np.full(len(slots), -1, dtype=np.int64)
        for pair in priority:
            queue = groups[pair]
            matches = candidates[pair]
            free = matches[assigned[matches] < 0]
            count = min(len(free), len(queue))
            assigned[free[:count]] = [queue.popleft() for _ in range(count)]
            remaining -= count
        yield assigned


@lru_cache(maxsize=1)
def _isaac_env_classes():
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sensors.contact_sensor.contact_sensor import SimulationManager
    from isaaclab.sensors.sensor_base import SensorBase
    from isaaclab.utils import configclass
    from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul
    from pxr import PhysxSchema

    from .assets_and_grasps import asset_usd_filename, load_initial_grasps_v2
    from .catalog import env_slot_signature_v3
    from .symmetry import rod_eccentric_com_and_inertia, tilt_palm_quat_torch

    class VectorMultiObjectContactSensor(ContactSensor):
        def _initialize_impl(self):
            SensorBase._initialize_impl(self)
            self._physics_sim_view = SimulationManager.get_physics_sim_view()
            parent, leaf = self.cfg.prim_path.rsplit("/", 1)
            template = str(self._parent_prims[0].GetPath())
            self._names = [
                prim.GetName() for prim in sim_utils.find_matching_prims(f"{template}/{leaf}")
                if prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
                and _contact_group(prim.GetName()) is not None
            ]
            self._num_bodies = len(self._names)
            patterns = [f"{parent}/{name}".replace(".*", "*") for name in self._names]
            filters = [path.replace(".*", "*") for path in self.cfg.filter_prim_paths_expr]
            self._body_physx_view = self._physics_sim_view.create_rigid_body_view(patterns)
            self._contact_physx_view = self._physics_sim_view.create_rigid_contact_view(
                patterns, filter_patterns=[filters for _ in patterns],
                max_contact_data_count=self.cfg.max_contact_data_count_per_prim * len(patterns) * self._num_envs,
            )
            if self._contact_physx_view.filter_count != s.NUM_TASKS:
                raise RuntimeError(f"PhysX contact view did not resolve all {s.NUM_TASKS} object filters")
            by_path = {path: i for i, path in enumerate(self._body_physx_view.prim_paths)}
            parents = sorted(self._parent_prims, key=lambda prim: int(str(prim.GetPath()).split("/")[-2][4:]))
            self._env_order = torch.tensor([
                [by_path[f"{prim.GetPath()}/{name}"] for name in self._names] for prim in parents
            ], device=self._device)
            dims = (self._num_envs, self._num_bodies)
            self._data.net_forces_w = torch.zeros((*dims, 3), device=self._device)
            self._data.net_forces_w_history = self._data.net_forces_w.unsqueeze(1)
            self._data.force_matrix_w = torch.zeros((*dims, len(filters), 3), device=self._device)
            self._data.force_matrix_w_history = self._data.force_matrix_w.unsqueeze(1)

        @property
        def body_names(self):
            return self._names

        def _update_buffers_impl(self, env_ids):
            ids = slice(None) if len(env_ids) == self._num_envs else env_ids
            order = self._env_order[ids]
            view = self.contact_physx_view
            # The filtered matrix excludes hand self-collisions.
            self._data.force_matrix_w[ids] = view.get_contact_force_matrix(dt=self._sim_physics_dt)[order]
            self._data.net_forces_w[ids] = self._data.force_matrix_w[ids].sum(dim=-2)

    @configclass
    class DexBenchV3Cfg(DirectRLEnvCfg):
        decimation = s.DECIMATION
        episode_length_s = s.EPISODE_SECONDS
        observation_space = s.OBS_DIM
        action_space = s.ACTION_DIM
        state_space = 0

    class SharpaDexBenchV3Env(DirectRLEnv):
        def __init__(self, cfg, asset_dir, grasp_path, *, translate_xy_tol_m=s.TRANSLATE_XY_TOL_M):
            self.asset_dir = Path(asset_dir).resolve()
            self.env_slot_signature = env_slot_signature_v3(cfg.scene.num_envs)
            self._signature = _slot_matrix(self.env_slot_signature)
            bank = load_initial_grasps_v2(grasp_path)
            super().__init__(cfg)
            opts = {"device": self.device, "dtype": torch.float32}
            self.grasps = {
                key: torch.as_tensor(bank[key], **opts)
                for key in ("q_hand", "q_target", "obj_pos_palm", "obj_quat_palm")
            }
            self.mechanics = SharpaV3Mechanics(
                self.num_envs, self.device, translate_xy_tol_m=translate_xy_tol_m,
            )
            self.jmap = torch.tensor([self.robot.joint_names.index(name) for name in s.JOINTS], device=self.device)
            self.tip_ids = [self.robot.body_names.index(f"right_{finger}_fingertip") for finger in s.FINGERS]
            self.q_lo, self.q_hi = self.robot.data.joint_pos_limits[0, self.jmap].unbind(-1)
            self.q_span = (self.q_hi - self.q_lo).clamp_min(1e-6)

            groups = [_contact_group(name) for name in self.vector_contact.body_names]
            if set(groups) != set(range(len(s.FINGERS) + 1)):
                raise RuntimeError("PhysX contact view is missing a finger or the palm")
            self._contact_groups = one_hot(torch.tensor(groups, device=self.device), len(s.FINGERS) + 1).float()
            self._all_ids = torch.arange(self.num_envs, device=self.device)
            self._rng = np.random.default_rng(cfg.seed)
            views = [obj.root_physx_view for obj in self.objects]
            self._mass = [view.get_masses().cpu().clone() for view in views]
            self._inertia = [view.get_inertias().cpu().clone() for view in views]
            self._com = [view.get_coms().cpu().clone() for view in views]
            self._materials = [view.get_material_properties().cpu().clone() for view in views]
            self._nominal_mass = [mass.clone() for mass in self._mass]
            self._nominal_inertia = [inertia.clone() for inertia in self._inertia]
            self._mount_pos = torch.tensor(s.PALM_UP_POS, **opts)
            self._unmounted = quat_conjugate(torch.tensor(s.PALM_UP_QUAT, **opts))
            self._identity = torch.tensor((1.0, 0.0, 0.0, 0.0), **opts)
            self._gravity = torch.tensor((0.0, 0.0, -1.0), **opts)
            self._anchors = torch.tensor(_NOMINAL_ANCHORS, **opts)
            self._park_z = tuple(-2.5 - 0.4 * task for task in range(s.NUM_TASKS))
            self._gravity_forces = torch.zeros((s.NUM_TASKS, self.num_envs, 3), **opts)
            self._assigned_tasks = np.full(self.num_envs, -1, dtype=np.int64)
            self._gravity_ids = [self._all_ids[:0] for _ in range(s.NUM_TASKS)]

            self.wrist_pos = torch.zeros((self.num_envs, 3), **opts)
            self.wrist_quat = self._identity.repeat(self.num_envs, 1)
            self.palm_quat = self.wrist_quat.clone()
            self.ref_q = torch.zeros((self.num_envs, s.ACTION_DIM), **opts)
            self.targets = torch.zeros_like(self.ref_q)
            self.action = torch.zeros_like(self.ref_q)
            self.contact_forces = torch.zeros((self.num_envs, len(s.FINGERS) + 1), **opts)
            start, end = s.OBS_SLICES["priv_phys_and_geom"]
            self.priv = torch.zeros((self.num_envs, end - start), **opts)
            self.task_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.pool_ids = torch.full_like(self.task_id, -1)
            self.enabled = torch.zeros_like(self.task_id, dtype=torch.bool)
            self.episodes = []
            self._plr_td_sum = torch.zeros(self.num_envs, **opts)
            self._plr_td_count = torch.zeros_like(self._plr_td_sum)
            self.step_pool_ids = None
            self._tasks = self._fixed_ids = self.sampler = self.router = None
            self._evaluation = False
            self._evaluation_grasp_ids = None

        def _setup_scene(self):
            env_path = self.scene.env_regex_ns
            hand_path = f"{env_path}/Hand"
            object_paths = [f"{env_path}/{name}" for name in _OBJECT_NAMES]
            self.robot = Articulation(ArticulationCfg(
                prim_path=hand_path,
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(s.HAND_USD), activate_contact_sensors=True,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        fix_root_link=True, enabled_self_collisions=True,
                        solver_position_iteration_count=8, solver_velocity_iteration_count=0,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(pos=s.PALM_UP_POS, rot=s.PALM_UP_QUAT),
                actuators={"hand": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},
            ))
            self.scene.articulations["hand"] = self.robot
            order = np.array([int(path.rsplit("_", 1)[1]) for path in sim_utils.find_matching_prim_paths(env_path)])
            self.objects = []
            for task, path in enumerate(object_paths):
                asset_ids = self._signature[order, task]
                period = s.ASSETS_PER_TASK
                if np.array_equal(np.resize(asset_ids[:period], len(asset_ids)), asset_ids):
                    asset_ids = asset_ids[:period]
                spawn = sim_utils.MultiAssetSpawnerCfg(
                    assets_cfg=[
                        sim_utils.UsdFileCfg(usd_path=str(self.asset_dir / asset_usd_filename(task, int(asset))))
                        for asset in asset_ids
                    ],
                    random_choice=False,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        rigid_body_enabled=True, disable_gravity=True, kinematic_enabled=False,
                        max_depenetration_velocity=1.0, solver_position_iteration_count=8,
                        linear_damping=0.0, angular_damping=0.0,
                    ),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.001, rest_offset=0.0),
                )
                obj = RigidObject(RigidObjectCfg(
                    prim_path=path, spawn=spawn,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -2.5 - 0.4 * task)),
                ))
                self.objects.append(obj)
                self.scene.rigid_objects[_SLOT_KEYS[task]] = obj

            self.vector_contact = VectorMultiObjectContactSensor(ContactSensorCfg(
                prim_path=f"{hand_path}/right_.*", filter_prim_paths_expr=object_paths, update_period=0.0,
                max_contact_data_count_per_prim=0,
            ))
            self.scene.sensors["hand_objects"] = self.vector_contact
            self.scene.filter_collisions()

        def assign(self, tasks, *, sampler=None, router=None, fixed_ids=None, evaluation=False,
                   evaluation_grasp_ids=None):
            rows = _task_array(tasks)
            if (fixed_ids is None) == (router is None):
                raise ValueError("Provide fixed_ids or a budget router")
            if router is not None and sampler is None:
                raise ValueError("A budget router needs a sampler")
            if fixed_ids is not None:
                fixed_ids = np.asarray(fixed_ids, dtype=np.int64).copy()
                if fixed_ids.shape != (self.num_envs,):
                    raise ValueError("fixed_ids must have one entry per environment")
                self._check_assignment(np.arange(self.num_envs), fixed_ids, rows)
            if evaluation_grasp_ids is not None:
                evaluation_grasp_ids = np.asarray(evaluation_grasp_ids)
                if not evaluation or evaluation_grasp_ids.shape != (self.num_envs,) or not np.isin(
                    evaluation_grasp_ids, np.arange(s.GRASP_VARIANTS),
                ).all():
                    raise ValueError("Expected one grasp bank index per evaluation slot")
                evaluation_grasp_ids = evaluation_grasp_ids.astype(np.int64, copy=True)
            self._tasks, self._fixed_ids = rows, fixed_ids
            self.sampler, self.router = sampler, router
            self._evaluation, self._evaluation_grasp_ids = evaluation, evaluation_grasp_ids
            self.episodes.clear()

        def _check_assignment(self, slots, ids, rows):
            if (ids < -1).any() or (ids >= len(rows)).any():
                raise ValueError("Task assignment has an out-of-range row index")
            active = ids >= 0
            selected = rows[ids[active]]
            task = selected[:, SHARED_COLUMN_INDEX["task_id"]].astype(np.int64)
            asset = selected[:, SHARED_COLUMN_INDEX["asset_id"]].astype(np.int64)
            if np.any(self._signature[slots[active], task] != asset):
                raise ValueError("Task assignment does not match the environment collider")

        def _randomize_physics(self, task, slots, rows):
            view = self.objects[task].root_physx_view
            ids = torch.as_tensor(slots, dtype=torch.int64)
            col = TASK_COLUMN_INDEX[task]
            mu = torch.from_numpy(rows[:, col["friction_mu"]])
            mass = torch.from_numpy(rows[:, col["mass_kg"]])
            self._materials[task][ids, :, :2] = mu[:, None, None]
            self._mass[task][ids, 0] = mass
            self._inertia[task][ids] = self._nominal_inertia[task][ids] * (mass[:, None] / self._nominal_mass[task][ids])
            com_xyz = self._com[task][ids, :3]

            if task in (s.TASK_PLANAR_SPIN, s.TASK_AXIAL_ROLL):
                radius = "shaft_radius_m" if task == s.TASK_PLANAR_SPIN else "outer_radius_m"
                com, diagonal = rod_eccentric_com_and_inertia(
                    rows[:, col["length_m"]], rows[:, col[radius]], mass.numpy(), rows[:, col["signed_com_frac"]],
                )
                com_xyz.zero_()
                com_xyz[:, 0] = torch.as_tensor(com, dtype=com_xyz.dtype)
                self._com[task][ids] = 0
                self._com[task][ids, :3] = com_xyz
                self._com[task][ids, 6] = 1.0  # PhysX CoM quaternion is xyzw.
                self._inertia[task][ids] = torch.diag_embed(
                    torch.as_tensor(diagonal, dtype=self._inertia[task].dtype)
                ).flatten(1)
                view.set_coms(self._com[task], ids)

            view.set_masses(self._mass[task], ids)
            view.set_inertias(self._inertia[task], ids)
            view.set_material_properties(self._materials[task], ids)
            return com_xyz.to(self.device)

        def _target_bounds(self, ref_q):
            half = 0.5 * s.TARGET_BOX_FRAC * self.q_span
            return torch.maximum(ref_q - half, self.q_lo), torch.minimum(ref_q + half, self.q_hi)

        def _reset_idx(self, env_ids, *, defer_plr_reset=False):
            if self._tasks is None:
                raise RuntimeError("Assign tasks before resetting SharpaDexBench-V2")
            super()._reset_idx(env_ids)
            if not defer_plr_reset:
                self._plr_td_sum[env_ids] = 0
                self._plr_td_count[env_ids] = 0
            slots = env_ids.cpu().numpy()
            if self.router is None:
                row_ids = self._fixed_ids[slots]
            else:
                row_ids = np.asarray(self.router.assign_env_tasks(slots, self.sampler), dtype=np.int64)
                self._check_assignment(slots, row_ids, self._tasks)
            enabled = row_ids >= 0
            rows = self._tasks[row_ids.clip(min=0)].copy()
            rows[~enabled] = 0
            rows[~enabled, SHARED_COLUMN_INDEX["task_id"]] = -1
            tasks = rows[:, SHARED_COLUMN_INDEX["task_id"]].astype(np.int64)
            row_tensor = torch.as_tensor(rows, device=self.device)
            self.task_id[env_ids] = torch.as_tensor(tasks.clip(min=0), device=self.device)
            self.pool_ids[env_ids] = torch.as_tensor(row_ids, device=self.device)
            self.enabled[env_ids] = torch.as_tensor(enabled, device=self.device)
            self._assigned_tasks[slots] = tasks
            self._gravity_ids = [
                torch.as_tensor(np.flatnonzero(self._assigned_tasks == task), device=self.device)
                for task in range(s.NUM_TASKS)
            ]

            origins = self.scene.env_origins[env_ids]
            wrist_pos = origins + self._mount_pos
            wrist_quat = tilt_palm_quat_torch(
                row_tensor[:, SHARED_COLUMN_INDEX["pitch_rad"]], row_tensor[:, SHARED_COLUMN_INDEX["roll_rad"]],
            )
            # Bank poses use the nominal upright palm basis. Remove the
            # fixed URDF-to-palm rotation before applying the wrist tilt.
            palm_quat = quat_mul(wrist_quat, self._unmounted.expand_as(wrist_quat))
            self.wrist_pos[env_ids], self.wrist_quat[env_ids] = wrist_pos, wrist_quat
            self.palm_quat[env_ids] = palm_quat

            joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
            q = joint_pos[:, self.jmap].clone()
            target = q.clone()
            pos_palm = origins.new_zeros((len(slots), 3))
            quat_palm = self._identity.repeat(len(slots), 1)
            self.priv[env_ids] = 0
            self._gravity_forces[:, env_ids] = 0
            for task, obj in enumerate(self.objects):
                active = np.flatnonzero(tasks == task)
                at = torch.as_tensor(active, device=self.device)
                ids = env_ids[at]
                if len(active):
                    asset = row_tensor[at, SHARED_COLUMN_INDEX["asset_id"]].long()
                    if self._evaluation_grasp_ids is not None:
                        grasp_ids = self._evaluation_grasp_ids[slots[active]]
                    elif self._evaluation:
                        grasp_ids = np.zeros(len(active), dtype=np.int64)
                    else:
                        grasp_ids = self._rng.integers(s.GRASP_VARIANTS, size=len(active))
                    grasp = torch.as_tensor(grasp_ids, device=self.device)
                    index_bank = (task, asset, grasp)
                    q[at] = self.grasps["q_hand"][index_bank]
                    target[at] = self.grasps["q_target"][index_bank]
                    pos_palm[at] = self.grasps["obj_pos_palm"][index_bank]
                    quat_palm[at] = torch.nn.functional.normalize(self.grasps["obj_quat_palm"][index_bank], dim=-1)
                    col = TASK_COLUMN_INDEX[task]
                    if task == s.TASK_INHAND_TRANSLATE:
                        pos_palm[at, :2] += row_tensor[at][:, [col["init_dx_m"], col["init_dy_m"]]]
                    if task in (s.TASK_POLY_REORIENT, s.TASK_FINGERTIP_LIFT):
                        # The catalog measures each goal offset from identity.
                        # Anchor it to this grasp to preserve the initial difficulty.
                        goal_cols = [col[f"goal_q{axis}"] for axis in "wxyz"]
                        goal = row_tensor[at[:, None], goal_cols]
                        row_tensor[at[:, None], goal_cols] = quat_mul(quat_palm[at], goal)
                    com = self._randomize_physics(task, slots[active], rows[active])
                    mass = row_tensor[at, col["mass_kg"]]
                    self._gravity_forces[task, ids, 2] = -s.GRAVITY * mass
                    self.priv[ids, 0] = 10.0 * mass
                    self.priv[ids, 1] = row_tensor[at, col["friction_mu"]]
                    self.priv[ids, 2:5] = 100.0 * com
                    self.priv[ids, 5] = asset / (s.ASSETS_PER_TASK - 1)
                    for i, name in enumerate(_PHYS_GEOM[task], start=6):
                        self.priv[ids, i] = row_tensor[at, col[name]] * (100.0 if name.endswith("_m") else 1.0)

                parked = origins.clone()
                parked[:, 2] = self._park_z[task]
                quat = self._identity.repeat(len(slots), 1)
                parked[at] = wrist_pos[at] + quat_apply(palm_quat[at], pos_palm[at])
                quat[at] = quat_mul(palm_quat[at], quat_palm[at])
                obj.write_root_pose_to_sim(torch.cat((parked, quat), dim=-1), env_ids)
                obj.write_root_velocity_to_sim(origins.new_zeros((len(slots), 6)), env_ids)

            q = q.clamp(self.q_lo, self.q_hi)
            joint_pos[:, self.jmap] = q
            self.ref_q[env_ids] = q
            self.targets[env_ids] = target.clamp(*self._target_bounds(q))
            self.action[env_ids] = 0
            self.contact_forces[env_ids] = 0
            self.robot.write_root_pose_to_sim(torch.cat((wrist_pos, wrist_quat), dim=-1), env_ids)
            self.robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
            self.robot.set_joint_position_target(self.targets[env_ids], joint_ids=self.jmap, env_ids=env_ids)
            self.mechanics.reset_idx(env_ids, row_tensor, pos_palm, quat_palm)

        def _pre_physics_step(self, action):
            self.action.copy_(action.to(self.device).clamp(-1.0, 1.0))
            self.action.mul_(self.enabled[:, None])
            self.targets.copy_((self.targets + s.ACTION_SCALE * self.action).clamp(*self._target_bounds(self.ref_q)))

        def _apply_action(self):
            self.robot.set_joint_position_target(self.targets, joint_ids=self.jmap)

        def _object_frame(self):
            # RigidObject.root_state_w reports link pose and COM velocity.
            states = torch.stack([obj.data.root_state_w for obj in self.objects], dim=1)
            return states[self._all_ids, self.task_id].split((3, 4, 3, 3), dim=-1)

        def _palm_frame(self, object_frame):
            pos_w, quat_w, vel_w, omega_w = object_frame
            q = self.palm_quat
            return (
                quat_apply_inverse(q, pos_w - self.wrist_pos),
                quat_mul(quat_conjugate(q), quat_w),
                quat_apply_inverse(q, vel_w),
                quat_apply_inverse(q, omega_w),
            )

        def _get_observations(self):
            frame = self._object_frame()
            pos, quat, vel, omega = self._palm_frame(frame)
            tips_w = self.robot.root_physx_view.get_link_transforms()[:, self.tip_ids, :3]
            tip_delta = tips_w - frame[0][:, None]
            tips = quat_apply_inverse(self.palm_quat[:, None].expand(-1, len(s.FINGERS), -1), tip_delta)
            fingers, palm = self.contact_forces[:, :-1], self.contact_forces[:, -1:]
            q = self.robot.data.joint_pos[:, self.jmap]
            qd = self.robot.data.joint_vel[:, self.jmap]
            policy = build_unified_observation(
                q_norm=2 * (q - self.q_lo) / self.q_span - 1,
                qd_scaled=0.1 * qd,
                target_norm=2 * (self.targets - self.q_lo) / self.q_span - 1,
                prev_action=self.action,
                fingertip_rel_obj=10 * tips,
                finger_contact_bin=(fingers > s.CONTACT_FORCE_THRESHOLD_N).float(),
                finger_contact_force=fingers,
                palm_contact=torch.cat((palm > s.CONTACT_FORCE_THRESHOLD_N, palm), dim=-1),
                gravity_palm=quat_apply_inverse(self.palm_quat, self._gravity.expand_as(pos)),
                time_frac=self.episode_length_buf / s.EPISODE_STEPS,
                task_onehot=one_hot(self.task_id, s.NUM_TASKS).float(),
                obj_pos_rel_anchor=10 * (pos - self._anchors[self.task_id]),
                obj_rot6d_palm=rotation_6d(quat_to_rotmat(quat)),
                obj_linvel_palm=0.5 * vel,
                obj_angvel_palm=0.2 * omega,
                goal_and_progress=self.mechanics.goal_and_progress,
                priv_phys_and_geom=self.priv,
            )
            return {"policy": torch.where(self.enabled[:, None], policy, 0.0)}

        def _advance_physics_substep(self):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            # GPU PhysX retains the spawn-time gravity flag. Apply world
            # gravity at the COM of active bodies so parked bodies stay still.
            for obj, forces, ids in zip(self.objects, self._gravity_forces, self._gravity_ids):
                if ids.numel():
                    obj.root_physx_view.apply_forces_and_torques_at_position(
                        force_data=forces, torque_data=None, position_data=None, indices=ids, is_global=True,
                    )
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)
            force_matrix = self.vector_contact.data.force_matrix_w
            active_forces = force_matrix[self._all_ids, :, self.task_id].norm(dim=-1) @ self._contact_groups
            torch.maximum(self.contact_forces, active_forces * self.enabled[:, None], out=self.contact_forces)

        def _control_step(self, action):
            """Advance physics and score the live state before any episode reset."""
            self._pre_physics_step(action)
            self.contact_forces.zero_()
            render = self.sim.has_gui() or self.sim.has_rtx_sensors()
            for _ in range(self.cfg.decimation):
                self._advance_physics_substep()
                if render and self._sim_step_counter % self.cfg.sim.render_interval == 0:
                    self.sim.render()

            self.episode_length_buf += 1
            self.common_step_counter += 1
            return self.mechanics.step(
                *self._palm_frame(self._object_frame()), self.contact_forces[:, :-1], self.contact_forces[:, -1],
                self.action, self.episode_length_buf,
            )

        def step(self, action):
            if self.step_pool_ids is not None:
                self.step_pool_ids.append(self.pool_ids.clone())
            result = self._control_step(action)
            self.reward_buf = result["reward"]
            self.reset_terminated[:] = result["terminated"]
            self.reset_time_outs[:] = result["truncated"]
            self.reset_buf = self.reset_terminated | self.reset_time_outs
            self.extras.update(timeout_obs=None, contact_forces=self.contact_forces.clone(),
                               episode_outcomes=None, episode_env_ids=None)
            done_ids = self.reset_buf.nonzero().flatten()
            if done_ids.numel():
                outcomes = result["outcome"][done_ids]
                pool_ids = self.pool_ids[done_ids]
                self.episodes.append((done_ids, pool_ids, outcomes, self.common_step_counter))
                self.extras.update(episode_outcomes=(pool_ids, outcomes), episode_env_ids=done_ids)
                timeout_ids = self.reset_time_outs.nonzero().flatten()
                if timeout_ids.numel() and not self._evaluation:
                    self.extras["timeout_obs"] = (
                        timeout_ids, self._get_observations()["policy"][timeout_ids], self.task_id[timeout_ids],
                    )
                if self._evaluation:
                    self._fixed_ids[done_ids.cpu().numpy()] = -1
                self._reset_idx(done_ids, defer_plr_reset=True)
                self.scene.write_data_to_sim()
                self.sim.forward()
            self.obs_buf = self._get_observations()
            return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    return SharpaDexBenchV3Env, DexBenchV3Cfg


def __getattr__(name):
    if name in ("SharpaDexBenchV3Env", "DexBenchV3Cfg"):
        return _isaac_env_classes()[name == "DexBenchV3Cfg"]
    raise AttributeError(name)


def make_dexbench_v3_env(
    num_envs=120,
    *,
    device="cuda:0",
    seed=0,
    asset_dir=Path("assets_v3"),
    grasp_path=None,
    translate_xy_tol_m=s.TRANSLATE_XY_TOL_M,
):
    """Create an environment after launching Isaac Lab."""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveSceneCfg

    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    asset_dir = Path(asset_dir)
    grasp_path = asset_dir / "initial_grasps_v2.npz" if grasp_path is None else Path(grasp_path)
    env_class, cfg_class = _isaac_env_classes()
    cfg = cfg_class(
        seed=seed,
        sim=sim_utils.SimulationCfg(
            device=device, dt=s.SIM_DT, render_interval=s.DECIMATION, gravity=(0.0, 0.0, -s.GRAVITY),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, friction_combine_mode="multiply", restitution=0.0,
            ),
            physx=sim_utils.PhysxCfg(gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**21),
        ),
        scene=InteractiveSceneCfg(num_envs=num_envs, env_spacing=0.65, replicate_physics=False),
    )
    return env_class(cfg, asset_dir, grasp_path, translate_xy_tol_m=translate_xy_tol_m)


@torch.no_grad()
def _evaluate_outcomes(env, tasks, controller, *, grasp_id=0):
    result = np.empty((len(tasks), len(s.OUTCOME_COLUMNS)), dtype=np.float32)
    finite = torch.ones((), dtype=torch.bool, device=env.device)
    peak = torch.zeros(s.NUM_TASKS, device=env.device)
    saved_assignment = (env._tasks, env._fixed_ids, env.sampler, env.router, env._evaluation, env._evaluation_grasp_ids)
    saved_episodes = env.episodes.copy()
    grasp_by_slot = np.full(env.num_envs, grasp_id, dtype=np.int64)
    try:
        for assigned in _evaluation_assignments(tasks, env.env_slot_signature):
            pending = int((assigned >= 0).sum())
            env.assign(tasks, fixed_ids=assigned, evaluation=True, evaluation_grasp_ids=grasp_by_slot)
            obs = env.reset()[0]["policy"]
            for _ in range(env.max_episode_length):
                task_id = env.task_id.clone()
                obs_dict, _, _, _, extras = env.step(controller(obs))
                forces = extras["contact_forces"]
                finite &= torch.isfinite(forces).all()
                peak.scatter_reduce_(0, task_id, forces.nan_to_num().amax(dim=1), reduce="amax")
                completed = extras["episode_outcomes"]
                if completed is not None:
                    ids, outcomes = completed
                    result[ids.cpu().numpy()] = outcomes.cpu().numpy()
                    pending -= len(ids)
                    if not pending:
                        break
                obs = obs_dict["policy"]
            if pending:
                raise RuntimeError(f"{pending} evaluation episodes have no recorded outcome")
    finally:
        (env._tasks, env._fixed_ids, env.sampler, env.router, env._evaluation, env._evaluation_grasp_ids) = saved_assignment
        env.episodes[:] = saved_episodes
    return result, bool(finite), peak.cpu().numpy()


def _outcome_metrics(outcomes):
    wins = outcomes[..., _OUTCOME["win"]]
    failure = outcomes[..., _OUTCOME["failure_code"]]
    return {
        "episodes": wins.size,
        "wins": int(wins.sum()),
        "win_rate": float(wins.mean()),
        "mean_goal_error": float(outcomes[..., _OUTCOME["goal_error"]].mean()),
        "mean_progress": float(outcomes[..., _OUTCOME["continuous_progress"]].mean()),
        "mean_secondary": float(outcomes[..., _OUTCOME["secondary_metric"]].mean()),
        "mean_post_goal_survival_s": float(outcomes[..., _OUTCOME["post_goal_survival_s"]].mean()),
        "failure_counts": {
            label: int((failure == code).sum()) for code, label in s.FAILURE_CODES.items() if code != 0
        },
    }


def _evaluation_metrics(tasks, outcomes, finite, peak):
    task_ids = tasks[:, SHARED_COLUMN_INDEX["task_id"]].astype(np.int64)
    tier_ids = tasks[:, SHARED_COLUMN_INDEX["tier_id"]].astype(np.int64)
    skills = np.unique(task_ids)
    tiers = np.unique(tier_ids)
    per_task = {s.TASK_NAMES[t]: _outcome_metrics(outcomes[task_ids == t]) for t in skills}
    per_tier = {s.TIER_NAMES[t]: _outcome_metrics(outcomes[tier_ids == t]) for t in tiers}
    per_task_tier = {}
    for task in skills:
        combinations = {}
        for tier in tiers:
            mask = (task_ids == task) & (tier_ids == tier)
            if mask.any():
                combinations[s.TIER_NAMES[tier]] = _outcome_metrics(outcomes[mask])
        per_task_tier[s.TASK_NAMES[task]] = combinations
    return {
        "macro_win_rate": float(np.mean([row["win_rate"] for row in per_task.values()])),
        "per_task": per_task,
        "per_tier": per_tier,
        "per_task_tier": per_task_tier,
        "contact_forces_finite": finite,
        "contact_force_peak_by_task": dict(zip(s.TASK_NAMES, peak.tolist())),
    }


def evaluate_multitask_v3(env, ppo, tasks):
    """Measure task and tier success with deterministic bank grasp 0."""
    rows = _task_array(tasks)
    return _evaluation_metrics(rows, *_evaluate_outcomes(env, rows, ppo.act))


def evaluate_multitask_paired_v2(env, ppo, holdout_tasks, grasp_ids=(0, 2, 4, 6)):
    """Return metrics and float32 outcomes in original catalog and grasp order."""
    rows = _task_array(holdout_tasks)
    if not np.all(rows[:, SHARED_COLUMN_INDEX["tier_id"]] == s.TIER_HARD):
        raise ValueError("Paired holdout rows must all be hard-tier")
    grasp_ids = tuple(map(index, grasp_ids))
    if not grasp_ids or len(set(grasp_ids)) != len(grasp_ids) or any(not 0 <= g < s.GRASP_VARIANTS for g in grasp_ids):
        raise ValueError("Expected distinct grasp bank indices in [0, 7]")

    passes = [_evaluate_outcomes(env, rows, ppo.act, grasp_id=grasp) for grasp in grasp_ids]
    values, finite, peaks = zip(*passes)
    outcomes = np.stack(values, axis=1)
    metrics = _evaluation_metrics(rows, outcomes, all(finite), np.maximum.reduce(peaks))
    by_asset = {}
    task_ids = rows[:, SHARED_COLUMN_INDEX["task_id"]].astype(np.int64)
    asset_ids = rows[:, SHARED_COLUMN_INDEX["asset_id"]].astype(np.int64)
    for task in np.unique(task_ids):
        matches = task_ids == task
        by_asset[s.TASK_NAMES[task]] = {
            str(asset): _outcome_metrics(outcomes[matches & (asset_ids == asset)])
            for asset in np.unique(asset_ids[matches])
        }
    metrics.update(per_task_asset=by_asset, episodes=len(rows) * len(grasp_ids), grasp_ids=list(grasp_ids),
                   outcome_columns=list(s.PAIRED_OUTCOME_COLUMNS))
    columns = [_OUTCOME[name] for name in s.PAIRED_OUTCOME_COLUMNS]
    return metrics, np.ascontiguousarray(outcomes[..., columns])
