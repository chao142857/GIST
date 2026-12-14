"""Local Factory assets and batched GPU PhysX stepping."""

import math

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensorCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from pxr import Usd, UsdPhysics, UsdShade

from franka_geometry import (
    HOLD_STEPS, TERMINAL_SAFETY, TERMINAL_SUCCESS, TERMINAL_TIMEOUT,
    reward_terms, safety_violation,
)
from franka_protocol_v6 import CONTROL_DECIMATION as DECIMATION, PHYSICS_DT as DT, ROOT, FACTORY


TABLE = ROOT / "assets/local/franka_table.usda"
ARM_VELOCITY_LIMIT = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
HOME = (0.00871, -0.10368, -0.00794, -1.49139, -0.00083, 1.38774, 0.)
POSITION_ITERATIONS = 32
THREADED_POSITION_ITERATIONS = 192
PAD_MATERIAL_PATH = "/World/FrankaPadMaterial"
THREAD_MATERIAL_PATH = "/World/FrankaThreadMaterial"


def rigid_properties(iterations, *, kinematic=False, disable_gravity=False):
    return sim_utils.RigidBodyPropertiesCfg(
        kinematic_enabled=kinematic,
        disable_gravity=disable_gravity,
        max_depenetration_velocity=5.0,
        solver_position_iteration_count=iterations,
        solver_velocity_iteration_count=8,
        enable_gyroscopic_forces=True,
    )


@clone
def spawn_part(path, cfg, translation=None, orientation=None, **kwargs):
    root = sim_utils.spawn_from_usd.__wrapped__(path, cfg, translation, orientation, **kwargs)
    material = UsdShade.Material(root.GetStage().GetPrimAtPath(THREAD_MATERIAL_PATH))
    for prim in list(Usd.PrimRange(root)):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdPhysics.FixedJoint):
            prim.SetActive(False)
    return root


@clone
def spawn_franka(path, cfg, translation=None, orientation=None, **kwargs):
    root = sim_utils.spawn_from_usd.__wrapped__(path, cfg, translation, orientation, **kwargs)
    material = UsdShade.Material(root.GetStage().GetPrimAtPath(PAD_MATERIAL_PATH))
    for side in ("left", "right"):
        pad = root.GetStage().GetPrimAtPath(path + f"/panda_{side}finger/collisions")
        if not pad.HasAPI(UsdPhysics.CollisionAPI) or pad.IsInstanceProxy():
            raise RuntimeError(f"Finger collision prim cannot be bound: {pad.GetPath()}")
        UsdShade.MaterialBindingAPI.Apply(pad).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics",
        )
    return root


def part_config(asset, label, mass, position, fixed, iterations):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + label,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(FACTORY / asset),
            func=spawn_part,
            activate_contact_sensors=not fixed,
            rigid_props=rigid_properties(iterations, kinematic=fixed),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position),
    )


def robot_config(iterations, control):
    ik = control == "relative_ik"
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(FACTORY / "franka_mimic.usd"),
            func=spawn_franka,
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                fix_root_link=True, enabled_self_collisions=False,
                solver_position_iteration_count=iterations, solver_velocity_iteration_count=1,
            ),
            rigid_props=rigid_properties(iterations, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={**{f"panda_joint{i + 1}": q for i, q in enumerate(HOME)},
                       "panda_finger_joint[12]": 0.04},
        ),
        actuators={
            "upper": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"], stiffness=800.0 if ik else 80.0, damping=30.0 if ik else 4.0,
                effort_limit_sim=87.0, velocity_limit_sim=2.175,
            ),
            "lower": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"], stiffness=700.0 if ik else 80.0, damping=30.0 if ik else 4.0,
                effort_limit_sim=12.0, velocity_limit_sim=2.61,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint[12]"], stiffness=7500., damping=173.,
                effort_limit_sim=40.0,
            ),
        },
    )


@configclass
class FactorySceneCfg(InteractiveSceneCfg):
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(usd_path=str(TABLE)),
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1500.),
    )


class FrankaScene:
    def __init__(self, task, count, render=False, position_iterations=None, control="relative_joint",
                 *, slim_assets=None, physx_capacities=None, parts=None):
        self.task = task
        self.count = count
        self.device = "cuda:0"
        self.render = render
        self.control = control
        self.position_iterations = position_iterations or (
            THREADED_POSITION_ITERATIONS if task.yaw_symmetry == 6 else POSITION_ITERATIONS
        )
        capacities = physx_capacities if physx_capacities is not None else {
            "gpu_max_rigid_contact_count": 2**23, "gpu_max_rigid_patch_count": 2**23,
            "gpu_collision_stack_size": 2**31,
        }
        physx = sim_utils.PhysxCfg(
            solver_type=0, max_position_iteration_count=self.position_iterations,
            min_velocity_iteration_count=16, max_velocity_iteration_count=16,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=.0005, friction_correlation_distance=.00025,
            gpu_max_num_partitions=8, **capacities,
        )
        material = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            device=self.device, dt=DT, render_interval=DECIMATION,
            gravity=(0., 0., -9.81), physx=physx, physics_material=material,
        ))
        pad = sim_utils.RigidBodyMaterialCfg(static_friction=2., dynamic_friction=2., friction_combine_mode="max")
        pad.func(PAD_MATERIAL_PATH, pad)
        thread = sim_utils.RigidBodyMaterialCfg(static_friction=.70, dynamic_friction=.55)
        thread.func(THREAD_MATERIAL_PATH, thread)
        # RTX needs USD-visible visual geometry in every tile. Training and fixed
        # holdout evaluation use Fabric clones with the same physics settings.
        # GPU environment IDs isolate adjacent tiles. Keep headless coordinates
        # close to the origin to retain precision on sub-millimetre threads.
        cfg = FactorySceneCfg(num_envs=count, env_spacing=1.8 if render else .02,
                              replicate_physics=True, filter_collisions=True,
                              clone_in_fabric=not render and slim_assets is None)
        cfg.robot = robot_config(self.position_iterations, control)
        for name, configuration in parts.items():
            setattr(cfg, name, configuration)
        if slim_assets is not None:
            for spawn in (cfg.robot.spawn, *(part.spawn for part in parts.values())):
                spawn.usd_path = str(slim_assets / spawn.usd_path.rsplit("/", 1)[-1])
        if not render:
            cfg.light = None
        self.scene = InteractiveScene(cfg)
        if slim_assets is not None and not render:
            stage = self.scene.stage
            if stage.GetPrimAtPath("/World/DomeLight") or any(
                    not stage.GetPrimAtPath(f"/World/envs/env_{idx}/Table") for idx in range(count)):
                raise RuntimeError("Slim USD stage must contain one table per environment and no dome light")
        if render:
            # Keep the sensors separate from the scene clones so that each tile has
            # a visible camera prim and an independent pose.
            for index in range(count):
                sim_utils.create_prim(f"/World/ReplaySensors/slot_{index}", "Xform")
            self.replay_camera = Camera(CameraCfg(
                prim_path="/World/ReplaySensors/slot_.*/Camera",
                update_period=0.0, height=450, width=640, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=22.0, focus_distance=0.55,
                                                clipping_range=(0.015, 4.0)),
            ))
        self.pad_bindings = [
            f"/World/envs/env_0/Robot/panda_{side}finger/collisions" for side in ("left", "right")
        ]
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.pad_sensors = [
            ContactSensorCfg(prim_path=f"/World/envs/env_.*/Robot/panda_{side}finger",
                             update_period=DT * DECIMATION)
            for side in ("left", "right")
        ]
        self.pad_contact_views = [
            self.sim.physics_sim_view.create_rigid_contact_view(sensor.prim_path.replace(".*", "*"))
            for sensor in self.pad_sensors
        ]
        if any(view.sensor_count != count for view in self.pad_contact_views):
            raise RuntimeError("Fabric contact view does not cover both pads in every environment")
        self.arm, _ = self.robot.find_joints([f"panda_joint{n}" for n in range(1, 8)], preserve_order=True)
        self.fingers, _ = self.robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"], preserve_order=True)
        self.tip = self.robot.find_bodies("panda_fingertip_centered")[0][0]
        self.velocity_limit = self.tensor(ARM_VELOCITY_LIMIT)
        self.action = torch.zeros((count, 7 if control == "relative_ik" else 8), device=self.device)
        if control == "relative_ik":
            from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

            self.ik = DifferentialIKController(
                DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
                num_envs=count, device=self.device,
            )
            self.tip_jacobian_idx = self.tip - int(self.robot.is_fixed_base)
        self.previous_action = self.action.clone()
        self.hold = torch.zeros(count, dtype=torch.int32, device=self.device)
        self.elapsed = torch.zeros_like(self.hold)
        self.ids = torch.arange(count, device=self.device)
        self.joint_goal = self.robot.data.default_joint_pos.clone()
        self.grip_goal = self.joint_goal[:, self.fingers].clone()
        self.peak_abs_joint_vel = torch.zeros((count, 7), device=self.device)
        self.maximum_depth = torch.full((count,), -math.inf, device=self.device)

    def tensor(self, data):
        return torch.as_tensor(data, device=self.device, dtype=torch.float32)

    def tip_pose(self):
        return self.robot.data.body_pose_w[:, self.tip, :]

    def local_held(self):
        world = self.held_pose()
        return torch.cat((world[:, :3] - self.scene.env_origins, world[:, 3:]), dim=-1)

    def step(self, action, keep_initial_targets=False, substep_callback=None, keep_joint_mask=None):
        self.previous_action.copy_(self.action)
        self.action.copy_(action)
        if not keep_initial_targets:
            position = self.robot.data.joint_pos[:, self.arm]
            if self.control == "relative_ik":
                tip = self.tip_pose()
                jacobian = self.robot.root_physx_view.get_jacobians()[:, self.tip_jacobian_idx][:, :, self.arm]
                self.ik.set_command(action[:, :6], tip[:, :3], tip[:, 3:])
                arm_goal = self.ik.compute(tip[:, :3], tip[:, 3:], jacobian, position)
            else:
                arm_goal = position + 0.02 * action[:, :7]
            joint_limits = self.robot.data.soft_joint_pos_limits[:, self.arm]
            arm_goal = arm_goal.clamp(joint_limits[..., 0], joint_limits[..., 1])
            binary_target = (0.04 * (action[:, -1:] > 0)).expand(-1, 2)
            if keep_joint_mask is not None:
                arm_goal = torch.where(keep_joint_mask[:, None], self.joint_goal[:, self.arm], arm_goal)
                binary_target = torch.where(keep_joint_mask[:, None], self.grip_goal, binary_target)
            self.joint_goal[:, self.arm] = arm_goal
            self.grip_goal[:] = binary_target
        self.joint_goal[:, self.fingers] = self.grip_goal
        self.robot.set_joint_position_target(self.joint_goal)
        step_peak = torch.zeros_like(self.peak_abs_joint_vel)
        self.scene.write_data_to_sim()
        for substep in range(DECIMATION):
            self.sim.step(render=self.render and substep == DECIMATION - 1)
            if substep_callback is not None:
                substep_callback(substep)
            velocity = self.robot.root_physx_view.get_dof_velocities()[:, self.arm]
            step_peak = torch.maximum(step_peak, velocity.abs())
        self.scene.update(DT * DECIMATION)
        if self.render:
            self.replay_camera.update(DT * DECIMATION)
        self.peak_abs_joint_vel = torch.maximum(self.peak_abs_joint_vel, step_peak)
        safety = safety_violation(self.local_held(), step_peak, self.velocity_limit)
        self._update_helical_progress()
        instantaneous_geom, offset, tilt = self.measure()
        instantaneous = instantaneous_geom & self._helical_verified(offset)
        self.elapsed += 1
        self.hold = torch.where(instantaneous & ~safety, self.hold + 1, 0)
        reason = torch.zeros_like(self.elapsed)
        reason[self.elapsed >= self.task.steps] = TERMINAL_TIMEOUT
        reason[(self.elapsed >= HOLD_STEPS) & (self.hold >= HOLD_STEPS)] = TERMINAL_SUCCESS
        reason[safety] = TERMINAL_SAFETY
        terms = reward_terms(action, self.previous_action, velocity, reason)
        return reason, terms, instantaneous, offset, tilt

    def _update_helical_progress(self):
        return None

    def _helical_verified(self, offset):
        return torch.ones(self.count, dtype=torch.bool, device=self.device)

    def contact_signal(self):
        return torch.stack([
            view.get_net_contact_forces(dt=DT).norm(dim=-1) for view in self.pad_contact_views
        ], dim=-1)
