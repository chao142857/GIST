"""Canonical frozen constants, 60 discrete executed assets (5 families x 12), and tensor contracts for SharpaDexBench-V3."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

SCHEMA_V3 = "sharpa_dexbench_v3"
MASTER_SEED_V3 = 2026120530
PROTOCOL_FROZEN = True  # Frozen after pre-freeze physics, reward, regression, and dual-GPU pilot acceptance (2026-12-05).

# Simulator & Control Timing
SIM_DT = 1.0 / 240.0
DECIMATION = 4
CONTROL_HZ = 60
CONTROL_DT = SIM_DT * DECIMATION  # 1/60 s
EPISODE_SECONDS = 8.0
EPISODE_STEPS = int(round(EPISODE_SECONDS * CONTROL_HZ))  # 480 steps
GRAVITY = 9.81
CONTACT_FORCE_THRESHOLD_N = 0.05
PPO_GAMMA = 0.99

# SharpaWave 22-DoF Hand Constants
SHARPA_ROOT = Path(os.environ.get("SHARPA_ROOT", Path.home() / "code/library/sharpa-urdf-usd-xml"))
HAND_DIR = SHARPA_ROOT / "wave_01/right_sharpa_wave"
HAND_USD = HAND_DIR / "right_sharpa_wave.usda"
HAND_MJCF = HAND_DIR / "right_sharpa_wave.xml"

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = (
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
    "right_middle_MCP_FE",
    "right_middle_MCP_AA",
    "right_middle_PIP",
    "right_middle_DIP",
    "right_ring_MCP_FE",
    "right_ring_MCP_AA",
    "right_ring_PIP",
    "right_ring_DIP",
    "right_pinky_CMC",
    "right_pinky_MCP_FE",
    "right_pinky_MCP_AA",
    "right_pinky_PIP",
    "right_pinky_DIP",
)
ACTION_DIM = 22
ACTION_SCALE = 0.035
TARGET_BOX_FRAC = 0.75

# Nominal Palm-Up Fixed-Wrist Pose (Quaternion w, x, y, z)
# Base +x -> world +z (palm normal up), base +z -> world +x (fingers forward), base +y -> world -y
PALM_UP_POS = (0.0, 0.0, 0.50)
PALM_UP_QUAT = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))

# Shared Environmental Attitude Constraint Across All 5 Families (Pitch & Roll in radians)
MAX_PITCH_RAD = math.radians(22.0)  # [-0.38397, +0.38397] rad
MAX_ROLL_RAD = math.radians(22.0)

# Five Manipulation Families (Sharpa V2)
TASK_POLY_REORIENT = 0
TASK_PLANAR_SPIN = 1
TASK_AXIAL_ROLL = 2
TASK_INHAND_TRANSLATE = 3
TASK_FINGERTIP_LIFT = 4
NUM_TASKS = 5
TASK_NAMES = (
    "poly_reorient",
    "planar_spin",
    "axial_roll",
    "inhand_translate",
    "fingertip_lift",
)
ASSETS_PER_TASK = 12  # 5 * 12 = 60 clean USD rigid-body assets total (zero static fixtures)
GRASP_VARIANTS = 8

# Three-Tier Curriculum Structure (Train: Easy + Bridge + Hard; Sealed Holdout: 100% Hard)
TIER_EASY = 0
TIER_BRIDGE = 1
TIER_HARD = 2
TIER_NAMES = ("easy", "bridge", "hard")
TRAIN_TIER_FRACTIONS = (0.20, 0.35, 0.45)  # 20% Easy, 35% Bridge, 45% Hard

# Split Sizes
TRAIN_POOL_SIZE = 65_536
TRAIN_SPLIT_COUNTS = (13_108, 13_107, 13_107, 13_107, 13_107)
TRAIN_POOL_SIZE_1M = 1_000_000
TRAIN_SPLIT_COUNTS_1M = (200_000, 200_000, 200_000, 200_000, 200_000)
CAL_PER_TASK = 128        # 5 * 128 = 640 calibration tasks (32 Easy + 48 Bridge + 48 Hard per task)
CAL_TIER_COUNTS = (32, 48, 48)
HOLDOUT_PER_TASK = 256    # 5 * 256 = 1,280 sealed Hard holdout tasks

# Public Baseline Curriculum Methods
ORDERED_METHODS = (
    "uniform",
    "plr",
    "tabular_sgs_default",
    "tabular_sgs_sharp",
    "grid_sgs",
    "knn_sgs",
)
GPU_METHODS = frozenset({"knn_sgs"})

# Symmetry Group IDs
SYM_TRIVIAL_1 = 0    # |G| = 1  (No rotational symmetry, covering angle = pi)
SYM_C2_Z_2 = 1       # |G| = 2  (180 deg symmetry about body +Z; covering = pi)
SYM_CUBOID_D2_4 = 2  # |G| = 4  (Unequal cuboid: 180 deg about X, Y, Z; covering = 2*pi/3 = 2.0944 rad)
SYM_TRIPRISM_D3_6 = 3  # |G| = 6  (Equilateral triangular prism; covering = 1.9106 rad)
SYM_HEXPRISM_D6_12 = 4  # |G| = 12 (Regular hexagonal prism; covering = 1.6378 rad)
SYM_CUBE_O_24 = 5    # |G| = 24 (Unmarked cube; covering = 1.0960 rad)


@dataclass(frozen=True)
class PolyAssetSpec:
    asset_id: int
    shape_id: int       # 0: cube, 1: cuboid, 2: tri_prism, 3: hex_prism
    scale_id: int       # 0, 1, 2
    sym_group_id: int
    name: str
    dims_m: tuple[float, float, float]  # exact executed (lx, ly, lz) bounding box
    volume_m3: float


@dataclass(frozen=True)
class PlanarRodAssetSpec:
    asset_id: int
    rod_type: int       # 0: short_baton, 1: long_pen, 2: tapered_rod, 3: dumbbell_rod
    tier_id: int        # 0, 1, 2
    name: str
    length_m: float
    shaft_radius_m: float
    end_radius_m: float  # equals shaft_radius_m for uniform rods; larger for tapered head / dumbbell bulbs
    nominal_mass_kg: float


@dataclass(frozen=True)
class AxialRollerAssetSpec:
    asset_id: int
    roller_type: int    # 0: smooth_cylinder, 1: flanged_spool, 2: ribbed_gear_roller
    tier_id: int        # 0, 1, 2, 3
    name: str
    outer_radius_m: float
    core_radius_m: float
    length_m: float
    nominal_mass_kg: float


@dataclass(frozen=True)
class ManipBlockAssetSpec:
    asset_id: int
    shape_id: int       # 0: rounded_cube, 1: flat_puck, 2: hex_prism, 3: cuboid
    scale_id: int       # 0, 1, 2
    sym_group_id: int
    name: str
    dims_m: tuple[float, float, float]
    volume_m3: float


# -----------------------------------------------------------------------------
# 01: Polyhedral Reorientation (4 shapes x 3 scales = 12 assets)
# -----------------------------------------------------------------------------
_POLY_SCALES = (0.88, 1.00, 1.12)
_POLY_BASE = (
    (0, "poly_cube", SYM_CUBE_O_24, (0.046, 0.046, 0.046), (0.046 ** 3) * 0.94),
    (1, "poly_cuboid", SYM_CUBOID_D2_4, (0.055, 0.040, 0.029), 0.055 * 0.040 * 0.029 * 0.94),
    (2, "poly_triprism", SYM_TRIPRISM_D3_6, (0.050, 0.0433, 0.048), (math.sqrt(3.0) / 4.0) * (0.050 ** 2) * 0.048),
    (3, "poly_hexprism", SYM_HEXPRISM_D6_12, (0.0508, 0.044, 0.050), (2.0 * math.sqrt(3.0) * (0.022 ** 2)) * 0.050),
)
POLY_ASSETS: tuple[PolyAssetSpec, ...] = tuple(
    PolyAssetSpec(
        asset_id=3 * sh_id + sc_id,
        shape_id=sh_id,
        scale_id=sc_id,
        sym_group_id=sym_id,
        name=f"{sh_name}_s{int(round(sc * 100))}",
        dims_m=(round(bx * sc, 5), round(by * sc, 5), round(bz * sc, 5)),
        volume_m3=bvol * (sc ** 3),
    )
    for sh_id, sh_name, sym_id, (bx, by, bz), bvol in _POLY_BASE
    for sc_id, sc in enumerate(_POLY_SCALES)
)
POLY_GOAL_TOL_RAD = 0.16
POLY_MAX_ANGVEL_RADS = 1.50
POLY_HOLD_STEPS = 30  # 0.50 s

# -----------------------------------------------------------------------------
# 02: Planar Spinning (4 rod types x 3 tiers = 12 assets)
# -----------------------------------------------------------------------------
_PLANAR_SPECS = (
    # type 0: short_baton (easy lever arm bridge)
    (0, 0, "baton_short_92", 0.092, 0.0070, 0.0070, 0.015),
    (0, 1, "baton_short_104", 0.104, 0.0068, 0.0068, 0.016),
    (0, 2, "baton_short_116", 0.116, 0.0065, 0.0065, 0.017),
    # type 1: long_pen
    (1, 0, "pen_long_126", 0.126, 0.0056, 0.0056, 0.013),
    (1, 1, "pen_long_142", 0.142, 0.0054, 0.0054, 0.014),
    (1, 2, "pen_long_158", 0.158, 0.0052, 0.0052, 0.015),
    # type 2: tapered_rod (asymmetric end radius)
    (2, 0, "rod_taper_120", 0.120, 0.0050, 0.0078, 0.016),
    (2, 1, "rod_taper_138", 0.138, 0.0050, 0.0080, 0.018),
    (2, 2, "rod_taper_154", 0.154, 0.0048, 0.0082, 0.019),
    # type 3: dumbbell_rod (end bulbs)
    (3, 0, "rod_dumbbell_112", 0.112, 0.0048, 0.0085, 0.018),
    (3, 1, "rod_dumbbell_128", 0.128, 0.0048, 0.0088, 0.020),
    (3, 2, "rod_dumbbell_144", 0.144, 0.0048, 0.0090, 0.022),
)
PLANAR_ASSETS: tuple[PlanarRodAssetSpec, ...] = tuple(
    PlanarRodAssetSpec(i, rt, ti, nm, ln, sr, er, m)
    for i, (rt, ti, nm, ln, sr, er, m) in enumerate(_PLANAR_SPECS)
)
PLANAR_MIN_PROJ_NORM = 0.80  # max out-of-plane tilt <= 36.87 deg
SPIN_GOAL_TOL_RAD = 0.14     # ~8.02 deg targeted stop tolerance (both undershoot and overshoot)
SPIN_MAX_ANGVEL_RADS = 1.50  # rad/s secular angular-velocity gate for stable stop
SPIN_HOLD_STEPS = 30         # 0.50 s at 60 Hz -> immediate early_win termination
SPIN_MAX_TILT_TERM_SIN = math.sin(math.radians(65.0))  # |axis_z| > 0.9063 terminates spin (blocks pole-crossing cheat)

# Independent candidate targeted rotation ranges (strictly within 35 deg - 175 deg; verified separately per family)
PLANAR_ANGLE_BOUNDS_V3 = (
    (math.radians(35.0), math.radians(70.0)),
    (math.radians(70.0), math.radians(110.0)),
    (math.radians(110.0), math.radians(150.0)),
)
AXIAL_ANGLE_BOUNDS_V3 = (
    (math.radians(45.0), math.radians(85.0)),
    (math.radians(85.0), math.radians(130.0)),
    (math.radians(130.0), math.radians(175.0)),
)

# -----------------------------------------------------------------------------
# 03: Axial Rolling (3 roller types x 4 geometry tiers = 12 assets)
# Longitudinal symmetry axis along body X (or Z -> canonicalized to body X in all 12 USDs!)
# -----------------------------------------------------------------------------
# IMPORTANT CONTRACT: Every PlanarRodAssetSpec AND AxialRollerAssetSpec USD has its
# longitudinal axis aligned along BODY +X!
# - For Planar Spinning (Task 1), body +X lies in the hand XY plane and rotates around hand +Z.
# - For Axial Rolling (Task 2), body +X lies horizontally across the fingers (~hand +Y) and rolls around BODY +X!
_AXIAL_DIMS = (
    (0.013, 0.058, 0.024),
    (0.016, 0.064, 0.034),
    (0.019, 0.070, 0.046),
    (0.022, 0.076, 0.060),
)
AXIAL_ASSETS: tuple[AxialRollerAssetSpec, ...] = tuple(
    AxialRollerAssetSpec(
        asset_id=4 * rtype + tid,
        roller_type=rtype,
        tier_id=tid,
        name=f"{('cyl_smooth', 'spool_flanged', 'roller_geared')[rtype]}_t{tid}",
        outer_radius_m=ro,
        core_radius_m=round(ro * (1.0 if rtype == 0 else (0.70 if rtype == 1 else 0.86)), 5),
        length_m=ln,
        nominal_mass_kg=m,
    )
    for rtype in range(3)
    for tid, (ro, ln, m) in enumerate(_AXIAL_DIMS)
)
AXIAL_MAX_Z_TILT_SIN = math.sin(math.radians(35.0))  # |a_body . z_hand| <= 0.5736 (rejects upright yaw cheat!)

# -----------------------------------------------------------------------------
# 04 & 05: In-Hand Translation & Fingertip Lift-and-Hold (4 shapes x 3 scales = 12 assets each)
# -----------------------------------------------------------------------------
_MANIP_SCALES = (0.86, 1.00, 1.14)
_MANIP_BASE = (
    (0, "manip_cube", SYM_CUBE_O_24, (0.042, 0.042, 0.042), (0.042 ** 3) * 0.94),
    (1, "manip_puck", SYM_HEXPRISM_D6_12, (0.048, 0.048, 0.026), math.pi * (0.024 ** 2) * 0.026),
    (2, "manip_hex", SYM_HEXPRISM_D6_12, (0.046, 0.040, 0.042), (2.0 * math.sqrt(3.0) * (0.020 ** 2)) * 0.042),
    (3, "manip_cuboid", SYM_CUBOID_D2_4, (0.050, 0.038, 0.030), 0.050 * 0.038 * 0.030 * 0.94),
)
TRANSLATE_ASSETS: tuple[ManipBlockAssetSpec, ...] = tuple(
    ManipBlockAssetSpec(
        asset_id=3 * sh_id + sc_id,
        shape_id=sh_id,
        scale_id=sc_id,
        sym_group_id=sym_id,
        name=f"trans_{sname}_s{int(round(sc * 100))}",
        dims_m=(round(bx * sc, 5), round(by * sc, 5), round(bz * sc, 5)),
        volume_m3=bvol * (sc ** 3),
    )
    for sh_id, sname, sym_id, (bx, by, bz), bvol in _MANIP_BASE
    for sc_id, sc in enumerate(_MANIP_SCALES)
)
LIFT_ASSETS: tuple[ManipBlockAssetSpec, ...] = tuple(
    ManipBlockAssetSpec(
        asset_id=3 * sh_id + sc_id,
        shape_id=sh_id,
        scale_id=sc_id,
        sym_group_id=sym_id,
        name=f"lift_{sname}_s{int(round(sc * 100))}",
        dims_m=(round(bx * sc, 5), round(by * sc, 5), round(bz * sc, 5)),
        volume_m3=bvol * (sc ** 3),
    )
    for sh_id, sname, sym_id, (bx, by, bz), bvol in _MANIP_BASE
    for sc_id, sc in enumerate(_MANIP_SCALES)
)

TRANSLATE_XY_TOL_V2_M = 0.0045        # 4.5 mm V2 baseline planar position tolerance
TRANSLATE_XY_TOL_CANDIDATE_M = 0.0060 # 6.0 mm candidate tolerance (Factor 1)
TRANSLATE_XY_TOL_M = TRANSLATE_XY_TOL_V2_M  # Default until 2x2 verification locks minimum necessary change
TRANSLATE_MAX_LINVEL_MS = 0.06        # 6 cm/s stability check
TRANSLATE_HOLD_STEPS = 30             # 0.50 s
TRANSLATE_SHIFT_BOUNDS_V2 = ((0.0065, 0.0110), (0.0110, 0.0180), (0.0180, 0.0260))
TRANSLATE_SHIFT_BOUNDS_22MM = ((0.0065, 0.0105), (0.0105, 0.0160), (0.0160, 0.0220))
TRANSLATE_CALIBRATION_PRESETS = {
    "v2_baseline": (TRANSLATE_XY_TOL_V2_M, TRANSLATE_SHIFT_BOUNDS_V2),
    "tol_6mm_only": (TRANSLATE_XY_TOL_CANDIDATE_M, TRANSLATE_SHIFT_BOUNDS_V2),
    "shift_22mm_only": (TRANSLATE_XY_TOL_V2_M, TRANSLATE_SHIFT_BOUNDS_22MM),
    "both_tol6_shift22": (TRANSLATE_XY_TOL_CANDIDATE_M, TRANSLATE_SHIFT_BOUNDS_22MM),
}

LIFT_Z_TOL_M = 0.0040           # 4.0 mm vertical lift tolerance
LIFT_GOAL_TOL_RAD = 0.18        # 10.3 deg orientation tolerance
LIFT_MAX_ANGVEL_RADS = 1.50
LIFT_MIN_FINGERS = 3            # thumb + >= 2 other fingers, WITH palm_force <= CONTACT_FORCE_THRESHOLD_N
LIFT_HOLD_STEPS = 30            # 0.50 s

ALL_TASK_ASSETS = (
    POLY_ASSETS,
    PLANAR_ASSETS,
    AXIAL_ASSETS,
    TRANSLATE_ASSETS,
    LIFT_ASSETS,
)

# Hand-Frame Workspace Reference Anchor (offset from hand root in hand frame where PALM_UP maps +x_base->+z_palm, +z_base->+x_finger, +y_base->-y_side)
# Note: Use hand-centricpalm frame (F_palm):
#   +X_palm = forward toward fingers (world +X when pitch=roll=0)
#   +Y_palm = toward thumb / radial side (world +Y when pitch=roll=0)
#   +Z_palm = outward along palm normal (world +Z when pitch=roll=0)
PALM_CENTER_OFFSET_PALM = (0.102, -0.006, 0.048)
PLANAR_ROD_ANCHOR_PALM = (0.142, 0.004, 0.076)
AXIAL_ROLLER_ANCHOR_PALM = (0.116, -0.004, 0.056)

# Drop thresholds in PALM frame (+Z_palm is outward from palm; falling below palm plane or far radially = dropped)
DROP_MIN_Z_PALM_M = -0.035
DROP_MAX_RADIUS_PALM_M = 0.135

# Canonical Raw Task Matrix Layout (20 float32 columns for every task row in train/cal/holdout):
#   col 0 : task_id in {0, 1, 2, 3, 4}
#   col 1 : asset_id in {0 .. 11}
#   col 2 : tier_id in {0 (easy), 1 (bridge), 2 (hard)}
#   col 3 : pitch_rad in [-MAX_PITCH_RAD, +MAX_PITCH_RAD]
#   col 4 : roll_rad in [-MAX_ROLL_RAD, +MAX_ROLL_RAD]
#   col 5 : mass_kg
#   col 6 : friction_mu
#   col 7..19 : task-specific executed geometry, CoM/eccentricity, and goal parameters
RAW_TASK_COLS = 20
TASK_SHARED_PREFIX = ("task_id", "asset_id", "tier_id", "pitch_rad", "roll_rad", "mass_kg", "friction_mu")
TASK_SPECIFIC_COLUMNS: dict[int, tuple[str, ...]] = {
    TASK_POLY_REORIENT: (
        "shape_id", "sym_group_id", "lx_m", "ly_m", "lz_m",
        "goal_qw", "goal_qx", "goal_qy", "goal_qz", "init_sym_rad", "norm_difficulty",
    ),
    TASK_PLANAR_SPIN: (
        "rod_type", "length_m", "shaft_radius_m", "end_radius_m",
        "signed_com_frac", "target_angle_rad",
    ),
    TASK_AXIAL_ROLL: (
        "roller_type", "outer_radius_m", "core_radius_m", "length_m",
        "signed_com_frac", "target_angle_rad",
    ),
    TASK_INHAND_TRANSLATE: (
        "shape_id", "lx_m", "ly_m", "lz_m",
        "init_dx_m", "init_dy_m", "goal_dx_m", "goal_dy_m", "shift_dist_m",
    ),
    TASK_FINGERTIP_LIFT: (
        "shape_id", "sym_group_id", "lx_m", "ly_m", "lz_m",
        "target_lift_z_m", "goal_qw", "goal_qx", "goal_qy", "goal_qz", "init_sym_rad",
    ),
}

# Unified Shared Policy Observation Layout (OBS_DIM = 175)
# All spatial vectors are expressed in the PALM frame (which moves with the fixed tilted hand root)!
OBS_SLICES = {
    "q_norm": (0, 22),
    "qd_scaled": (22, 44),
    "target_norm": (44, 66),
    "prev_action": (66, 88),
    "fingertip_rel_obj": (88, 103),      # 5 fingertips x 3D in palm frame
    "finger_contact_bin": (103, 108),    # 5 binary contacts
    "finger_contact_force": (108, 113),  # 5 scaled force norms
    "palm_contact": (113, 115),          # (palm_contact_bin, scaled_palm_force)
    "gravity_palm": (115, 118),          # unit gravity vector in palm frame (encodes pitch & roll!)
    "time_frac": (118, 119),
    "task_onehot": (119, 124),           # 5-dim family one-hot
    "obj_pos_rel_anchor": (124, 127),    # 3D object position relative to nominal palm anchor
    "obj_rot6d_palm": (127, 133),        # 6D object orientation in palm frame
    "obj_linvel_palm": (133, 136),       # 3D linear velocity in palm frame
    "obj_angvel_palm": (136, 139),       # 3D angular velocity in palm frame
    "goal_and_progress": (139, 155),     # 16D unified goal & live error/progress block
    "priv_phys_and_geom": (155, 175),    # 20D executed dims, mass, mu, CoM offset, shape/type features
}
OBS_DIM = 175

# Unified Episode Outcome Record Columns (14 float32 values per finished episode)
OUTCOME_COLUMNS = (
    "task_id",
    "asset_id",
    "tier_id",
    "win",
    "goal_error",            # final E_k(tau, g_k): remaining rad (0/1/2), remaining meters (3), max(pos_err, rot_err) (4)
    "continuous_progress",   # total valid rad spun/rolled (1/2), -min_sym_rad (0), -min_xy_err_m (3), max_clean_lift_m (4)
    "secondary_metric",      # total_turns (1/2), hold_s (0/3/4)
    "post_goal_survival_s",  # survival time after first crossing g_k (crucial for 1/2!)
    "failure_code",          # 0=win, 1=dropped, 2=timeout_incomplete, 3=palm_not_unloaded, 4=spin_out_of_plane
    "ep_steps",
    "thumb_makes",
    "thumb_breaks",
    "mean_contact_fingers",
    "dropped",
)
PAIRED_OUTCOME_COLUMNS = (
    "tier_id",
    "win",
    "goal_error",
    "continuous_progress",
    "secondary_metric",
    "post_goal_survival_s",
    "failure_code",
    "ep_steps",
)
FAILURE_CODES = {
    0: "win",
    1: "dropped",
    2: "timeout_incomplete",
    3: "palm_not_unloaded",
    4: "spin_out_of_plane",
}
