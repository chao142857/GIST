"""Factory geometry in meters. Angles use positive counterclockwise world yaw."""

from dataclasses import dataclass
import math

NUT_LEAD_YAW = math.radians(173.)
GOAL_TURNS = (.42, .78)


@dataclass(frozen=True)
class Variant:
    size_mm: int
    pitch_tag: str
    clearance_tag: str

    @property
    def name(self):
        return f"m{self.size_mm}_{self.pitch_tag}_{self.clearance_tag}"

    @property
    def held(self):
        return f"factory_nut_{self.name}.usd"

    @property
    def fixed(self):
        return f"factory_bolt_{self.name}.usd"

    @property
    def s_xy(self):
        return self.size_mm / 16

    @property
    def s_z(self):
        return self.s_xy * (.80 if self.pitch_tag == "fine" else 1.15)

    @property
    def c_bolt(self):
        return 1. if self.clearance_tag == "tight" else .968

    @property
    def nominal_radial_clearance_m(self):
        return (.0004 + .008 * (1 - self.c_bolt)) * self.s_xy

    @property
    def thread_pitch(self):
        return .002 * self.s_z

    @property
    def thread_angle_per_m(self):
        return math.tau / self.thread_pitch

    @property
    def chamfer_z(self):
        return .033 * self.s_z

    def goal_z(self, depth):
        return self.chamfer_z - depth

    @property
    def held_bottom(self):
        # The Factory nut bore and opposite flats share this offset in the USD
        # rigid-body frame. A point on that axis stays centered through a turn.
        return (-.0002 * self.s_xy, 0., .010 * self.s_z)

    @property
    def held_grasp(self):
        return (-.0002 * self.s_xy, 0., .019 * self.s_z)

    @property
    def held_mass(self):
        return .030 * self.s_xy**2 * self.s_z

    @property
    def grasp_width(self):
        return .024 * self.s_xy

    @property
    def held_height(self):
        return .013 * self.s_z

    @property
    def entry_height(self):
        return .035 * self.s_z

    @property
    def radial_limit(self):
        return self.nominal_radial_clearance_m

    @property
    def axial_limit(self):
        # Leave room for a 150 um non-success band even for shallow M12 fine.
        return .00026 * self.s_z

    @property
    def tilt_limit(self):
        return math.atan2(.85 * self.nominal_radial_clearance_m, self.held_height)

    grasp_symmetry = 6


VARIANTS = tuple(Variant(mm, pitch, clearance) for mm in (12, 16, 20)
                 for pitch in ("fine", "coarse") for clearance in ("tight", "loose"))

RADIAL_BUCKETS = ("0-12mm", "12-35mm", "35-55mm")
RADIAL_EDGES_M = (.012, .035)


def radial_buckets(radius_m):
    import numpy as np
    return np.searchsorted(np.asarray(RADIAL_EDGES_M, dtype=radius_m.dtype), radius_m, side="right")


def _local_bottom_in_bolt(rows):
    """Nut bore bottom position in the fixture's local frame using exact rotated held_bottom."""
    import numpy as np

    def rotate(q, v):
        cross = 2.0 * np.cross(q[:, 1:], v)
        return v + q[:, :1] * cross + np.cross(q[:, 1:], cross)

    held = rows["held_local_pose"].astype(np.float64)
    fixed = rows["fixed_local_pose"].astype(np.float64)
    key = np.asarray([v.held_bottom for v in VARIANTS], dtype=np.float64)[rows["variant_id"]]
    delta = (held[:, :3] - fixed[:, :3]) + rotate(held[:, 3:], key)
    inverse = fixed[:, 3:].copy()
    inverse[:, 1:] *= -1.0
    return rotate(inverse, delta)


def initial_radius_m(rows):
    """Radial distance of the nut bore bottom from the fixture axis at reset."""
    import numpy as np
    local = _local_bottom_in_bolt(rows)
    return np.hypot(local[:, 0], local[:, 1])


def initial_z_to_goal_m(rows):
    """Axial distance from the nut bore bottom to the task goal along the fixture axis at reset."""
    import numpy as np
    local = _local_bottom_in_bolt(rows)
    v = rows["variant_id"]
    goal_z = np.asarray([j.chamfer_z for j in VARIANTS], dtype=np.float64)[v] - rows["goal_depth_m"].astype(np.float64)
    return local[:, 2] - goal_z


def initial_axial_margin_m(rows):
    """Initial axial margin (in meters) above the geometric success window along the fixture axis."""
    import numpy as np
    v = rows["variant_id"]
    axlim = np.asarray([j.axial_limit for j in VARIANTS], dtype=np.float64)[v]
    return initial_z_to_goal_m(rows) - axlim


TASK_CONDITION_FIELDS = ("size_scale", "pitch_over_diam", "clearance_over_diam", "goal_turns",
                         "grasp_width_m", "held_height_m", "entry_height_m", "radial_limit_m",
                         "axial_limit_m", "tilt_limit_rad")


def condition(v, depth):
    diameter = .016 * v.s_xy
    return (v.s_xy, v.thread_pitch / diameter, v.nominal_radial_clearance_m / diameter,
            depth / v.thread_pitch, v.grasp_width, v.held_height, v.entry_height,
            v.radial_limit, v.axial_limit, v.tilt_limit)


def twist(q):
    import torch
    return 2 * torch.atan2(q[..., 3], q[..., 0])


def pose_features(position, q, symmetry, phase_offset=0.):
    import torch
    from franka_geometry import axis
    phase = twist(q) * symmetry - phase_offset
    return torch.cat((position, axis(q), phase.cos()[:, None], phase.sin()[:, None]), dim=-1)


def measure(held, fixed, held_bottom, fixed_goal, limits):
    import torch
    from franka_geometry import axis, conjugate, point, product, rotate
    inverse = conjugate(fixed[..., 3:])
    offset = rotate(inverse, point(held, held_bottom) - point(fixed, fixed_goal))
    z = axis(product(inverse, held[..., 3:]))
    tilt = torch.atan2(z[..., :2].norm(dim=-1), z[..., 2])
    radial_limit, axial_limit, tilt_limit = limits.unbind(-1)
    valid = ((offset[..., :2].norm(dim=-1) <= radial_limit)
             & (offset[..., 2].abs() <= axial_limit) & (tilt <= tilt_limit))
    return valid, offset, tilt
