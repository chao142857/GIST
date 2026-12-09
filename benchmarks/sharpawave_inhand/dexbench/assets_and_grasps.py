"""Author the V2 rigid bodies and settle canonical SharpaWave resets in MuJoCo."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from . import specs

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

import mujoco

USD_PREFIX_BY_TASK = ("poly", "planar", "axial", "trans", "lift")
V3_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_DIR = V3_ROOT / "assets_v3"
BANK_FILENAME = "initial_grasps_v2.npz"
_FORBIDDEN_WRITE_PARTS = frozenset({"assets_v2", "sharpa_dexbench_v2", "v2_assets"})


def _assert_v3_writable_asset_path(target: Path) -> Path:
    """Restrict asset writes strictly to V3-owned DEFAULT_ASSET_DIR (assets_v3) with no symlinks or hardlinks."""
    probe = Path(target)
    if not probe.is_absolute():
        probe = Path.cwd() / probe
    system_symlinks = {Path("/var"), Path("/tmp"), Path("/etc")}
    for candidate in (probe, *probe.parents):
        if candidate in system_symlinks:
            continue
        if candidate.is_symlink():
            raise PermissionError(
                f"Refusing to write V3 assets through symlink {candidate} -> {candidate.resolve()}"
            )
    resolved = probe.resolve()
    if any(part in _FORBIDDEN_WRITE_PARTS for part in resolved.parts):
        raise PermissionError(
            f"Refusing to overwrite read-only V2 asset path {resolved}; write strictly inside {DEFAULT_ASSET_DIR}."
        )
    allowed_root = DEFAULT_ASSET_DIR.resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise PermissionError(
            f"Refusing to write V3 assets outside {allowed_root}: got {resolved}"
        ) from exc
    if resolved.exists() and resolved.is_file() and os.lstat(resolved).st_nlink > 1:
        raise PermissionError(
            f"Refusing to overwrite hardlinked file {resolved} (st_nlink={os.lstat(resolved).st_nlink})"
        )
    return resolved


def _atomic_write_text(path: Path, text: str) -> None:
    target = _assert_v3_writable_asset_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", encoding="ascii", dir=target.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temp.chmod(0o644)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    target = _assert_v3_writable_asset_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="wb", dir=target.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        temp.chmod(0o644)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)

_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_ALONG_X = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)
_RED = (0.97, 0.19, 0.12)
_NAVY = (0.08, 0.16, 0.31)
_SILVER = (0.67, 0.79, 0.86)
_GOLD = (1.0, 0.68, 0.21)
_TEAL = (0.10, 0.64, 0.65)
_BLUE = (0.19, 0.46, 0.86)
_PURPLE = (0.56, 0.30, 0.78)
_CREAM = (1.0, 0.90, 0.68)
_PENETRATION_LIMIT = 0.0018
_PLANAR_YAW_CLEARANCE = 0.016
_PAD_FORCE_MIN = 0.0005


def asset_usd_filename(task_id: int, asset_id: int) -> str:
    return f"{USD_PREFIX_BY_TASK[task_id]}_{asset_id:02d}.usda"


@dataclass(frozen=True)
class _Geom:
    name: str
    kind: str
    size: tuple = ()
    pos: tuple = (0.0, 0.0, 0.0)
    quat: tuple = _IDENTITY
    axis: str = "Z"
    color: tuple = _TEAL
    collision: bool = True
    points: tuple = ()
    faces: tuple = ()


@dataclass(frozen=True)
class _Asset:
    mass: float
    geoms: tuple[_Geom, ...]


def _fan(face):
    return tuple((face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1))


def _ring_mesh(name, rings, **kwargs):
    count = len(rings[0])
    top = (len(rings) - 1) * count
    faces = [tuple(reversed(range(count))), tuple(range(top, top + count))]
    for lower in range(0, top, count):
        for i in range(count):
            a, b = lower + i, lower + (i + 1) % count
            faces.append((a, b, b + count, a + count))
    return _Geom(name, "Mesh", points=tuple(point for ring in rings for point in ring),
                 faces=tuple(faces), **kwargs)


def _beveled_box(dims, color):
    half = np.asarray(dims) * 0.5
    bevel = min(half) * 0.19
    points = np.array([np.asarray(signs) * (half - bevel * (np.arange(3) != axis))
                       for signs in product((-1, 1), repeat=3) for axis in range(3)])
    faces = []
    for normal in product((-1, 0, 1), repeat=3):
        if normal == (0, 0, 0):
            continue
        support = points @ normal
        face = np.flatnonzero(np.isclose(support, support.max(), atol=1e-12))
        offsets = points[face] - points[face].mean(axis=0)
        u = offsets[0] / np.linalg.norm(offsets[0])
        v = np.cross(normal, u)
        faces.append(tuple(face[np.argsort(np.arctan2(offsets @ v, offsets @ u))]))
    return _Geom("Hull", "Mesh", color=color, points=tuple(map(tuple, points)),
                 faces=tuple(faces))


def _prism(dims, sides, color):
    _, width, height = dims
    # Derive a regular XY polygon from its specified width across flats.
    radius = width * (2 / 3 if sides == 3 else 1 / math.sqrt(3))
    start = math.pi / 2 if sides == 3 else 0.0
    ring = tuple((radius * math.cos(start + math.tau * i / sides),
                  radius * math.sin(start + math.tau * i / sides)) for i in range(sides))
    bevel = min(radius, height / 2) * 0.08
    half = height / 2
    return _ring_mesh("Hull", tuple(
        tuple((x * inset, y * inset, z) for x, y in ring)
        for z, inset in ((-half, 0.93), (-half + bevel, 1.0),
                         (half - bevel, 1.0), (half, 0.93))
    ), color=color)


def _stripe(name, length, radius, angle, color, *, collision=False, depth=None):
    width = radius * (0.22 if collision else 0.16)
    depth = depth if depth is not None else radius * 0.044
    # The stripe's local Z points radially out from the shaft.
    return _Geom(name, "Cube", (length / 2, width / 2, depth / 2),
                 (0.0, -radius * math.sin(angle), radius * math.cos(angle)),
                 (math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0),
                 color=color, collision=collision)


def _marked_block(entry, task_id):
    dims = entry.dims_m
    x, y, z = dims
    shape = entry.shape_id
    colors = (_TEAL, _BLUE, _PURPLE, _TEAL) if task_id == specs.TASK_POLY_REORIENT else (
        (_BLUE, _TEAL, _PURPLE, _BLUE) if task_id == specs.TASK_INHAND_TRANSLATE else (_PURPLE, _GOLD, _TEAL, _PURPLE))
    color = colors[shape]
    if task_id != specs.TASK_POLY_REORIENT and shape == 1:
        hull = _Geom("Hull", "Cylinder", (x / 2, z), color=color)
        marks = (_Geom("Rim", "Cylinder", (x * 0.502, z * 0.16), (0.0, 0.0, z * 0.25),
                       color=_NAVY, collision=False),)
    elif shape in ((2, 3) if task_id == specs.TASK_POLY_REORIENT else (2,)):
        hull = _prism(dims, 3 if task_id == specs.TASK_POLY_REORIENT and shape == 2 else 6, color)
        marks = ()
    else:
        hull = _beveled_box(dims, color)
        marks = (_Geom("FrontStripe", "Cube", (0.09 * x, 0.00025, 0.31 * z),
                       (-0.19 * x, -y / 2, 0.0), color=_NAVY, collision=False),)
    top = _Geom("TopStripe", "Cube", (0.23 * x, 0.055 * y, 0.00026),
                (0.0, 0.11 * y, z / 2), color=_CREAM, collision=False)
    dot = _Geom("TopIndex", "Cylinder", (0.055 * min(x, y), 0.00052),
                (0.115 * x, -0.075 * y, z / 2), color=_RED, collision=False)
    return _Asset(entry.volume_m3 * 1100, (hull, top, dot, *marks))


def _planar(entry):
    length, shaft, end = entry.length_m, entry.shaft_radius_m, entry.end_radius_m
    half = length / 2
    if entry.rod_type == 3:
        end_x = half - end
        geoms = (
            _Geom("Shaft", "Cylinder", (shaft, 2 * end_x), axis="X", color=_SILVER),
            _Geom("Nose", "Sphere", (end,), (end_x, 0, 0), color=_RED),
            _Geom("Tail", "Sphere", (end,), (-end_x, 0, 0), color=_NAVY),
        )
    else:
        tail_length = 0.10 * length
        nose_length = (0.22 if entry.rod_type == 2 else 0.14) * length
        shaft_lo, shaft_hi = -half + tail_length, half - nose_length
        shaft_geom = _Geom("Shaft", "Cylinder", (shaft, shaft_hi - shaft_lo),
                           ((shaft_lo + shaft_hi) / 2, 0, 0), axis="X", color=_SILVER)
        tail_geom = _Geom("TailBand", "Cylinder", (shaft, tail_length),
                          (-half + tail_length / 2, 0, 0), axis="X", color=_NAVY)
        nose_pos = (half - nose_length / 2, 0, 0)
        if entry.rod_type == 2:
            nose_geom = _Geom("WeightedHead", "Cylinder", (end, nose_length),
                              nose_pos, axis="X", color=_RED)
        else:
            rings = tuple(tuple((r * math.cos(math.tau * i / 20),
                                 r * math.sin(math.tau * i / 20), z) for i in range(20))
                          for r, z in ((shaft, -nose_length / 2), (0.12 * shaft, nose_length / 2)))
            nose_geom = _ring_mesh("NoseCone", rings, pos=nose_pos, quat=_ALONG_X, color=_RED)
            # One uninterrupted collision surface across the shaft and tail band.
            shaft_geom = replace(shaft_geom, size=(shaft, length - nose_length),
                                 pos=(-nose_length / 2, 0, 0))
            tail_geom = replace(tail_geom, size=(shaft * 1.005, tail_length), collision=False)
        geoms = (shaft_geom, tail_geom, nose_geom)
    return _Asset(entry.nominal_mass_kg, geoms)


def _axial(entry):
    length, core, outer = entry.length_m, entry.core_radius_m, entry.outer_radius_m
    geoms = [_Geom("Core", "Cylinder", (core, length), axis="X", color=_NAVY)]
    accents = (_TEAL, _CREAM, _RED, _BLUE)
    if entry.roller_type == 0:
        geoms[0] = replace(geoms[0], color=_BLUE)
        for i, color in enumerate((_TEAL, _CREAM, _RED, _NAVY)):
            geoms.append(_stripe(f"Stripe{i}", length * 0.92, outer, i * math.pi / 2, color))
    elif entry.roller_type == 1:
        for sign, side, color in ((-1, "Tail", _TEAL), (1, "Nose", _GOLD)):
            geoms.append(_Geom(side + "Flange", "Cylinder", (outer, 0.14 * length),
                               (sign * 0.43 * length, 0, 0), axis="X", color=color))
            geoms.append(_Geom(side + "EndFace", "Cylinder", (outer, 0.00024),
                               (sign * (length / 2 + 0.00002), 0, 0), axis="X",
                               color=color, collision=False))
            for i, color in enumerate(accents):
                mark = _stripe(side + f"Stripe{i}", length * 0.10, outer, i * math.pi / 2, color)
                geoms.append(replace(mark, pos=(sign * 0.43 * length, *mark.pos[1:])))
    else:
        depth = outer - core + outer * 0.035
        # Put the rib tips on the specified radius, including the outer corners.
        width = 0.22 * (outer - depth / 2)
        radial = math.sqrt(outer ** 2 - (width / 2) ** 2) - depth / 2
        width = 0.22 * radial
        radial = math.sqrt(outer ** 2 - (width / 2) ** 2) - depth / 2
        for i in range(8):
            geoms.append(_stripe(f"Rib{i}", length, radial, i * math.pi / 4,
                                 accents[(i // 2) % 4], collision=True, depth=depth))
    return _Asset(entry.nominal_mass_kg, tuple(geoms))


@lru_cache(maxsize=specs.NUM_TASKS * specs.ASSETS_PER_TASK)
def _asset(task_id, asset_id):
    entry = specs.ALL_TASK_ASSETS[task_id][asset_id]
    if task_id == specs.TASK_PLANAR_SPIN:
        return _planar(entry)
    if task_id == specs.TASK_AXIAL_ROLL:
        return _axial(entry)
    return _marked_block(entry, task_id)


def _number(value):
    return f"{value:.12g}"


def _tuple(values):
    return "(" + ", ".join(map(_number, values)) + ")"


def _usd_geom(geom):
    schemas = ["PhysicsCollisionAPI"] if geom.collision else []
    attrs = []
    if geom.kind == "Mesh":
        if geom.collision:
            schemas.append("PhysicsMeshCollisionAPI")
            attrs.append('uniform token physics:approximation = "convexHull"')
        attrs.extend((
            'uniform token subdivisionScheme = "none"',
            "point3f[] points = [" + ", ".join(map(_tuple, geom.points)) + "]",
            "int[] faceVertexCounts = [" + ", ".join(str(len(face)) for face in geom.faces) + "]",
            "int[] faceVertexIndices = [" + ", ".join(str(i) for face in geom.faces for i in face) + "]",
        ))
    elif geom.kind == "Cube":
        attrs.append("double size = 2")
    else:
        attrs.append(f"double radius = {_number(geom.size[0])}")
        if geom.kind == "Cylinder":
            attrs.extend((f"double height = {_number(geom.size[1])}",
                          f'uniform token axis = "{geom.axis}"'))

    attrs.append(f"color3f[] primvars:displayColor = [{_tuple(geom.color)}]")
    ops = []
    if any(geom.pos):
        ops.append("translate")
        attrs.append(f"double3 xformOp:translate = {_tuple(geom.pos)}")
    if geom.quat != _IDENTITY:
        ops.append("orient")
        attrs.append(f"quatd xformOp:orient = {_tuple(geom.quat)}")
    if geom.kind == "Cube":
        ops.append("scale")
        attrs.append(f"double3 xformOp:scale = {_tuple(geom.size)}")
    if ops:
        attrs.append("uniform token[] xformOpOrder = [" + ", ".join(
            f'"xformOp:{op}"' for op in ops) + "]")
    schema_block = " (\n        prepend apiSchemas = " + json.dumps(schemas) + "\n    )" if schemas else ""
    content = "\n".join("        " + attr for attr in attrs)
    return f'    def {geom.kind} "{geom.name}"{schema_block}\n    {{\n{content}\n    }}\n'


def build_all_usd_assets_v2(out_dir: Path = DEFAULT_ASSET_DIR) -> dict:
    """Write the standalone meter-scale USD assets and the manifest into a V3-owned directory."""
    out_dir = _assert_v3_writable_asset_path(Path(out_dir))
    # Pre-validate every output file path before writing a single byte so a leaf symlink fails atomically.
    planned_targets = [
        out_dir / asset_usd_filename(task_id, entry.asset_id)
        for task_id, entries in enumerate(specs.ALL_TASK_ASSETS)
        for entry in entries
    ]
    manifest_path = out_dir / "manifest_v2.json"
    for target_file in (*planned_targets, manifest_path):
        _assert_v3_writable_asset_path(target_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = ('#usda 1.0\n(\n    defaultPrim = "Object"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
              '\ndef Xform "Object" (\n    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
              ')\n{\n')
    manifest = {}
    for task_id, entries in enumerate(specs.ALL_TASK_ASSETS):
        for entry in entries:
            asset = _asset(task_id, entry.asset_id)
            filename = asset_usd_filename(task_id, entry.asset_id)
            contents = header + f"    float physics:mass = {_number(asset.mass)}\n\n"
            contents += "\n".join(map(_usd_geom, asset.geoms)) + "}\n"
            usd_path = _assert_v3_writable_asset_path(out_dir / filename)
            _atomic_write_text(usd_path, contents)
            manifest[Path(filename).stem] = {
                **asdict(entry), "task_id": task_id, "task_name": specs.TASK_NAMES[task_id],
                "usd_file": filename, "mass_kg": asset.mass,
                "collision_prim_count": sum(g.collision for g in asset.geoms),
            }
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _add_object(spec, body, asset, render):
    for geom in asset.geoms:
        if not geom.collision and not render:
            continue
        name = "object_" + geom.name
        kwargs = dict(pos=geom.pos, quat=_ALONG_X if geom.axis == "X" else geom.quat,
                      contype=2 if geom.collision else 0, conaffinity=int(geom.collision),
                      density=1000 if geom.collision else 0, friction=(1.0, 0.005, 0.0001),
                      condim=4, rgba=(*geom.color, 1))
        match geom.kind:
            case "Mesh":
                spec.add_mesh(name=name, uservert=np.reshape(geom.points, -1),
                              userface=[i for face in geom.faces for tri in _fan(face) for i in tri])
                geom_type = mujoco.mjtGeom.mjGEOM_MESH
                kwargs["meshname"] = name
            case "Cylinder":
                geom_type = mujoco.mjtGeom.mjGEOM_CYLINDER
                kwargs["size"] = (geom.size[0], geom.size[1] / 2, 0)
            case "Cube":
                geom_type = mujoco.mjtGeom.mjGEOM_BOX
                kwargs["size"] = geom.size
            case "Sphere":
                geom_type = mujoco.mjtGeom.mjGEOM_SPHERE
                kwargs["size"] = (*geom.size, 0, 0)
        body.add_geom(name=name, type=geom_type, **kwargs)


@dataclass(frozen=True)
class _Contacts:
    palm_force: float
    tip_force: np.ndarray
    penetration: float


class _GraspScene:
    """Use the official hand and the same object geometry in physics and studio renders."""

    def __init__(self, task_id, asset_id, *, render=False, hand_path=specs.HAND_MJCF):
        self.task_id = task_id
        self.asset_id = asset_id
        self.asset = _asset(task_id, asset_id)
        description = mujoco.MjSpec.from_file(str(hand_path))
        description.option.timestep = specs.SIM_DT
        description.option.gravity = (0, 0, -specs.GRAVITY)
        description.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        hand = description.body("right_hand_C_MC")
        hand.pos, hand.quat = specs.PALM_UP_POS, specs.PALM_UP_QUAT
        hand.mocap = render
        obj = description.worldbody.add_body(name="grasp_object")
        obj.add_freejoint(name="grasp_free")
        _add_object(description, obj, self.asset, render)
        self.model = m = description.compile()
        self.data = mujoco.MjData(m)
        obj_id = m.body("grasp_object").id
        mass_ratio = self.asset.mass / m.body_mass[obj_id]
        m.body_mass[obj_id] *= mass_ratio
        m.body_inertia[obj_id] *= mass_ratio
        mujoco.mj_setConst(m, self.data)
        self.qadr = np.array([m.joint(name).qposadr[0] for name in specs.JOINTS])
        self.actuators = np.array([m.actuator(name + "_ctrl").id for name in specs.JOINTS])
        self.lo, self.hi = np.array([m.joint(name).range for name in specs.JOINTS]).T
        self.object_qadr = m.joint("grasp_free").qposadr[0]
        self.object_dadr = m.joint("grasp_free").dofadr[0]
        self.object_geoms = np.flatnonzero((m.geom_bodyid == obj_id) & (m.geom_contype == 2))
        self.object_geom_set = set(self.object_geoms)
        self.hand_geoms = np.flatnonzero(m.geom_contype == 1)
        palms = (m.body("right_hand_C_MC").id, m.body("right_pinky_MC").id)
        self.palm_geoms = [g for g in self.hand_geoms if m.geom_bodyid[g] in palms]
        self.tip_ids = np.array([m.geom(f"right_{finger}_elastomer").id for finger in specs.FINGERS])
        self.tip_index = {geom_id: i for i, geom_id in enumerate(self.tip_ids)}
        self.palm_mocap = m.body("right_hand_C_MC").mocapid[0]
        self.hand_pos = np.asarray(specs.PALM_UP_POS)

    def pose(self, q, obj_pos, obj_quat):
        self.data.qpos[self.qadr] = q
        self.data.qpos[self.object_qadr:self.object_qadr + 7] = (*obj_pos, *obj_quat)
        mujoco.mj_kinematics(self.model, self.data)

    def reset(self, q, target, delta, quat):
        mujoco.mj_resetData(self.model, self.data)
        self.pose(q, self.hand_pos + delta, quat)
        self.data.ctrl[self.actuators] = target
        mujoco.mj_forward(self.model, self.data)

    def step(self, steps):
        mujoco.mj_step(self.model, self.data, nstep=steps)
        mujoco.mj_forward(self.model, self.data)

    def state(self):
        q = self.data.qpos[self.qadr].copy()
        pos = self.data.qpos[self.object_qadr:self.object_qadr + 3] - self.hand_pos
        quat = self.data.qpos[self.object_qadr + 3:self.object_qadr + 7].copy()
        return q, pos, quat

    def contacts(self):
        palm_force = penetration = 0.0
        tip_force = np.zeros(len(specs.FINGERS))
        wrench = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if a in self.object_geom_set:
                hand_geom = b
            elif b in self.object_geom_set:
                hand_geom = a
            else:
                continue
            penetration = max(penetration, -contact.dist)
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            if hand_geom in self.palm_geoms:
                palm_force += wrench[0]
            if hand_geom in self.tip_index:
                tip_force[self.tip_index[hand_geom]] += wrench[0]
        return _Contacts(palm_force, tip_force, penetration)

    def gaps(self, hand_geoms, cutoff=0.025):
        return np.array([min(mujoco.mj_geomDistance(self.model, self.data, int(hand), int(obj),
                                                  cutoff, None) for obj in self.object_geoms)
                         for hand in hand_geoms])


def _axis_x(quat):
    w, x, y, z = quat
    return np.array((1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)))


def _yaw(yaw):
    return np.array((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))


_OPEN_Q = np.array((0.28, 0.0, 0.25, 0.0, 0.25,
                    0.08, 0.0, 0.20, 0.08, 0.08, 0.0, 0.20, 0.08,
                    0.08, 0.0, 0.20, 0.08, 0.08, 0.08, 0.0, 0.20, 0.08))
_DIGITS = (slice(0, 5), slice(5, 9), slice(9, 13), slice(13, 17), slice(17, 22))
# Rounded V1 on-fingertip reset used as the IK warm start. Canonical JOINTS order.
_PEN_START_Q = np.array((1.585, 0.349, 0.071, -0.167, 0.073,
                         0.436, 0.050, 0.694, 0.571, 0.494, 0.014, 0.530, 0.432,
                         0.512, -0.016, 0.429, 0.351, 0.051, 0.393, -0.013, 0.611, 0.518))
_CUP_START_Q = np.array((0.34, -0.10, 1.07, 0.1, 1.15,
                         0.30, 0.0, 1.14, 0.94, 0.24, 0.0, 1.23, 0.98,
                         0.26, 0.0, 1.26, 0.94, 0.07, 0.21, 0.0, 1.25, 0.95))


def _fit_tip(scene, q, digit, pos, quat, goal, desired_gap=0.00025, *, weight=1.4):
    """Fit the distal elastomer center and its signed gap to the object."""
    idx = _DIGITS[digit]
    prior = q[idx].copy()
    lo, hi = scene.lo[idx] + 1e-5, scene.hi[idx] - 1e-5
    tip = scene.tip_ids[digit]

    def residual(angles, gap_weight):
        q[idx] = angles
        scene.pose(q, scene.hand_pos + pos, quat)
        error = scene.data.geom_xpos[tip] - scene.hand_pos - goal
        gap_error = scene.gaps((tip,), cutoff=0.065)[0] - desired_gap if gap_weight else 0.0
        return np.r_[error, gap_weight * gap_error, 0.0008 * (angles - prior)]

    angles = np.clip(prior, lo, hi)
    for gap_weight in (0.0, weight):
        damping = 1e-5
        for _ in range(23):
            current = residual(angles, gap_weight)
            basis = np.eye(len(angles)) * 1e-4
            jac = np.column_stack([(residual(angles + h, gap_weight) - current) / 1e-4 for h in basis])
            step = np.linalg.solve(jac.T @ jac + damping * np.eye(len(angles)), -jac.T @ current)
            updated = np.clip(angles + step, lo, hi)
            if np.linalg.norm(updated - angles) < 1e-4:
                break
            if np.linalg.norm(residual(updated, gap_weight)) < np.linalg.norm(current):
                angles = updated
                damping = max(1e-7, damping * 0.35)
            else:
                damping *= 4
    q[idx] = angles



def _compact_rod_candidate(scene, entry, rng):
    # Bring the shaft closer to the thumb and load the cup before gravity
    # settles the rod. Keep the opposing pads inside the bulb transitions.
    pos = np.array((0.139, -0.002, 0.077)) + rng.normal(0, (0.0035, 0.004, 0.004))
    quat = _yaw(rng.normal(math.pi / 2 - 0.06, 0.11))
    axis = _axis_x(quat)
    front = np.array((axis[1], -axis[0], 0.0))
    up = np.array((0.0, 0.0, 1.0))
    q = _PEN_START_Q + rng.normal(0, 0.07, specs.ACTION_DIM)
    end_clearance = entry.end_radius_m * (2 if entry.rod_type == 3 else 1)
    shaft_limit = entry.length_m / 2 - end_clearance - 0.008
    pad_centers_y = (-0.011, -0.034, -0.011, 0.014, 0.032)
    pad_offsets_xz = ((-0.011, -0.006), (0.004, -0.011), (0.004, -0.011),
                      (0.004, -0.011), (0.004, -0.017))
    for digit in (1, 2, 3, 4, 0):
        pad_y = pad_centers_y[digit] + rng.normal(0, 0.003)
        along = np.clip(pad_y - pos[1], -shaft_limit, shaft_limit)
        x, z = pad_offsets_xz[digit]
        x += rng.normal(0, 0.0015)
        z += rng.normal(0, 0.0018)
        goal = pos + along * axis + x * front + z * up
        gap = (0.0025 if digit == 4 else -0.00035) + rng.normal(0, 0.0002)
        _fit_tip(scene, q, digit, pos, quat, goal, gap, weight=2.8)
    return q, pos, quat


def _rod_candidate(scene, rng):
    task, aid = scene.task_id, scene.asset_id
    entry = specs.ALL_TASK_ASSETS[task][aid]
    length = entry.length_m
    axial = task == specs.TASK_AXIAL_ROLL
    if not axial and (entry.rod_type == 3 or aid == 0):
        return _compact_rod_candidate(scene, entry, rng)
    radius = entry.core_radius_m if axial else entry.shaft_radius_m
    start = specs.AXIAL_ROLLER_ANCHOR_PALM if axial else specs.PLANAR_ROD_ANCHOR_PALM
    pos = np.asarray(start) + (0.008, 0.0, 0.008) + rng.normal(0, (0.004, 0.0035, 0.003))
    if axial:
        pos[2] += 0.007 + (radius - 0.013) * 0.90
        pos[0] += 0.004
    else:
        pos[0] -= 0.002
        pos[2] += radius - 0.0045
        # The weighted head shifts the equilibrium toward +X of the rod.
        if entry.rod_type == 2:
            pos[1] -= scene.model.body("grasp_object").ipos[0] * 0.7
    yaw = rng.normal(math.pi / 2 - (0.015 if axial else 0.085), 0.05)
    quat = _yaw(yaw)
    axis = _axis_x(quat)
    front = np.array((axis[1], -axis[0], 0))
    up = np.array((0, 0, 1))
    q = _PEN_START_Q + rng.normal(0, 0.055, specs.ACTION_DIM)
    # Thumb balances the four opposing distal pads across the shaft.
    thumb_offset = (-0.010 if axial else -0.008) - 0.20 * radius
    thumb_height = (0.004 if axial else -radius - 0.006) + rng.normal(0, 0.002)
    thumb_along = np.clip(-0.010 - pos[1], -0.35 * length, 0.12 * length)
    thumb_goal = pos + thumb_along * axis + thumb_offset * front + thumb_height * up
    offsets = np.minimum(np.array((0.034, 0.012, 0.012, 0.033)), 0.45 * length)
    offsets[:2] *= -1
    offsets = np.clip(offsets - pos[1] * 0.34, -0.47 * length, 0.47 * length)
    goals = [thumb_goal]
    for offset in offsets:
        outer = radius
        if axial and entry.roller_type != 0 and abs(offset) >= 0.34 * length:
            outer = entry.outer_radius_m
        if not axial and entry.rod_type == 2 and offset > 0.28 * length:
            outer = entry.end_radius_m
        x_offset = (0.0045 if axial else 0.003) + rng.normal(0, 0.003)
        below = -outer - 0.0065
        goals.append(pos + offset * axis + x_offset * front + below * up)
    for digit in (1, 2, 3, 4, 0):
        gap = (-0.00015 if digit != 0 else 0.0003) + rng.normal(0, 0.00024)
        if not axial and digit == 4:
            goal = goals[digit] - up * 0.003
            gap = max(gap, 0.002)
        else:
            goal = goals[digit]
        _fit_tip(scene, q, digit, pos, quat, goal, gap)
    return q, pos, quat


def _block_candidate(scene, rng):
    task, aid = scene.task_id, scene.asset_id
    entry = specs.ALL_TASK_ASSETS[task][aid]
    lift = task == specs.TASK_FINGERTIP_LIFT
    translate = task == specs.TASK_INHAND_TRANSLATE
    anchor = np.asarray(specs.PALM_CENTER_OFFSET_PALM)
    pos = anchor + rng.normal(0, (0.004, 0.004, 0.0))
    yaw = rng.uniform(-0.26, 0.26)
    quat = _yaw(yaw)
    half_x, half_y, half_z = np.asarray(entry.dims_m) / 2
    if lift:
        pos[0] -= 0.016
        pos[1] -= 0.004
    elif translate:
        pos[0] -= 0.010
    else:
        pos[0] -= 0.007
    pos[2] = half_z + (0.029 if lift or translate else 0.020)
    q = _OPEN_Q + rng.normal(0, 0.04, specs.ACTION_DIM)
    q = np.clip(q, scene.lo, scene.hi)
    if lift or translate:
        scene.reset(q, q, pos, quat)
        scene.step(104)
        q, pos, quat = scene.state()
        if pos[2] < 0.008:
            return q, pos, quat
    if translate:
        # Keep the distal pads low and beyond the sliding workspace.
        return q, pos, quat

    angles = np.array((-115, -45, 0, 45, 76))
    angles = np.deg2rad(angles) + rng.normal(0, 0.12, len(angles))
    for digit in (1, 2, 3, 4, 0):
        if lift and digit == 4:
            continue
        q[_DIGITS[digit]] = _CUP_START_Q[_DIGITS[digit]] + rng.normal(0, 0.09, len(q[_DIGITS[digit]]))
        direction = np.array((math.cos(angles[digit]), math.sin(angles[digit])))
        offset = direction * (np.array((half_x, half_y)) + 0.008)
        z_offset = rng.normal(0, 0.002) - (0.006 if not lift else 0.002)
        goal = pos + np.r_[offset, z_offset]
        _fit_tip(scene, q, digit, pos, quat, goal, 0.001 if lift else 0.0008)
    return q, pos, quat


def _refine_rod(scene, q, target, pos, quat, rng):
    """Close small pad gaps after the free rod finds its balanced height."""
    axial = scene.task_id == specs.TASK_AXIAL_ROLL
    last = 5 if axial else 4
    gaps = scene.gaps(scene.tip_ids[:last])
    forces = scene.contacts().tip_force
    tips = scene.data.geom_xpos[scene.tip_ids] - scene.hand_pos
    result = target.copy()
    for digit in rng.permutation(last):
        gap = gaps[digit]
        if gap < -0.0011 or gap > 0.00018 or forces[digit] <= _PAD_FORCE_MIN:
            # Pose the fitter at the measured joint angles to estimate the
            # contact correction. Preserve the original PD load in the target.
            fitted = q.copy()
            desired = -0.00080 if gap >= -0.0002 else -0.0005
            _fit_tip(scene, fitted, digit, pos, quat, tips[digit], desired, weight=3.5)
            idx = _DIGITS[digit]
            result[idx] += 0.82 * (fitted[idx] - q[idx])
    return np.clip(result, scene.lo, scene.hi)


def _planar_yaw_depth(scene, q, pos, quat, clearance=_PLANAR_YAW_CLEARANCE):
    """Largest overlap during a full horizontal yaw sweep above the pads."""
    yaw = math.atan2(_axis_x(quat)[1], _axis_x(quat)[0])
    center = scene.hand_pos + pos + (0, 0, clearance)
    depth = 0.0
    for phase in np.linspace(0, math.tau, 144, endpoint=False):
        scene.pose(q, center, _yaw(yaw + phase))
        mujoco.mj_collision(scene.model, scene.data)
        for c in scene.data.contact:
            if c.geom[0] in scene.object_geom_set or c.geom[1] in scene.object_geom_set:
                depth = max(depth, -c.dist)
    return depth


def _valid_contacts(scene, pos, quat, contacts, *, exact=False):
    task = scene.task_id
    if contacts.penetration >= _PENETRATION_LIMIT or pos[2] <= 0.009:
        return False
    anchor = np.asarray(specs.PALM_CENTER_OFFSET_PALM)
    if np.linalg.norm(pos[:2] - anchor[:2]) > (0.065 if task in (1, 2) else 0.031):
        return False
    if not _hold_axis(task, quat, contacts.palm_force):
        return False
    if task == specs.TASK_PLANAR_SPIN:
        tips = scene.data.geom_xpos[scene.tip_ids[:4]] - scene.hand_pos
        axis = _axis_x(quat)
        shaft_z = pos[2] + ((tips[:, :2] - pos[:2]) @ axis[:2]) * axis[2] / (axis[:2] @ axis[:2])
        return bool(np.all(scene.gaps(scene.tip_ids[:4]) <= (0.00085 if exact else 0.002))
                    and np.all(tips[:, 2] < shaft_z + 0.001)
                    and np.all(contacts.tip_force[:4] > _PAD_FORCE_MIN))
    if task == specs.TASK_AXIAL_ROLL:
        axis = _axis_x(quat)
        tips = scene.data.geom_xpos[scene.tip_ids] - scene.hand_pos
        return bool(np.all(scene.gaps(scene.tip_ids) <= (0.00125 if exact else 0.0025))
                    and np.all(tips[1:, 2] < pos[2] + (tips[1:, 1] - pos[1]) * axis[2] / axis[1])
                    and tips[0, 0] < pos[0] - 0.005
                    and tips[0, 2] > pos[2] - 0.002
                    and np.all(contacts.tip_force > _PAD_FORCE_MIN))
    if task == specs.TASK_FINGERTIP_LIFT:
        return contacts.palm_force >= 0.15 and bool(np.all(scene.gaps(scene.tip_ids[:4]) <= 0.003))
    if task == specs.TASK_INHAND_TRANSLATE:
        return (np.linalg.norm(pos[:2] - anchor[:2]) <= 0.022
                and contacts.palm_force > 0.015
                and np.all(scene.gaps(scene.tip_ids) >= 0.008))
    return bool(np.count_nonzero(scene.gaps(scene.tip_ids) <= 0.004) >= 2)


def _hold_axis(task, quat, palm_force):
    if task == specs.TASK_PLANAR_SPIN:
        return palm_force == 0 and np.linalg.norm(_axis_x(quat)[:2]) >= 0.985
    if task == specs.TASK_AXIAL_ROLL:
        axis = _axis_x(quat)
        return axis[1] >= math.cos(math.radians(10)) and abs(axis[2]) <= 0.12
    return True


def _validate_hold(scene, q, target, pos, quat):
    scene.reset(q, target, pos, quat)
    if scene.contacts().penetration >= _PENETRATION_LIMIT:
        return False
    for step in range(31):
        if step:
            scene.step(specs.DECIMATION)
        _, current_pos, current_quat = scene.state()
        c = scene.contacts()
        if (c.penetration >= _PENETRATION_LIMIT
                or np.linalg.norm(current_pos - pos) > 0.004
                or abs(current_quat @ quat) < math.cos(0.24 / 2)
                or not _hold_axis(scene.task_id, current_quat, c.palm_force)):
            return False
    return _valid_contacts(scene, current_pos, current_quat, c)


def _search_grasps(scene, rng):
    rod = scene.task_id in (specs.TASK_PLANAR_SPIN, specs.TASK_AXIAL_ROLL)
    rows = []
    for attempt in range(600):
        if rows and attempt % 5:
            reference = rows[rng.integers(len(rows))]
            q, target, pos, quat, _ = reference
            q = np.clip(q + rng.normal(0, 0.009, q.shape), scene.lo, scene.hi)
            target = np.clip(target + rng.normal(0, 0.008, q.shape), scene.lo, scene.hi)
            pos = pos + rng.normal(0, 0.00025, 3)
        else:
            q, pos, quat = (_rod_candidate if rod else _block_candidate)(scene, rng)
            q = np.clip(q, scene.lo, scene.hi)
            target = q.copy()
        if pos[2] <= 0.007:
            continue
        scene.reset(q, target, pos, quat)
        if scene.contacts().penetration > 0.010:
            continue
        scene.step(122)
        for refinement in range(8 if rod else 1):
            settled_q, settled_pos, settled_quat = scene.state()
            if settled_pos[2] < 0.009 or np.linalg.norm(pos - settled_pos) > 0.029:
                break
            contacts = scene.contacts()
            if (_valid_contacts(scene, settled_pos, settled_quat, contacts, exact=True)
                    and np.linalg.norm(scene.data.qvel[scene.object_dadr:scene.object_dadr + 3]) < 0.02
                    and np.max(np.abs(settled_q - target)) < 0.25
                    and all(np.linalg.norm(prior[1] - target) > 0.009 for prior in rows)):
                data = tuple(np.asarray(x, dtype=np.float32)
                             for x in (settled_q, target, settled_pos, settled_quat))
                if _validate_hold(scene, *data):
                    # Replay the exact float32 state when calculating the recorded force.
                    final = scene.contacts().palm_force
                    if (scene.task_id != specs.TASK_PLANAR_SPIN
                            or _planar_yaw_depth(scene, settled_q, settled_pos, settled_quat) < 1e-6):
                        rows.append((*data, np.float32(final)))
                        break
                scene.reset(settled_q, target, settled_pos, settled_quat)
            if not rod or refinement == 7:
                break
            target = _refine_rod(scene, settled_q, target, settled_pos, settled_quat, rng)
            scene.reset(settled_q, target, settled_pos, settled_quat)
            scene.step(102)
        if len(rows) == specs.GRASP_VARIANTS:
            return rows
    raise RuntimeError(f"{specs.TASK_NAMES[scene.task_id]} asset {scene.asset_id}: "
                       f"settled {len(rows)} of {specs.GRASP_VARIANTS} grasps")


_BANK_SHAPES = {
    "q_hand": (specs.ACTION_DIM,),
    "q_target": (specs.ACTION_DIM,),
    "obj_pos_palm": (3,),
    "obj_quat_palm": (4,),
    "palm_contact_force_n": (),
}
_BANK_AXES = (specs.NUM_TASKS, specs.ASSETS_PER_TASK, specs.GRASP_VARIANTS)


def build_initial_grasps_v2(out_path: Path = DEFAULT_ASSET_DIR / BANK_FILENAME) -> dict[str, np.ndarray]:
    """Simulate and replay 480 independent resets under gravity before saving to a V3-owned path."""
    out_path = _assert_v3_writable_asset_path(Path(out_path))
    bank = {key: np.empty(_BANK_AXES + shape, dtype=np.float32)
            for key, shape in _BANK_SHAPES.items()}
    for task in range(specs.NUM_TASKS):
        for asset in range(specs.ASSETS_PER_TASK):
            scene = _GraspScene(task, asset)
            rng = np.random.default_rng([specs.MASTER_SEED_V3, task, asset])
            rows = _search_grasps(scene, rng)
            for key, values in zip(bank, zip(*rows)):
                bank[key][task, asset] = values
            print(f"{specs.TASK_NAMES[task]} {asset:02d}: {len(rows)} verified resets", flush=True)
    _atomic_write_npz(out_path, bank)
    return bank


def load_initial_grasps_v2(path: Path = DEFAULT_ASSET_DIR / BANK_FILENAME) -> dict[str, np.ndarray]:
    """Load and validate the shared, pickle-free float32 reset tensor contract."""
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(_BANK_SHAPES):
            raise ValueError(f"Unexpected initial grasp keys in {path}")
        bank = dict(archive)
    for key, tail in _BANK_SHAPES.items():
        rows = bank[key]
        if rows.dtype != np.float32 or rows.shape != _BANK_AXES + tail or not np.isfinite(rows).all():
            raise ValueError(f"Invalid initial grasp tensor {key} in {path}")
    if not np.allclose(np.linalg.norm(bank["obj_quat_palm"], axis=-1), 1, atol=1e-5):
        raise ValueError(f"Invalid initial grasp quaternions in {path}")
    return bank


if __name__ == "__main__":
    build_all_usd_assets_v2()
    build_initial_grasps_v2()
