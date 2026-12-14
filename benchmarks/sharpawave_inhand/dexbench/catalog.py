"""Frozen tasks, physical descriptors, and collision-asset slots."""

import hashlib
import json
from operator import index
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .specs import (
    ALL_TASK_ASSETS, ASSETS_PER_TASK, AXIAL_ANGLE_BOUNDS_V3, CAL_PER_TASK, CAL_TIER_COUNTS,
    HOLDOUT_PER_TASK, MASTER_SEED_V3, NUM_TASKS, PLANAR_ANGLE_BOUNDS_V3,
    RAW_TASK_COLS, SCHEMA_V3, TASK_AXIAL_ROLL, TASK_FINGERTIP_LIFT, TASK_INHAND_TRANSLATE,
    TASK_NAMES, TASK_PLANAR_SPIN, TASK_POLY_REORIENT, TASK_SHARED_PREFIX, TASK_SPECIFIC_COLUMNS,
    TIER_NAMES, TRAIN_POOL_SIZE_1M, TRAIN_SPLIT_COUNTS, TRAIN_SPLIT_COUNTS_1M, TRAIN_TIER_FRACTIONS,
    TRANSLATE_CALIBRATION_PRESETS, TRANSLATE_SHIFT_BOUNDS_V2, TRANSLATE_XY_TOL_M,
)
from .symmetry import (
    canonicalize_goal_rotmat_np, get_covering_angle_rad,
    get_rotvec_half_widths, get_symmetry_group_matrices, sample_haar_quats_in_norm_band,
    symmetry_geodesic_distance_np,
)


_ASSETS = ALL_TASK_ASSETS
_GEOMETRY_COLS = (
    ("shape_id", "sym_group_id", "lx_m", "ly_m", "lz_m"),
    ("rod_type", "length_m", "shaft_radius_m", "end_radius_m"),
    ("roller_type", "outer_radius_m", "core_radius_m", "length_m"),
    ("shape_id", "lx_m", "ly_m", "lz_m"),
    ("shape_id", "sym_group_id", "lx_m", "ly_m", "lz_m"),
)
_DIMENSION_AXES = ("lx_m", "ly_m", "lz_m")
_ASSET_GEOMETRY = tuple(
    np.array([
        [asset.dims_m[_DIMENSION_AXES.index(name)] if name in _DIMENSION_AXES else getattr(asset, name)
         for name in names]
        for asset in assets
    ], dtype=np.float32)
    for names, assets in zip(_GEOMETRY_COLS, _ASSETS)
)
_MASS_SCALE_FIELDS = ("volume_m3", "nominal_mass_kg", "nominal_mass_kg", "volume_m3", "volume_m3")
_MASS_SCALES = tuple(
    np.array([getattr(asset, field) for asset in assets])
    for field, assets in zip(_MASS_SCALE_FIELDS, _ASSETS)
)
_ROW_COLUMNS = {
    task: {name: col for col, name in enumerate(TASK_SHARED_PREFIX + names)}
    for task, names in TASK_SPECIFIC_COLUMNS.items()
}
_ORIENTATION_TASKS = (TASK_POLY_REORIENT, TASK_FINGERTIP_LIFT)
_GOAL_NAMES = tuple(f"goal_q{axis}" for axis in "wxyz")
_FEATURE_COLS = (
    _DIMENSION_AXES,
    ("length_m", "shaft_radius_m", "end_radius_m", "signed_com_frac", "target_angle_rad"),
    ("outer_radius_m", "core_radius_m", "length_m", "signed_com_frac", "target_angle_rad"),
    (*_DIMENSION_AXES, "init_dx_m", "init_dy_m", "goal_dx_m", "goal_dy_m"),
    (*_DIMENSION_AXES, "target_lift_z_m"),
)
_NUM_TYPES = tuple(int(geometry[:, 0].max()) + 1 for geometry in _ASSET_GEOMETRY)
_PHYSICAL_PREFIX = ("pitch_rad", "roll_rad", "mass_kg", "friction_mu")
_ATTITUDE_LIMITS = np.deg2rad((6.0, 14.0, 22.0))
_FRICTION_MIN = (0.75, 0.50, 0.35)
_FRICTION_MAX = 1.40
_ROTATION_BANDS = {
    TASK_POLY_REORIENT: ((0.22, 0.45), (0.45, 0.72), (0.72, 0.96)),
    TASK_FINGERTIP_LIFT: ((0.05, 0.22), (0.22, 0.48), (0.48, 0.78)),
}
_POLY_MIN_ANGLE = 0.25
_TARGET_ANGLE_BOUNDS = {
    TASK_PLANAR_SPIN: PLANAR_ANGLE_BOUNDS_V3,
    TASK_AXIAL_ROLL: AXIAL_ANGLE_BOUNDS_V3,
}
_COM_LIMITS = {
    TASK_PLANAR_SPIN: (0.04, 0.10, 0.16),
    TASK_AXIAL_ROLL: (0.04, 0.09, 0.14),
}
_WORKSPACE_XY = np.array([0.018, 0.020])
_SHIFT_BOUNDS = TRANSLATE_SHIFT_BOUNDS_V2
_LIFT_BOUNDS = ((0.0065, 0.0105), (0.0105, 0.0170), (0.0170, 0.0240))
_ROD_MASS_BOUNDS = ((0.85, 1.20), (0.75, 1.35), (0.70, 1.50))
_MASS_BOUNDS = (
    ((400, 1100), (380, 1450), (350, 1750)),
    _ROD_MASS_BOUNDS,
    _ROD_MASS_BOUNDS,
    ((400, 1600),) * 3,
    ((380, 1450),) * 3,
)

_SPLITS = {
    "train": (TRAIN_SPLIT_COUNTS, TRAIN_TIER_FRACTIONS),
    "calibration": ((CAL_PER_TASK,) * NUM_TASKS, tuple(c / CAL_PER_TASK for c in CAL_TIER_COUNTS)),
    "holdout": ((HOLDOUT_PER_TASK,) * NUM_TASKS, (0.0, 0.0, 1.0)),
}
_SLOT_NAMES = ("poly", "planar", "axial", "translate", "lift")


def _columns(task: int, names: tuple[str, ...]) -> list[int]:
    return [_ROW_COLUMNS[task][name] for name in names]


def _apportion_tiers(counts: tuple[int, ...], fractions: np.ndarray) -> np.ndarray:
    """Round split totals by largest remainder while keeping family quotas close."""
    quotas = np.asarray(counts)[:, None] * fractions
    totals = sum(counts) * fractions
    target = np.floor(totals).astype(np.int64)
    priority = np.argsort(-(totals - target), kind="stable")
    target[priority[:sum(counts) - int(target.sum())]] += 1

    allocation = np.floor(quotas).astype(np.int64)
    remaining = target - allocation.sum(axis=0)
    unfilled = np.asarray(counts) - allocation.sum(axis=1)
    while unfilled.any():
        available = (unfilled[:, None] > 0) & (remaining > 0)
        task, tier = np.unravel_index(np.where(available, quotas - allocation, -np.inf).argmax(), quotas.shape)
        allocation[task, tier] += 1
        unfilled[task] -= 1
        remaining[tier] -= 1
    return allocation


def _stored_orientation_goals(
    task: int, tier: int, sym_ids: np.ndarray, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    quats = np.empty((len(sym_ids), 4), dtype=np.float32)
    distances = np.empty(len(sym_ids), dtype=np.float32)
    difficulty = np.empty_like(distances)
    norm_lo, norm_hi = _ROTATION_BANDS[task][tier]
    for group_id in np.unique(sym_ids):
        pending = np.flatnonzero(sym_ids == group_id)
        covering = get_covering_angle_rad(group_id)
        min_angle = _POLY_MIN_ANGLE if task == TASK_POLY_REORIENT else 0.0
        lo = max(norm_lo, min_angle / covering)
        while pending.size:
            ids = sym_ids[pending]
            samples, _ = sample_haar_quats_in_norm_band(len(ids), ids, lo, norm_hi, rng)
            stored = samples.astype(np.float32)
            identity = np.broadcast_to((1.0, 0.0, 0.0, 0.0), stored.shape)
            measured = symmetry_geodesic_distance_np(identity, stored, ids)
            angles = measured.astype(np.float32)
            norms = measured / covering
            stored_norms = norms.astype(np.float32)
            accepted = (
                (measured >= min_angle) & (angles >= min_angle)
                & (norms >= lo) & (norms <= norm_hi)
                & (stored_norms.astype(np.float64) >= norm_lo)
                & (stored_norms.astype(np.float64) <= norm_hi)
            )
            selected = pending[accepted]
            quats[selected], distances[selected], difficulty[selected] = (
                stored[accepted], angles[accepted], stored_norms[accepted]
            )
            pending = pending[~accepted]
    return quats, distances, difficulty


def _translation_goals(
    n: int,
    tier: int,
    rng: np.random.Generator,
    *,
    shift_bounds: tuple[tuple[float, float], ...] = _SHIFT_BOUNDS,
    xy_tol_m: float = TRANSLATE_XY_TOL_M,
) -> np.ndarray:
    lo, hi = shift_bounds[tier]
    result = np.empty((n, 5), dtype=np.float32)
    pending = np.arange(n)
    while pending.size:
        endpoints = rng.uniform(-_WORKSPACE_XY, _WORKSPACE_XY, size=(len(pending), 2, 2)).astype(np.float32)
        start, goal = endpoints.astype(np.float64).transpose(1, 0, 2)
        shift = np.linalg.norm(goal - start, axis=1)
        stored_shift = shift.astype(np.float32).astype(np.float64)
        accepted = (
            (np.abs(endpoints.astype(np.float64)) <= _WORKSPACE_XY).all(axis=(1, 2))
            & (shift > max(lo, xy_tol_m)) & (shift < hi)
            & (stored_shift > lo) & (stored_shift < hi)
        )
        result[pending[accepted]] = np.column_stack((start[accepted], goal[accepted], shift[accepted]))
        pending = pending[~accepted]
    return result


def _generate_family_tier(
    task: int,
    tier: int,
    rows: np.ndarray,
    rng: np.random.Generator,
    *,
    translate_shift_bounds: tuple[tuple[float, float], ...] = _SHIFT_BOUNDS,
    translate_xy_tol_m: float = TRANSLATE_XY_TOL_M,
) -> None:
    n = len(rows)
    order = rng.permutation(len(_ASSETS[task]))
    assets = rng.permutation(np.resize(order, n))
    mass = rng.uniform(*_MASS_BOUNDS[task][tier], size=n) * _MASS_SCALES[task][assets]
    attitude = rng.uniform(-_ATTITUDE_LIMITS[tier], _ATTITUDE_LIMITS[tier], size=(n, 2))
    friction = rng.uniform(_FRICTION_MIN[tier], _FRICTION_MAX, size=n)
    rows[:, :len(TASK_SHARED_PREFIX)] = np.column_stack((
        np.full(n, task), assets, np.full(n, tier), attitude, mass, friction,
    ))
    geometry = _ASSET_GEOMETRY[task][assets]
    rows[:, _columns(task, _GEOMETRY_COLS[task])] = geometry

    if task in _COM_LIMITS:
        limit = _COM_LIMITS[task][tier]
        angle_bounds = _TARGET_ANGLE_BOUNDS[task][tier]
        names = ("signed_com_frac", "target_angle_rad")
        rows[:, _columns(task, names)] = np.column_stack((
            rng.uniform(-limit, limit, size=n), rng.uniform(*angle_bounds, size=n),
        ))
    elif task == TASK_INHAND_TRANSLATE:
        names = ("init_dx_m", "init_dy_m", "goal_dx_m", "goal_dy_m", "shift_dist_m")
        rows[:, _columns(task, names)] = _translation_goals(
            n, tier, rng, shift_bounds=translate_shift_bounds, xy_tol_m=translate_xy_tol_m,
        )
    elif task == TASK_FINGERTIP_LIFT:
        rows[:, _ROW_COLUMNS[task]["target_lift_z_m"]] = rng.uniform(*_LIFT_BOUNDS[tier], size=n)

    if task in _ORIENTATION_TASKS:
        ids = rows[:, _ROW_COLUMNS[task]["sym_group_id"]].astype(np.int64)
        quats, distances, difficulty = _stored_orientation_goals(task, tier, ids, rng)
        rows[:, _columns(task, _GOAL_NAMES)] = quats
        rows[:, _ROW_COLUMNS[task]["init_sym_rad"]] = distances
        if "norm_difficulty" in _ROW_COLUMNS[task]:
            rows[:, _ROW_COLUMNS[task]["norm_difficulty"]] = difficulty


def generate_split_tasks_v3(
    counts_per_task: tuple[int, ...],
    tier_fractions: tuple[float, float, float],
    seed: int,
    *,
    translate_preset: str = "v2_baseline",
) -> np.ndarray:
    """Generate float32 rows in family and tier order from isolated RNG streams."""
    if translate_preset not in TRANSLATE_CALIBRATION_PRESETS:
        raise ValueError(f"Unknown translate_preset {translate_preset!r}")
    translate_xy_tol_m, translate_shift_bounds = TRANSLATE_CALIBRATION_PRESETS[translate_preset]
    counts = tuple(index(count) for count in counts_per_task)
    if len(counts) != NUM_TASKS or any(count < 0 for count in counts):
        raise ValueError(f"Expected {NUM_TASKS} nonnegative task counts")
    fractions = np.asarray(tier_fractions, dtype=np.float64)
    if (fractions.shape != (len(TIER_NAMES),) or not np.all(np.isfinite(fractions))
            or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1.0, rtol=0, atol=1e-12)):
        raise ValueError("Expected three nonnegative tier fractions that sum to one")
    allocation = _apportion_tiers(counts, fractions / fractions.sum())
    tasks = np.zeros((sum(counts), RAW_TASK_COLS), dtype=np.float32)
    start = 0
    for task, sequence in enumerate(np.random.SeedSequence(seed).spawn(NUM_TASKS)):
        for tier, tier_seed in enumerate(sequence.spawn(len(TIER_NAMES))):
            end = start + allocation[task, tier]
            if end > start:
                _generate_family_tier(
                    task, tier, tasks[start:end], np.random.default_rng(tier_seed),
                    translate_shift_bounds=translate_shift_bounds,
                    translate_xy_tol_m=translate_xy_tol_m,
                )
            start = end
    return tasks


def freeze_catalog_v3(
    root: Path = Path("catalog_v3_1m"),
    *,
    train_counts_per_task: tuple[int, ...] | None = TRAIN_SPLIT_COUNTS_1M,
    translate_preset: str = "v2_baseline",
) -> dict:
    """Write all splits and record the SHA-256 of each complete NPY file."""
    if translate_preset not in TRANSLATE_CALIBRATION_PRESETS:
        raise ValueError(f"Unknown translate_preset {translate_preset!r}")
    translate_xy_tol_m, translate_shift_bounds = TRANSLATE_CALIBRATION_PRESETS[translate_preset]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": SCHEMA_V3,
        "master_seed": MASTER_SEED_V3,
        "task_names": list(TASK_NAMES),
        "tier_names": list(TIER_NAMES),
        "planar_angle_bounds_rad": [list(b) for b in PLANAR_ANGLE_BOUNDS_V3],
        "axial_angle_bounds_rad": [list(b) for b in AXIAL_ANGLE_BOUNDS_V3],
        "translate_preset": translate_preset,
        "translate_xy_tol_m": translate_xy_tol_m,
        "translate_shift_bounds_m": [list(b) for b in translate_shift_bounds],
        "raw_columns": {
            name: list(TASK_SHARED_PREFIX + TASK_SPECIFIC_COLUMNS[task])
            for task, name in enumerate(TASK_NAMES)
        },
        "splits": {},
    }
    for offset, (split, (default_counts, fractions)) in enumerate(_SPLITS.items()):
        counts = (
            tuple(index(c) for c in train_counts_per_task)
            if split == "train" and train_counts_per_task is not None
            else default_counts
        )
        seed = MASTER_SEED_V3 + offset
        tasks = generate_split_tasks_v3(counts, fractions, seed, translate_preset=translate_preset)
        path = root / f"{split}_tasks.npy"
        np.save(path, tasks, allow_pickle=False)
        tier_counts = np.zeros((NUM_TASKS, len(TIER_NAMES)), dtype=np.int64)
        np.add.at(tier_counts, (tasks[:, 0].astype(np.int64), tasks[:, 2].astype(np.int64)), 1)
        meta["splits"][split] = {
            "file": path.name,
            "seed": seed,
            "counts_per_task": list(counts),
            "tier_fractions": list(fractions),
            "tier_counts_per_task": tier_counts.tolist(),
            "shape": list(tasks.shape),
            "dtype": str(tasks.dtype),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sealed": split == "holdout",
        }
    (root / "catalog_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def default_catalog_dir_v3(
    translate_preset: str = "v2_baseline",
    train_pool_size: int = TRAIN_POOL_SIZE_1M,
) -> Path:
    """Return a preset-isolated default catalog directory path."""
    if translate_preset not in TRANSLATE_CALIBRATION_PRESETS:
        raise ValueError(f"Unknown translate_preset {translate_preset!r}")
    pool_tag = "1m" if int(train_pool_size) == TRAIN_POOL_SIZE_1M else "65k"
    if translate_preset == "v2_baseline":
        return Path(f"catalog_v3_{pool_tag}")
    return Path(f"catalog_v3_{pool_tag}_{translate_preset}")


def load_catalog_meta_v3(root: Path = Path("catalog_v3_1m")) -> dict:
    """Load and validate catalog_meta.json schema and translation preset metadata."""
    meta_path = Path(root) / "catalog_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing V3 catalog metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA_V3:
        raise ValueError(f"Expected catalog schema {SCHEMA_V3!r}, got {meta.get('schema')!r} in {meta_path}")
    preset = meta.get("translate_preset")
    if preset not in TRANSLATE_CALIBRATION_PRESETS:
        raise ValueError(f"Invalid translate_preset {preset!r} in {meta_path}")
    expected_tol, expected_bounds = TRANSLATE_CALIBRATION_PRESETS[preset]
    recorded_tol = float(meta.get("translate_xy_tol_m", -1.0))
    if abs(recorded_tol - expected_tol) > 1e-9:
        raise ValueError(
            f"Catalog {meta_path} translate_xy_tol_m={recorded_tol} disagrees with preset {preset!r} ({expected_tol})"
        )
    recorded_bounds = meta.get("translate_shift_bounds_m")
    if recorded_bounds != [list(b) for b in expected_bounds]:
        raise ValueError(
            f"Catalog {meta_path} translate_shift_bounds_m={recorded_bounds} disagrees with preset {preset!r}"
        )
    return meta


def load_tasks_v3(
    root: Path = Path("catalog_v3_1m"),
    split: str = "train",
    *,
    passive: bool = False,
    verify_hash: bool = True,
) -> np.ndarray:
    if split not in _SPLITS:
        raise ValueError(f"Unknown catalog split {split!r}")
    if split == "holdout" and passive is not True:
        raise ValueError("The sealed holdout requires passive=True")
    root = Path(root)
    meta = load_catalog_meta_v3(root)
    splits = meta.get("splits") or {}
    if split not in splits:
        raise ValueError(f"Split {split!r} missing from {root / 'catalog_meta.json'}")
    info = splits[split]
    path = root / f"{split}_tasks.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing catalog split file: {path}")
    if verify_hash:
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_sha = info.get("sha256")
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {path}: expected {expected_sha}, got {actual_sha}"
            )
    tasks = np.load(path, allow_pickle=False)
    if list(tasks.shape) != list(info.get("shape", [])):
        raise ValueError(f"Shape mismatch for {path}: expected {info.get('shape')}, got {list(tasks.shape)}")
    if str(tasks.dtype) != str(info.get("dtype")):
        raise ValueError(f"Dtype mismatch for {path}: expected {info.get('dtype')}, got {tasks.dtype}")
    return tasks


def _canonical_feature_goals(task: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = rows[:, _ROW_COLUMNS[task]["sym_group_id"]]
    rotations, vectors = canonicalize_goal_rotmat_np(rows[:, _columns(task, _GOAL_NAMES)], ids)
    # Right-equivalent quaternions can be rounded independently on storage.
    # Coalesce matching orbits, including ties on the canonical cell boundary.
    tolerance = 8 * np.finfo(np.result_type(rows.dtype, np.float32)).eps
    for group_id in np.unique(ids):
        subset = np.flatnonzero(ids == group_id)
        coordinates, first, inverse = np.unique(
            rotations[subset].reshape(-1, 9), axis=0, return_index=True, return_inverse=True,
        )
        size = len(coordinates)
        if size < 2:
            continue
        tree = cKDTree(coordinates)
        edges = [tree.query_pairs(tolerance, output_type="ndarray")]
        for symmetry in get_symmetry_group_matrices(int(group_id))[1:]:
            equivalent = (coordinates.reshape(-1, 3, 3) @ symmetry).reshape(-1, 9)
            _, neighbors = tree.query(equivalent, distance_upper_bound=tolerance)
            matched = neighbors < size
            edges.append(np.column_stack((np.flatnonzero(matched), neighbors[matched])))
        links = np.concatenate(edges)
        if len(links):
            graph = csr_matrix((np.ones(len(links), dtype=bool), tuple(links.T)), shape=(size, size))
            count, labels = connected_components(graph, directed=False)
            representatives = np.full(count, size)
            np.minimum.at(representatives, labels, np.arange(size))
            source = subset[first[representatives[labels[inverse.ravel()]]]]
            rotations[subset], vectors[subset] = rotations[source], vectors[source]
    return rotations, vectors


def extract_effective_task_features_v2(tasks: np.ndarray, task_id: int) -> np.ndarray:
    if task_id not in TASK_SPECIFIC_COLUMNS:
        raise ValueError(f"Unknown task_id {task_id}")
    rows = tasks[tasks[:, 0] == task_id]
    type_col = _ROW_COLUMNS[task_id][_GEOMETRY_COLS[task_id][0]]
    types = np.eye(_NUM_TYPES[task_id], dtype=np.float32)[rows[:, type_col].astype(np.int64)]
    physical = rows[:, _columns(task_id, _PHYSICAL_PREFIX + _FEATURE_COLS[task_id])]
    parts = [types, physical]
    if task_id in _ORIENTATION_TASKS:
        rotations, _ = _canonical_feature_goals(task_id, rows)
        parts.extend((rotations[:, :, 0], rotations[:, :, 1]))
    return np.column_stack(parts).astype(np.float32)


def env_slot_signature_v3(num_envs: int) -> dict[str, np.ndarray]:
    count = index(num_envs)
    if count < 0:
        raise ValueError("num_envs must be nonnegative")
    slots = np.arange(count, dtype=np.int64)
    strides = (1, 5, 7, 5, 7)
    offsets = (0, 1, 2, 4, 5)
    return {
        name: (stride * slots + offset) % ASSETS_PER_TASK
        for name, stride, offset in zip(_SLOT_NAMES, strides, offsets)
    }
