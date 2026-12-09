"""Frozen tasks, physical sampler descriptors, and collision-asset routing."""

from collections import Counter, defaultdict, deque
from copy import deepcopy
import hashlib
import json
from operator import index
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch

from gist_baselines.base import TaskPool, TaskSampler, build_fourier_features
from gist_baselines.grid import GridSGSSampler
from gist_baselines.kernels import SGSKernel, kernel_probabilities, resolve_kernel
from gist_baselines.knn import KNNSGSSampler
from gist_baselines.plr import PLRSampler
from gist_baselines.registry import build_sampler

from .specs import (
    ALL_TASK_ASSETS, ASSETS_PER_TASK, AXIAL_ANGLE_BOUNDS_V3, CAL_PER_TASK, CAL_TIER_COUNTS,
    HOLDOUT_PER_TASK, MASTER_SEED_V3, NUM_TASKS, ORDERED_METHODS, PLANAR_ANGLE_BOUNDS_V3,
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
_EFFECTIVE_DIMS = tuple(
    num_types + len(_PHYSICAL_PREFIX) + len(names) + 6 * (task in _ORIENTATION_TASKS)
    for task, (num_types, names) in enumerate(zip(_NUM_TYPES, _FEATURE_COLS))
)
_FEATURE_STARTS = np.cumsum((0, *_EFFECTIVE_DIMS)) + NUM_TASKS
_FOURIER_FREQS = (1.0, 2.0)
GRID_CONTINUOUS_BINS = 8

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


def _catalog_rows(tasks: np.ndarray) -> np.ndarray:
    rows = np.asarray(tasks, dtype=np.float32)
    if (rows.ndim != 2 or rows.shape[1] != RAW_TASK_COLS or not len(rows)
            or not np.isin(rows[:, 0], np.arange(NUM_TASKS)).all()):
        raise ValueError(f"Expected nonempty (N, {RAW_TASK_COLS}) task rows with valid task IDs")
    return rows


def build_dexbench_pool_v3(tasks: np.ndarray) -> TaskPool:
    rows = _catalog_rows(tasks)
    skills = rows[:, 0].astype(np.int64)
    fourier_repeats = 2 * len(_FOURIER_FREQS)
    raw = np.zeros((len(rows), _FEATURE_STARTS[-1]), dtype=np.float32)
    features = np.zeros((len(rows), NUM_TASKS + (1 + fourier_repeats) * sum(_EFFECTIVE_DIMS)), dtype=np.float32)
    raw[np.arange(len(rows)), skills] = 1
    features[:, :NUM_TASKS] = raw[:, :NUM_TASKS]

    start = NUM_TASKS
    for task, dim in enumerate(_EFFECTIVE_DIMS):
        active = skills == task
        if active.any():
            physical = extract_effective_task_features_v2(rows, task)
            raw[active, _FEATURE_STARTS[task]:_FEATURE_STARTS[task + 1]] = physical
            encoded, meta = build_fourier_features(physical, freqs=_FOURIER_FREQS)
            used = np.concatenate((np.ones(dim, dtype=bool), np.tile(meta["nonconstant"], fourier_repeats)))
            features[np.ix_(active, start + np.flatnonzero(used))] = encoded
        start += (1 + fourier_repeats) * dim

    bounds = tuple((float(lo), float(hi) if hi > lo else float(lo) + 1) for lo, hi in zip(raw.min(0), raw.max(0)))
    return TaskPool(raw_features=raw, features=features, bounds=bounds)


class _BlockSGSSampler(TaskSampler):
    """Reuse local outcome estimators and normalize their SGS weights over all rows."""

    def __init__(self, tasks: np.ndarray, seed: int, kernel: str | SGSKernel) -> None:
        super().__init__(build_dexbench_pool_v3(tasks), seed)
        self.kernel = resolve_kernel(kernel)
        self._skill_ids = tasks[:, 0].astype(np.int64)
        self._rows_by_skill = {task: np.flatnonzero(self._skill_ids == task) for task in range(NUM_TASKS)
                               if np.any(self._skill_ids == task)}
        self._local_ids = np.empty(self.n, dtype=np.int64)
        for rows in self._rows_by_skill.values():
            self._local_ids[rows] = np.arange(len(rows))
        self._blocks: dict[int, TaskSampler] = {}

    def predicted_rates(self) -> np.ndarray:
        rates = np.empty(self.n, dtype=np.float64)
        for task, rows in self._rows_by_skill.items():
            rates[rows] = self._blocks[task].predicted_rates()
        return rates

    def record(self, task_ids: np.ndarray, successes: np.ndarray, *, update: int,
               scores: np.ndarray | None = None) -> None:
        ids, wins = self._record_base_counts(task_ids, successes)
        skills = self._skill_ids[ids]
        for task, block in self._blocks.items():
            mask = skills == task
            if mask.any():
                block.record(self._local_ids[ids[mask]], wins[mask], update=update)

    def step_update(self, update: int) -> dict:
        start = monotonic()
        self.current_update = int(update)
        for block in self._blocks.values():
            block.step_update(update)
        self._set_probabilities(kernel_probabilities(self.predicted_rates(), self.kernel))
        self.last_update_wall_s = monotonic() - start
        return self.diagnostics()

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["blocks"] = {task: block.state_dict() for task, block in self._blocks.items()}
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        for task, block in self._blocks.items():
            block.load_state_dict(state["blocks"][task])


def _grid_pool(task: int, rows: np.ndarray) -> tuple[TaskPool, tuple[int, ...]]:
    asset_ids = rows[:, 1].astype(np.int64)
    cols = _ROW_COLUMNS[task]
    tilt = float(_ATTITUDE_LIMITS[-1])
    mass_lo = min(lo for lo, _ in _MASS_BOUNDS[task])
    mass_hi = max(hi for _, hi in _MASS_BOUNDS[task])
    values = [
        asset_ids, rows[:, cols["pitch_rad"]], rows[:, cols["roll_rad"]],
        rows[:, cols["mass_kg"]] / _MASS_SCALES[task][asset_ids], rows[:, cols["friction_mu"]],
    ]
    bounds = [(0.0, float(len(_ASSETS[task]))), (-tilt, tilt), (-tilt, tilt),
              (mass_lo, mass_hi), (_FRICTION_MIN[-1], _FRICTION_MAX)]

    if task in _COM_LIMITS:
        limit = _COM_LIMITS[task][-1]
        angle_bounds = _TARGET_ANGLE_BOUNDS[task]
        values.extend((rows[:, cols["signed_com_frac"]], rows[:, cols["target_angle_rad"]]))
        bounds.extend(((-limit, limit), (angle_bounds[0][0], angle_bounds[-1][1])))
    elif task == TASK_INHAND_TRANSLATE:
        names = ("init_dx_m", "init_dy_m", "goal_dx_m", "goal_dy_m")
        values.extend(rows[:, _columns(task, names)].T)
        bounds.extend([(-float(limit), float(limit)) for limit in np.tile(_WORKSPACE_XY, 2)])
    elif task == TASK_FINGERTIP_LIFT:
        values.append(rows[:, cols["target_lift_z_m"]])
        bounds.append((_LIFT_BOUNDS[0][0], _LIFT_BOUNDS[-1][1]))

    if task in _ORIENTATION_TASKS:
        _, vectors = _canonical_feature_goals(task, rows)
        widths = get_rotvec_half_widths(rows[:, cols["sym_group_id"]])
        values.extend((vectors / widths).T)
        bounds.extend([(-1.0, 1.0)] * 3)

    bins = (len(_ASSETS[task]),) + (GRID_CONTINUOUS_BINS,) * (len(bounds) - 1)
    return TaskPool.from_raw(np.column_stack(values), bounds=bounds, freqs=()), bins


class BlockGridSGSSampler(_BlockSGSSampler):
    """Pool success histories in independent sparse physical grids per family."""

    method_name = "grid_sgs"

    def __init__(self, tasks: np.ndarray, seed: int, *, kernel: str | SGSKernel = "sharp") -> None:
        tasks = _catalog_rows(tasks)
        super().__init__(tasks, seed, kernel)
        self.cell_ids = np.empty(self.n, dtype=np.int32)
        self.n_active = 0
        self.total_grid_cells = 0
        for task, rows in self._rows_by_skill.items():
            local_pool, bins = _grid_pool(task, tasks[rows])
            block = GridSGSSampler(local_pool, seed, bins=bins, kernel=self.kernel)
            self._blocks[task] = block
            self.cell_ids[rows] = self.n_active + block.cell_ids
            self.n_active += block.n_active
            self.total_grid_cells += block.total_grid_cells


class BlockKNNSGSSampler(_BlockSGSSampler):
    """Query standardized, recency-weighted Euclidean neighbors within each skill."""

    method_name = "knn_sgs"

    def __init__(self, tasks: np.ndarray, seed: int, *, device: str = "cpu",
                 kernel: str | SGSKernel = "sharp", cold_updates: int = 1) -> None:
        super().__init__(_catalog_rows(tasks), seed, kernel)
        self.k = 32
        for task, rows in self._rows_by_skill.items():
            block = slice(_FEATURE_STARTS[task], _FEATURE_STARTS[task + 1])
            local_pool = TaskPool.from_raw(self.pool.raw_features[rows, block], freqs=())
            self._blocks[task] = KNNSGSSampler(
                local_pool, seed + task, k=self.k, kernel=self.kernel, device=device,
                tau=50.0, history_limit=100_000, max_anchors=16_384, query_chunk_size=8192,
                cold_updates=int(cold_updates),
            )


ANYMAL_EPS1E4_KERNEL = SGSKernel(
    target=0.66, concentration=5.0, temperature=2.0, epsilon=1e-4, uniform_floor=0.0,
)
VALID_PROTOCOLS = ("legacy_sharp", "bc_manip", "c_manip", "anymal_eps1e4")


def make_sampler_v3(
    method: str,
    tasks: np.ndarray,
    seed: int,
    device: str = "cpu",
    *,
    protocol: str = "legacy_sharp",
    warmup_updates: int | None = None,
) -> TaskSampler:
    if method not in ORDERED_METHODS:
        raise ValueError(f"Unknown sampler method {method!r}; expected one of {ORDERED_METHODS}")
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(f"Unknown sampler protocol {protocol!r}; expected one of {VALID_PROTOCOLS}")
    if protocol == "anymal_eps1e4":
        primary_kernel: str | SGSKernel = ANYMAL_EPS1E4_KERNEL
    elif protocol in ("bc_manip", "c_manip"):
        primary_kernel = "default"
    else:
        primary_kernel = "sharp"
    knn_cold = 1 if warmup_updates is None else int(warmup_updates)
    if method == "grid_sgs":
        return BlockGridSGSSampler(tasks, seed, kernel=primary_kernel)
    if method == "knn_sgs":
        return BlockKNNSGSSampler(tasks, seed, device=device, kernel=primary_kernel, cold_updates=knn_cold)
    pool = build_dexbench_pool_v3(tasks)
    if method in ("tabular_sgs_default", "tabular_sgs_sharp"):
        if method == "tabular_sgs_sharp" and protocol == "anymal_eps1e4":
            kernel: str | SGSKernel = ANYMAL_EPS1E4_KERNEL
        else:
            kernel = method.removeprefix("tabular_sgs_")
        sampler = build_sampler("tabular_sgs", pool, seed=seed, kernel=kernel, history=100)
        sampler.method_name = method
        return sampler
    return build_sampler(method, pool, seed=seed)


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


class BudgetRouterV3:
    """Route pool indices to environment slots with compatible collision assets."""

    _STATE_FIELDS = (
        "_steps", "requested_by_task_asset", "executed_by_task_asset",
        "credited_episodes_by_task_asset", "credited_wins_by_task_asset",
        "completed_episode_steps_by_task_asset", "realized_steps_by_task_asset",
        "_pending_by_key", "queue_dropped", "idle_masked_envs", "match_type_counts",
        "last_assignment_records",
    )

    def __init__(
        self, tasks: np.ndarray, num_envs: int, mode: str = "dynamic_budget", seed: int = 0,
        overflow_policy: str = "reassign_same_skill", queue_limit_per_asset: int = 128,
    ) -> None:
        if mode not in ("equal", "dynamic_budget"):
            raise ValueError(f"Unknown budget mode {mode!r}")
        if overflow_policy not in ("reassign_same_skill", "strict_mask_idle"):
            raise ValueError(f"Unknown overflow policy {overflow_policy!r}")
        self.queue_limit_per_asset = index(queue_limit_per_asset)
        if self.queue_limit_per_asset < 0:
            raise ValueError("queue_limit_per_asset must be nonnegative")
        rows = _catalog_rows(tasks)
        self.mode = mode
        self.overflow_policy = overflow_policy
        self.rng = np.random.default_rng(seed)
        signatures = env_slot_signature_v3(num_envs)
        self._slots = np.column_stack([signatures[name] for name in _SLOT_NAMES])
        self._task_assets = rows[:, :2].astype(np.int64)
        self._asset_counts = np.array([len(assets) for assets in _ASSETS])
        self._validate_task_assets(*rows[:, :2].T)
        self._row_keys = list(map(tuple, self._task_assets))
        groups = defaultdict(list)
        for pos, key in enumerate(self._row_keys):
            groups[key].append(pos)
        self._group_rows = {key: np.asarray(ids, dtype=np.int64) for key, ids in groups.items()}
        self._steps = np.zeros(NUM_TASKS, dtype=np.int64)
        table_shape = (NUM_TASKS, int(self._asset_counts.max()))
        self.requested_by_task_asset = np.zeros(table_shape, dtype=np.int64)
        self.executed_by_task_asset = np.zeros(table_shape, dtype=np.int64)
        self.credited_episodes_by_task_asset = np.zeros(table_shape, dtype=np.int64)
        self.credited_wins_by_task_asset = np.zeros(table_shape, dtype=np.int64)
        self.completed_episode_steps_by_task_asset = np.zeros(table_shape, dtype=np.int64)
        self.realized_steps_by_task_asset = np.zeros(table_shape, dtype=np.int64)
        self._pending_by_key: dict[tuple[int, int], deque[int]] = defaultdict(deque)
        self.queue_dropped = 0
        self.idle_masked_envs = 0
        self.match_type_counts = Counter({
            match: 0 for match in ("queued_exact", "exact_immediate", "reassigned_same_skill_diff_asset",
                                   "fallback_other_skill", "idle_masked")
        })
        self.last_assignment_records: list[dict] = []

    def _compatible_draws(self, groups: dict, probs: np.ndarray, result: np.ndarray) -> None:
        for key, positions in groups.items():
            rows = self._group_rows[key]
            weights = probs[rows]
            total = weights.sum()
            result[positions] = self.rng.choice(rows, size=len(positions), p=weights / total if total else None)

    def _dynamic_matches(
        self, slots: np.ndarray, proposals: np.ndarray, requested: np.ndarray,
        result: np.ndarray, matches: list[str], probs: np.ndarray,
    ) -> None:
        by_asset = defaultdict(deque)
        by_skill = [deque() for _ in range(NUM_TASKS)]
        for position in self.rng.permutation(len(slots)):
            for skill, asset in enumerate(slots[position]):
                key = (skill, asset)
                if key in self._group_rows:
                    by_asset[key].append(position)
                    by_skill[skill].append(position)

        claimed = np.zeros(len(slots), dtype=bool)

        def next_free(queue: deque) -> int | None:
            while queue:
                position = queue.popleft()
                if not claimed[position]:
                    claimed[position] = True
                    return position
            return None

        for key, pending in tuple(self._pending_by_key.items()):
            while pending:
                position = next_free(by_asset[key])
                if position is None:
                    break
                requested[position] = result[position] = pending.popleft()
                matches[position] = "queued_exact"
            if not pending:
                del self._pending_by_key[key]

        unmatched = []
        for row_id in proposals:
            key = self._row_keys[row_id]
            position = next_free(by_asset[key])
            if position is None:
                unmatched.append(row_id)
                pending = self._pending_by_key[key]
                if len(pending) < self.queue_limit_per_asset:
                    pending.append(row_id)
                else:
                    self.queue_dropped += 1
            else:
                requested[position] = result[position] = row_id
                matches[position] = "exact_immediate"

        if self.overflow_policy == "strict_mask_idle":
            free = np.flatnonzero(~claimed)
            requested[free] = unmatched[:len(free)]
            self.idle_masked_envs += len(free)
            return

        groups = defaultdict(list)
        other_skill = []
        for row_id in unmatched:
            skill, _ = self._row_keys[row_id]
            position = next_free(by_skill[skill])
            if position is None:
                other_skill.append(row_id)
            else:
                requested[position] = row_id
                matches[position] = "reassigned_same_skill_diff_asset"
                groups[skill, slots[position, skill]].append(position)

        # A sparse pool may have no compatible asset for the proposed skill.
        if not claimed.all():
            skill_weights = np.bincount(self._task_assets[:, 0], weights=probs, minlength=NUM_TASKS)
            for position, row_id in zip(np.flatnonzero(~claimed), other_skill):
                compatible = [skill for skill, asset in enumerate(slots[position]) if (skill, asset) in self._group_rows]
                weights = skill_weights[compatible]
                total = weights.sum()
                skill = self.rng.choice(compatible, p=weights / total if total else None)
                requested[position] = row_id
                matches[position] = "fallback_other_skill"
                groups[skill, slots[position, skill]].append(position)
        self._compatible_draws(groups, probs, result)

    def assign_env_tasks(self, env_ids: np.ndarray, sampler: TaskSampler) -> np.ndarray:
        """Assign only the resetting environments and retain one record per reset slot."""
        ids = np.asarray(env_ids, dtype=np.int64)
        if ids.ndim != 1 or np.any((ids < 0) | (ids >= len(self._slots))) or len(np.unique(ids)) != len(ids):
            raise ValueError("Expected a one-dimensional array of distinct valid environment IDs")
        if sampler.n != len(self._row_keys):
            raise ValueError("Sampler and router must use the same task pool")
        result = np.full(len(ids), -1, dtype=np.int64)
        if not len(ids):
            self.last_assignment_records = []
            return result
        slots = self._slots[ids]
        probs = sampler.probabilities()
        plr = sampler if isinstance(sampler, PLRSampler) else None
        if self.mode == "equal":
            groups = defaultdict(list)
            # Rotate the fixed skill order every asset cycle to cover every family and asset pair.
            fixed_skills = (ids + ids // ASSETS_PER_TASK) % NUM_TASKS
            for position, skill in enumerate(fixed_skills):
                key = (skill, slots[position, skill])
                if key not in self._group_rows:
                    raise ValueError(f"No pool rows for environment {ids[position]} and its fixed skill {skill}")
                groups[key].append(position)
            self._compatible_draws(groups, probs, result)
            requested = result
            np.add.at(self.requested_by_task_asset, tuple(self._task_assets[requested].T), 1)
            matches = ["exact_immediate"] * len(ids)
        else:
            if self.overflow_policy == "reassign_same_skill":
                for env, slot in zip(ids, slots):
                    if not any((skill, asset) in self._group_rows for skill, asset in enumerate(slot)):
                        raise ValueError(f"No compatible pool rows for environment {env}")
            previous_plr_steps = plr._last_sampled_step.copy() if plr is not None else None
            proposals = sampler.sample(len(ids))
            np.add.at(self.requested_by_task_asset, tuple(self._task_assets[proposals].T), 1)
            # Undo proposal accounting before applying the executed assignments below.
            np.subtract.at(sampler.sample_counts, proposals, 1)
            sampler.total_sampled -= len(proposals)
            if plr is not None:
                plr._step_clock -= len(proposals)
                plr._last_sampled_step[proposals] = previous_plr_steps[proposals]
            requested = np.full_like(result, -1)
            matches = ["idle_masked"] * len(ids)
            self._dynamic_matches(slots, proposals, requested, result, matches, probs)

        executed = result[result >= 0]
        np.add.at(sampler.sample_counts, executed, 1)
        sampler.total_sampled += len(executed)
        if plr is not None:
            plr._step_clock += len(executed)
            plr._last_sampled_step[executed] = plr._step_clock
        np.add.at(self.executed_by_task_asset, tuple(self._task_assets[executed].T), 1)
        self.match_type_counts.update(matches)
        records = []
        for env, req, exe, match in zip(ids, requested, result, matches):
            req_task, req_asset = self._row_keys[req] if req >= 0 else (-1, -1)
            exe_task, exe_asset = self._row_keys[exe] if exe >= 0 else (-1, -1)
            records.append({
                "env_id": int(env), "requested_config_id": int(req), "executed_config_id": int(exe),
                "requested_task_id": int(req_task), "requested_asset_id": int(req_asset),
                "executed_task_id": int(exe_task), "executed_asset_id": int(exe_asset), "match_type": match,
            })
        self.last_assignment_records = records
        return result

    def _validate_task_assets(self, skills: np.ndarray, assets: np.ndarray) -> None:
        if not np.isin(skills, np.arange(NUM_TASKS)).all():
            raise ValueError("Invalid task IDs")
        counts = self._asset_counts[skills.astype(np.int64)]
        if not np.all((assets >= 0) & (assets < counts) & (assets == np.floor(assets))):
            raise ValueError("Invalid asset IDs for task")

    def record_outcomes(
        self, executed_config_ids: np.ndarray, wins: np.ndarray, ep_steps: np.ndarray | None = None,
        *, count_steps: bool = True,
    ) -> None:
        """Credit executions and store episode lengths. Disable count_steps if steps are logged live."""
        ids = np.asarray(executed_config_ids)
        wins = np.asarray(wins, dtype=bool)
        if ids.shape != wins.shape or not np.all((ids >= -1) & (ids < len(self._row_keys)) & (ids == np.floor(ids))):
            raise ValueError("Expected matching wins and valid executed configuration IDs")
        valid = ids >= 0
        keys = tuple(self._task_assets[ids[valid].astype(np.int64)].T)
        if ep_steps is not None:
            steps = np.asarray(ep_steps)
            if steps.shape != ids.shape:
                raise ValueError("Expected one episode length per configuration ID")
            steps = steps[valid]
            if not np.all((steps >= 0) & np.isfinite(steps) & (steps == np.floor(steps))):
                raise ValueError("Expected nonnegative integer episode lengths")
            steps = steps.astype(np.int64)
            np.add.at(self.completed_episode_steps_by_task_asset, keys, steps)
            if count_steps:
                np.add.at(self.realized_steps_by_task_asset, keys, steps)
                np.add.at(self._steps, keys[0], steps)
        np.add.at(self.credited_episodes_by_task_asset, keys, 1)
        np.add.at(self.credited_wins_by_task_asset, keys, wins[valid])

    def record_steps_by_env(
        self, active_task_ids: np.ndarray, active_asset_ids: np.ndarray, enabled_mask: np.ndarray | None = None,
    ) -> None:
        """Record one step per enabled environment with its executed task and asset."""
        skills = np.asarray(active_task_ids)
        assets = np.asarray(active_asset_ids)
        if skills.shape != assets.shape:
            raise ValueError("Expected matching active task and asset IDs")
        if enabled_mask is not None:
            enabled = np.asarray(enabled_mask, dtype=bool)
            if enabled.shape != skills.shape:
                raise ValueError("Expected an enabled mask matching the active task IDs")
            skills, assets = skills[enabled], assets[enabled]
        self._validate_task_assets(skills, assets)
        self.record_steps(skills)
        np.add.at(self.realized_steps_by_task_asset, (skills.astype(np.int64), assets.astype(np.int64)), 1)

    def record_steps(self, active_task_ids: np.ndarray) -> None:
        ids = np.asarray(active_task_ids)
        if not np.isin(ids, np.arange(NUM_TASKS)).all():
            raise ValueError("Invalid active task IDs")
        self._steps += np.bincount(ids.astype(np.int64).ravel(), minlength=NUM_TASKS)

    def state_dict(self) -> dict:
        state = {field: getattr(self, field) for field in self._STATE_FIELDS}
        return deepcopy({"rng_state": self.rng.bit_generator.state, **state})

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng_state"]
        for field in self._STATE_FIELDS:
            setattr(self, field, deepcopy(state[field]))

    def summary(self) -> dict:
        """Report task steps and provenance tables indexed by task and asset ID."""
        pending = np.zeros_like(self.requested_by_task_asset)
        for key, queue in self._pending_by_key.items():
            pending[key] = len(queue)
        counts = self.match_type_counts
        reset_count = max(1, counts.total())
        exact = counts["exact_immediate"] + counts["queued_exact"]
        return {
            "realized_env_steps_by_task": self._steps.tolist(),
            "realized_step_share_by_task": (self._steps / max(1, self._steps.sum())).tolist(),
            "request_vs_execution": {
                "requested_by_task_asset": self.requested_by_task_asset.tolist(),
                "executed_by_task_asset": self.executed_by_task_asset.tolist(),
                "credited_episodes_by_task_asset": self.credited_episodes_by_task_asset.tolist(),
                "credited_wins_by_task_asset": self.credited_wins_by_task_asset.tolist(),
                "completed_episode_steps_by_task_asset": self.completed_episode_steps_by_task_asset.tolist(),
                "realized_steps_by_task_asset": self.realized_steps_by_task_asset.tolist(),
                "match_type_counts": dict(counts),
                "pending_queue_sizes": pending.tolist(),
                "queue_dropped": self.queue_dropped,
                "idle_masked_envs": self.idle_masked_envs,
                "exact_config_match_rate": exact / reset_count,
                "same_skill_match_rate": (exact + counts["reassigned_same_skill_diff_asset"]) / reset_count,
            },
        }
