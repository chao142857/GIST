"""Proper body symmetries, palm-frame transforms, and mass properties."""

from itertools import permutations, product
from operator import index

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .specs import (
    PALM_UP_QUAT, SYM_C2_Z_2, SYM_CUBE_O_24, SYM_CUBOID_D2_4,
    SYM_HEXPRISM_D6_12, SYM_TRIPRISM_D3_6, SYM_TRIVIAL_1,
)


def _rotation_entries(w, x, y, z):
    scale = 2 / (w * w + x * x + y * y + z * z)
    xx, yy, zz = scale * x * x, scale * y * y, scale * z * z
    xy, xz, yz = scale * x * y, scale * x * z, scale * y * z
    wx, wy, wz = scale * w * x, scale * w * y, scale * w * z
    return (
        1 - yy - zz, xy - wz, xz + wy,
        xy + wz, 1 - xx - zz, yz - wx,
        xz - wy, yz + wx, 1 - xx - yy,
    )


def quat_to_rotmat_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    entries = _rotation_entries(*np.moveaxis(q, -1, 0))
    return np.stack(entries, axis=-1).reshape(q.shape[:-1] + (3, 3))


def rotmat_to_quat_np(R: np.ndarray) -> np.ndarray:
    matrices = np.asarray(R)
    if matrices.size == 0:
        return np.empty(matrices.shape[:-2] + (4,), dtype=np.float64)
    xyzw = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]]
    wxyz[wxyz[:, 0] < 0] *= -1
    return wxyz.reshape(matrices.shape[:-2] + (4,))


def quat_to_rotmat_torch(q_wxyz: torch.Tensor) -> torch.Tensor:
    entries = _rotation_entries(*q_wxyz.unbind(dim=-1))
    return torch.stack(entries, dim=-1).reshape(q_wxyz.shape[:-1] + (3, 3))


def _prism_group(n: int) -> np.ndarray:
    half_sqrt3 = np.sqrt(3) / 2
    cosines = (1, 0.5, -0.5, -1, -0.5, 0.5)
    sines = (0, half_sqrt3, half_sqrt3, 0, -half_sqrt3, -half_sqrt3)
    turns, flips = [], []
    for c, s in zip(cosines[::6 // n], sines[::6 // n]):
        turns.append(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        flips.append(((c, s, 0), (s, -c, 0), (0, 0, -1)))
    return np.array(turns + flips)


def _cube_group() -> np.ndarray:
    identity = np.eye(3)
    rotations = []
    for axes in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            rotation = identity[:, axes] * signs
            if np.linalg.det(rotation) > 0:
                rotations.append(rotation)
    return np.stack(rotations)


_CUBOID = np.array([np.diag(signs) for signs in (
    (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1),
)], dtype=np.float64)
_GROUPS = {
    SYM_TRIVIAL_1: np.eye(3)[None],
    SYM_C2_Z_2: _CUBOID[[0, 3]],
    SYM_CUBOID_D2_4: _CUBOID,
    SYM_TRIPRISM_D3_6: _prism_group(3),
    SYM_HEXPRISM_D6_12: _prism_group(6),
    SYM_CUBE_O_24: _cube_group(),
}
_CUBE_RODRIGUES_LIMIT = np.sqrt(2) - 1
# The quaternion lifts of D_n form two perpendicular circles with 2n evenly
# spaced points on each. The worst case is halfway between points on both
# circles, with equal projection lengths 1/sqrt(2) onto their planes.
_COVERING_ANGLES = {
    SYM_TRIVIAL_1: np.pi,
    SYM_C2_Z_2: np.pi,
    SYM_CUBOID_D2_4: 2 * np.pi / 3,
    SYM_TRIPRISM_D3_6: 2 * np.arccos(np.cos(np.pi / 6) / np.sqrt(2)),
    SYM_HEXPRISM_D6_12: 2 * np.arccos(np.cos(np.pi / 12) / np.sqrt(2)),
    SYM_CUBE_O_24: 2 * np.arctan(np.sqrt(
        2 * _CUBE_RODRIGUES_LIMIT**2 + (1 - 2 * _CUBE_RODRIGUES_LIMIT)**2
    )),
}
_ROTVEC_HALF_WIDTHS = np.pi * np.array([
    (1.0, 1.0, 1.0),
    (1.0, 1.0, 0.5),
    (0.5, 0.5, 0.5),
    (0.5, 0.5, 1 / 3),
    (0.5, 0.5, 1 / 6),
    (0.25, 0.25, 0.25),
])
_GROUP_QUATS = {gid: rotmat_to_quat_np(group) for gid, group in _GROUPS.items()}


def get_symmetry_group_matrices(sym_group_id: int) -> np.ndarray:
    if sym_group_id not in _GROUPS:
        raise ValueError(f"Unknown symmetry group ID {sym_group_id}")
    return _GROUPS[sym_group_id].copy()


def get_covering_angle_rad(sym_group_id: int) -> float:
    if sym_group_id not in _COVERING_ANGLES:
        raise ValueError(f"Unknown symmetry group ID {sym_group_id}")
    return float(_COVERING_ANGLES[sym_group_id])


def _validate_sym_group_ids(sym_group_ids: np.ndarray, n: int) -> np.ndarray:
    ids = np.asarray(sym_group_ids)
    if ids.shape != (n,) or not np.isin(ids, tuple(_GROUPS)).all():
        raise ValueError(f"Expected {n} valid symmetry group IDs")
    return ids.astype(np.int64, copy=False)


def get_rotvec_half_widths(sym_group_ids: np.ndarray) -> np.ndarray:
    ids = _validate_sym_group_ids(sym_group_ids, len(sym_group_ids))
    return _ROTVEC_HALF_WIDTHS[ids]


def get_padded_symmetry_tensor(device="cpu") -> torch.Tensor:
    padded = [np.tile(group, (24 // len(group), 1, 1)) for group in _GROUPS.values()]
    return torch.tensor(np.stack(padded), dtype=torch.float32, device=device)


def canonicalize_goal_rotmat_np(
    q_goal: np.ndarray, sym_group_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose a minimum-angle representative of each right symmetry orbit."""
    ids = _validate_sym_group_ids(sym_group_ids, len(q_goal))
    rotations = quat_to_rotmat_np(q_goal)
    canonical = np.empty_like(rotations)
    vectors = np.empty((len(ids), 3), dtype=np.float64)
    for group_id, group in _GROUPS.items():
        mask = ids == group_id
        if not mask.any():
            continue
        candidates = rotations[mask, None] @ group
        rotvecs = Rotation.from_matrix(candidates.reshape(-1, 3, 3)).as_rotvec()
        angles = np.linalg.norm(rotvecs, axis=-1)
        first = (np.abs(rotvecs) > 1e-10).argmax(axis=1)
        flip = (angles >= np.pi - 1e-14) & (rotvecs[np.arange(len(first)), first] < 0)
        rotvecs[flip] *= -1
        rotvecs = rotvecs.reshape(-1, len(group), 3)
        x, y, z = np.moveaxis(np.round(rotvecs, 7), -1, 0)
        best = np.lexsort((z, y, x, np.round(angles.reshape(x.shape), 7)), axis=1)[:, 0]
        row = np.arange(len(best))
        canonical[mask] = candidates[row, best]
        vectors[mask] = rotvecs[row, best]
    return canonical, vectors


def symmetry_geodesic_distance_np(
    q_cur: np.ndarray, q_goal: np.ndarray, sym_group_ids: np.ndarray,
) -> np.ndarray:
    ids = _validate_sym_group_ids(sym_group_ids, len(q_cur))
    relative = quat_to_rotmat_np(q_cur).swapaxes(-1, -2) @ quat_to_rotmat_np(q_goal)
    angles = np.empty(len(ids), dtype=np.float64)
    for group_id, group in _GROUPS.items():
        mask = ids == group_id
        if not mask.any():
            continue
        subset = relative[mask]
        traces = np.einsum("nij,gji->ng", subset, group)
        best = traces.argmax(axis=1)
        chosen = subset @ group[best]
        skew = chosen - chosen.swapaxes(-1, -2)
        sin_angle = 0.5 * np.linalg.norm(skew[:, [2, 0, 1], [1, 2, 0]], axis=1)
        cos_angle = ((traces[np.arange(len(best)), best] - 1) / 2).clip(-1, 1)
        angle = np.arctan2(sin_angle, cos_angle)
        angles[mask] = np.where(angle <= 8 * np.finfo(np.float64).eps, 0.0, angle)
    return angles


def nearest_symmetry_relative_rot6d_torch(
    q_cur: torch.Tensor, q_goal: torch.Tensor, sym_group_ids: torch.Tensor, sym_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    relative = quat_to_rotmat_torch(q_cur).transpose(-1, -2) @ quat_to_rotmat_torch(q_goal)
    candidates = relative[:, None] @ sym_tensor[sym_group_ids.long()].to(dtype=relative.dtype)
    traces = candidates.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    best = traces.argmax(dim=1)
    row = torch.arange(len(best), device=best.device)
    chosen = candidates[row, best]
    cos_angle = ((traces[row, best] - 1) / 2).clamp(-1, 1)
    skew = chosen - chosen.transpose(-1, -2)
    skew_vec = torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), dim=-1)
    sin_angle = 0.5 * torch.linalg.vector_norm(skew_vec, dim=-1)
    return torch.atan2(sin_angle, cos_angle), torch.cat((chosen[:, :, 0], chosen[:, :, 1]), dim=-1)


def _quat_product_np(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_w, right_w = left[..., :1], right[..., :1]
    left_v, right_v = left[..., 1:], right[..., 1:]
    scalar = left_w * right_w - np.sum(left_v * right_v, axis=-1, keepdims=True)
    vector = left_w * right_v + right_w * left_v + np.cross(left_v, right_v)
    return np.concatenate((scalar, vector), axis=-1)


def sample_haar_quats_in_norm_band(
    n: int, sym_group_ids: np.ndarray, norm_lo: float, norm_hi: float, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Haar rotations conditioned on their normalized quotient distance."""
    n = index(n)
    ids = _validate_sym_group_ids(sym_group_ids, n)
    if not 0 <= norm_lo < norm_hi <= 1:
        raise ValueError("Expected 0 <= norm_lo < norm_hi <= 1")
    quats = np.empty((n, 4), dtype=np.float64)
    distances = np.empty(n, dtype=np.float64)
    for group_id, group_quats in _GROUP_QUATS.items():
        pending = np.flatnonzero(ids == group_id)
        lo, hi = _COVERING_ANGLES[group_id] * np.array([norm_lo, norm_hi])
        while pending.size:
            # The radial density of the uniform tangent shell is proportional to
            # angle**2. Haar changes that density by sinc(angle / 2)**2.
            angles = np.cbrt(rng.uniform(lo**3, hi**3, size=pending.size))
            axes = rng.normal(size=(pending.size, 3))
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            half = angles / 2
            proposals = np.column_stack((np.cos(half), axes * np.sin(half[:, None])))
            accepted = rng.random(pending.size) < np.sinc(half / np.pi)**2
            # Keep the identity Voronoi cell, then restore full Haar measure over
            # the quotient preimage by choosing a uniform right symmetry.
            nearest = np.abs(proposals @ group_quats.T).argmax(axis=1)
            accepted &= nearest == 0
            count = int(accepted.sum())
            symmetry = group_quats[rng.integers(len(group_quats), size=count)]
            sampled = _quat_product_np(proposals[accepted], symmetry)
            sampled[sampled[:, 0] < 0] *= -1
            quats[pending[accepted]] = sampled
            distances[pending[accepted]] = angles[accepted]
            pending = pending[~accepted]
    return quats, distances


def palm_frame_rotmat_from_base() -> np.ndarray:
    """Map vectors expressed in the hand base frame to palm-basis coordinates."""
    return quat_to_rotmat_np(np.asarray(PALM_UP_QUAT))


def _tilted_palm_components(pitch, roll, sin, cos):
    cp, sp = cos(pitch / 2), sin(pitch / 2)
    cr, sr = cos(roll / 2), sin(roll / 2)
    w, x, y, z = cr * cp, sr * cp, cr * sp, sr * sp
    # Hamilton product (qx(roll) * qy(pitch)) * PALM_UP_QUAT.
    _, bx, _, bz = PALM_UP_QUAT
    return -x * bx - z * bz, w * bx + y * bz, z * bx - x * bz, w * bz - y * bx


def tilt_palm_quat_np(pitch_rad: np.ndarray, roll_rad: np.ndarray) -> np.ndarray:
    pitch, roll = np.broadcast_arrays(np.asarray(pitch_rad, dtype=float), np.asarray(roll_rad, dtype=float))
    return np.stack(_tilted_palm_components(pitch, roll, np.sin, np.cos), axis=-1)


def tilt_palm_quat_torch(pitch_rad: torch.Tensor, roll_rad: torch.Tensor) -> torch.Tensor:
    return torch.stack(_tilted_palm_components(pitch_rad, roll_rad, torch.sin, torch.cos), dim=-1)


def rod_eccentric_com_and_inertia(length_m, radius_m, mass_kg, signed_com_frac) -> tuple[np.ndarray, np.ndarray]:
    """Uniform shaft with two cylindrical end weights along body +X."""
    length, radius, mass, fraction = np.broadcast_arrays(
        *(np.asarray(value, dtype=float) for value in (length_m, radius_m, mass_kg, signed_com_frac))
    )
    if not np.all((length > 0) & (radius > 0) & (mass > 0) & (np.abs(fraction) <= 0.20)):
        raise ValueError("Expected positive rod dimensions and mass, and |signed_com_frac| <= 0.20")
    com = fraction * length
    # Half the mass spans the shaft. Equal-length end weights at +/-0.4 L
    # share the other half in the proportions needed for the requested CoM.
    axial = 0.5 * mass * radius**2
    second_x = 0.5 * length**2 / 12 + 0.5 * ((0.2 * length)**2 / 12 + (0.4 * length)**2)
    transverse = mass * (radius**2 / 4 + second_x - com**2)
    return com, np.stack((axial, transverse, transverse), axis=-1)

