"""Partition a task catalog by geometry, initial tier and radial offset."""
import numpy as np

from franka_protocol_v6 import SUBPOOL_SEED, EPISODE_STEPS
from franka_variants_v6 import RADIAL_EDGES_M, VARIANTS
from franka_catalog_v6 import FEATURES_V6


def _counts(total, groups):
    quotient, extra = divmod(total, groups)
    return [quotient + (i < extra) for i in range(groups)]


def subpool_indices(raw, ranges, target_size):
    """Use seeded bucket prefixes and a fixed proportional ordering at every size."""
    chunks = []
    radial_dim = FEATURES_V6.index("radial_over_clearance_log")
    for i, ((lo, hi), target) in enumerate(zip(ranges, _counts(target_size, 36), strict=True)):
        if target > hi - lo:
            raise RuntimeError(f"Stratum {i} has too few rows")
        if i % 3 == 2:
            clearance = VARIANTS[i // 3].nominal_radial_clearance_m
            edges = np.log1p(np.asarray(RADIAL_EDGES_M) / clearance).astype(raw.dtype)
            bucket = np.searchsorted(edges, raw[lo:hi, radial_dim], side="right")
            groups = [np.flatnonzero(bucket == k) for k in range(3)]
            # Midpoints interleave equally spaced ranks in each empirical bucket.
            # Taking a prefix gives monotone quotas even for very rare buckets.
            ranks = np.concatenate([(np.arange(len(g)) + .5) / len(g) for g in groups if len(g)])
            order = np.argsort(ranks, kind="stable")[:target]
            ends = np.cumsum([len(g) for g in groups])
            quotas = np.bincount(np.searchsorted(ends, order, side="right"), minlength=3)
        else:
            groups, quotas = [np.arange(hi - lo)], [target]
        picked = []
        for k, (members, quota) in enumerate(zip(groups, quotas, strict=True)):
            rng = np.random.default_rng(np.random.SeedSequence([SUBPOOL_SEED, i, k]))
            picked.append(rng.permutation(members)[:quota])
        chunks.append(lo + np.sort(np.concatenate(picked)))
    return np.concatenate(chunks)


def filter_engaged_250(scene, cand_rows, cand_feats):
    import torch
    from franka_catalog_v6 import reset_rows
    from franka_geometry import TERMINAL_SUCCESS

    m = len(cand_rows)
    padded = np.empty(scene.count, dtype=cand_rows.dtype)
    padded[:m] = cand_rows
    if m < scene.count:
        padded[m:] = cand_rows[0]
    reset_rows(scene, scene.ids, padded)
    bad = scene.measure()[0].clone()
    zero_action = torch.zeros_like(scene.action)
    margin = scene.limits[scene.variant, 1] + .08 * scene.pitch[scene.variant]
    for _ in range(EPISODE_STEPS):
        reason, _, hit, _, _ = scene.step(zero_action)
        _, offset, _ = scene.measure()
        bad |= hit | (offset[:, 2] <= margin) | (reason == TERMINAL_SUCCESS)
    keep = (~bad[:m]).cpu().numpy()
    return cand_rows[keep], cand_feats[keep], int((~keep).sum())
