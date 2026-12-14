"""Build fresh, physics-checked initial states. No policies or checkpoints required."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from franka_protocol_v6 import (
    HOLDOUT_SEED, HOLDOUT_SIZE, SLIM_ASSETS, TIERS, TRAIN_SEED, TRAIN_SIZE,
)
from franka_variants_v6 import VARIANTS


def plan(split, size):
    """Independent streams per geometry, reset tier, and logical shard."""
    seed = {"train": TRAIN_SEED, "holdout": HOLDOUT_SEED}[split]
    strata = len(VARIANTS) * len(TIERS)
    if size < strata:
        raise ValueError(f"Need at least {strata} tasks")
    for i in range(strata):
        variant, tier = divmod(i, len(TIERS))
        count = size // strata + (i < size % strata)
        # Keep the original four seed streams even on a single GPU.
        for shard in range(4):
            quota = count // 4 + ((shard + i) % 4 < count % 4)
            if quota:
                yield variant, tier, quota, np.random.SeedSequence((seed, variant, tier, shard + 4))


def collect(scene, contacts, variant, tier, quota, seed):
    from franka_catalog_v6 import audit, propose
    from pool import filter_engaged_250

    rng = np.random.default_rng(seed)
    remaining = quota
    for _ in range(4000):
        candidates = propose(scene, variant, tier, rng)
        rows, raw, _ = audit(scene, variant, tier, candidates, contacts)
        if tier == 0 and len(rows):
            rows, raw, _ = filter_engaged_250(scene, rows, raw)
        if not len(rows):
            continue
        if not np.isfinite(raw).all() or any(not np.isfinite(rows[k]).all() for k in rows.dtype.names):
            raise ValueError("Nonfinite task descriptors or reset state")
        take = min(remaining, len(rows))
        yield rows[:take], raw[:take]
        remaining -= take
        if remaining == 0:
            return
    raise RuntimeError(f"Only {quota - remaining}/{quota} valid resets for {variant=}, {tier=}")


def build(scene, split, size, output):
    from franka_catalog_v6 import FEATURES_V6, ROW_DTYPE, InitialContacts
    from pool import subpool_indices

    contacts = InitialContacts(scene)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as work:
        root = Path(work)
        rows = np.lib.format.open_memmap(root / "tasks.npy", mode="w+", dtype=ROW_DTYPE, shape=(size,))
        raw = np.lib.format.open_memmap(root / "features.npy", mode="w+", dtype=np.float32,
                                       shape=(size, len(FEATURES_V6)))
        offset, ranges = 0, []
        for variant, tier, quota, seed in plan(split, size):
            index = len(TIERS) * variant + tier
            if index == len(ranges):
                ranges.append([offset, offset])
            for block, features in collect(scene, contacts, variant, tier, quota, seed):
                end = offset + len(block)
                rows[offset:end], raw[offset:end] = block, features
                offset = end
            ranges[index][1] = offset
            print(VARIANTS[variant].name, TIERS[tier], offset, "/", size, flush=True)
        if offset != size:
            raise RuntimeError("Incomplete task catalog")
        rows.flush()
        raw.flush()
        if split == "train" and size == TRAIN_SIZE:
            for n in (32_768, 1_000_000):
                indices = subpool_indices(raw, ranges, n)
                np.save(root / f"indices_{n}.npy", indices, allow_pickle=False)
        meta = dict(split=split, size=size, features=FEATURES_V6, ranges=ranges, tiers=TIERS,
                    variants=[v.name for v in VARIANTS])
        (root / "catalog.json").write_text(json.dumps(meta, indent=2) + "\n")
        del rows, raw
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "holdout"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--size", type=int, help="Override the split size for a local check")
    args = parser.parse_args()
    size = args.size if args.size is not None else dict(train=TRAIN_SIZE, holdout=HOLDOUT_SIZE)[args.split]
    if args.num_envs < 1 or size < len(VARIANTS) * len(TIERS):
        parser.error("Use at least one environment and 36 tasks.")
    if not (SLIM_ASSETS / "manifest.json").is_file():
        parser.error("Run prepare_assets.py before building the catalog.")
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    try:
        import torch
        from franka_v6_scene import FrankaV6Scene

        with torch.no_grad():
            scene = FrankaV6Scene(args.num_envs, audit_contacts=True)
            build(scene, args.split, size, args.output)
    finally:
        app.close()


if __name__ == "__main__":
    main()
