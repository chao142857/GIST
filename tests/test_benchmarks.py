"""CPU checks of benchmark definitions without Isaac Lab or robot assets."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path[:0] = [str(ROOT / name) for name in (
    "anymal_locomotion/src", "sharpawave_inhand", "franka_nut_threading",
)]

from build_catalog_v4 import TERRAIN_NAMES, terrain_arrays
from diagnostics import stable_arrival
from trimesh_scene import tile_origins
from dexbench import catalog, multi_task_env, specs
from dexbench.observations import build_unified_observation
from build_catalog import plan
from franka_catalog_v6 import FEATURES_V6
from franka_protocol_v6 import HOLDOUT_SIZE, TRAIN_SIZE
from franka_variants_v6 import VARIANTS, condition, measure
from pool import subpool_indices


class Locomotion(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(len(TERRAIN_NAMES), 13)
        self.assertEqual(len(np.unique(tile_origins(), axis=0)), 260)
        for name in TERRAIN_NAMES:
            with self.subTest(name=name):
                v, f = terrain_arrays(name, 0, 5, terrain_set="v6")
                self.assertTrue(np.isfinite(v).all())
                self.assertEqual(f.shape[1], 3)
                self.assertTrue(0 <= f.min() <= f.max() < len(v))

    def test_arrival(self):
        ok = stable_arrival(True, -1., .1, 0., np.array([3, 2, 4]),
                            min_stance_feet=3, nonfoot_contact=np.array([0, 0, 1]))
        np.testing.assert_array_equal(ok, [True, False, False])


class Dexterity(unittest.TestCase):
    def test_splits_and_assets(self):
        self.assertEqual(sum(specs.TRAIN_SPLIT_COUNTS_1M), 1_000_000)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog.freeze_catalog_v3(root, train_counts_per_task=(60,) * 5)
            train = catalog.load_tasks_v3(root)
            self.assertEqual(len(train), 300)
            with self.assertRaises(ValueError):
                catalog.load_tasks_v3(root, "holdout")
            rows = catalog.load_tasks_v3(root, "holdout", passive=True)
            self.assertEqual(len(rows), 1280)
            self.assertTrue(np.all(rows[:, 2] == specs.TIER_HARD))
            slots = catalog.env_slot_signature_v3(120)
            ids = np.concatenate(list(multi_task_env._evaluation_assignments(rows, slots)))
            np.testing.assert_array_equal(np.sort(ids[ids >= 0]), np.arange(len(rows)))
            for family in range(5):
                x = catalog.extract_effective_task_features_v2(train, family)
                self.assertEqual(len(x), 60)
                self.assertTrue(np.isfinite(x).all())

    def test_observation(self):
        fields = {k: torch.zeros(3, b-a) for k, (a, b) in specs.OBS_SLICES.items()}
        self.assertEqual(build_unified_observation(**fields).shape, (3, specs.OBS_DIM))


class Threading(unittest.TestCase):
    def test_pool_plan(self):
        self.assertEqual(len({v.name for v in VARIANTS}), 12)
        seeds = set()
        for split, size in (("train", TRAIN_SIZE), ("holdout", HOLDOUT_SIZE)):
            totals = np.zeros((12, 3), dtype=int)
            for variant, tier, n, seq in plan(split, size):
                totals[variant, tier] += n
                key = tuple(seq.generate_state(4))
                self.assertNotIn(key, seeds)
                seeds.add(key)
            self.assertEqual(totals.sum(), size)
            self.assertLessEqual(np.ptp(totals), 1)
            if split == "holdout":
                self.assertTrue(np.all(totals == 96))

    def test_nested_subsets(self):
        raw = np.zeros((360, len(FEATURES_V6)), dtype=np.float32)
        raw[:, FEATURES_V6.index("radial_over_clearance_log")] = np.arange(360) % 10
        ranges = [(i, i + 10) for i in range(0, 360, 10)]
        small = subpool_indices(raw, ranges, 98)
        large = subpool_indices(raw, ranges, 257)
        self.assertEqual(len(set(small)), 98)
        self.assertEqual(len(set(large)), 257)
        self.assertTrue(set(small) <= set(large))

    def test_radial_threshold(self):
        fixed = torch.zeros((12, 7))
        fixed[:, 3] = 1
        held = fixed.clone()
        offset = torch.zeros((12, 3))
        limits = torch.tensor([condition(v, v.thread_pitch)[-3:] for v in VARIANTS])
        self.assertTrue(measure(held, fixed, offset, offset, limits)[0].all())
        held[:, 0] = 1.01 * limits[:, 0]
        self.assertFalse(measure(held, fixed, offset, offset, limits)[0].any())


if __name__ == "__main__":
    unittest.main()
