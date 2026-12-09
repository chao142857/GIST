"""Standalone CPU tests for public curriculum baselines and benchmark utilities."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from gist_baselines import (
    AVAILABLE_METHODS,
    DEFAULT_KERNEL,
    SHARP_KERNEL,
    TaskPool,
    UniformSampler,
    build_sampler,
    kernel_probabilities,
    register_sampler,
)


class KernelTests(unittest.TestCase):
    def test_kernel_probabilities_simplex(self) -> None:
        rates = np.array([0.0, 0.25, 0.50, 0.66, 0.95], dtype=np.float64)
        p_default = kernel_probabilities(rates, DEFAULT_KERNEL)
        p_sharp = kernel_probabilities(rates, SHARP_KERNEL)

        np.testing.assert_allclose(p_default.sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(p_sharp.sum(), 1.0, atol=1e-12)
        self.assertGreater(float(p_sharp[3]), float(p_sharp[0]))


class PublicBaselinesContractTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(123)
        raw = rng.uniform(-1.0, 1.0, size=(256, 5))
        self.pool = TaskPool.from_raw(raw, bounds=[(-1.0, 1.0)] * 5, periodic_dims=(1,))

    def _kwargs(self, method: str) -> dict:
        if method == "grid_sgs":
            return dict(dims=(0, 1, 2), bins=(4, 4, 4))
        if method == "knn_sgs":
            return dict(k=8, history_limit=512, max_anchors=256, query_chunk_size=64)
        return {}

    def test_all_public_baselines_simplex_diagnostics_and_rng_isolation(self) -> None:
        for method in AVAILABLE_METHODS:
            with self.subTest(method=method):
                np.random.seed(777)
                torch.manual_seed(777)
                np_before = np.random.get_state()[1].copy()
                torch_before = torch.get_rng_state().clone()

                sampler = build_sampler(method, self.pool, seed=42, device="cpu", **self._kwargs(method))
                for u in range(1, 4):
                    ids = sampler.sample(32)
                    self.assertEqual(ids.shape, (32,))
                    self.assertGreaterEqual(int(ids.min()), 0)
                    self.assertLess(int(ids.max()), self.pool.num_tasks)
                    succ = (ids % 3 == 0)
                    scores = np.where(succ, 0.2, 0.8)
                    sampler.record(ids, succ, update=u, scores=scores)
                    diag = sampler.step_update(u)
                    probs = sampler.probabilities()
                    self.assertEqual(probs.shape, (self.pool.num_tasks,))
                    self.assertTrue(np.all(np.isfinite(probs)))
                    self.assertTrue(np.all(probs >= 0.0))
                    self.assertAlmostEqual(float(probs.sum()), 1.0, places=9)
                    self.assertEqual(diag["method"], method)
                    self.assertTrue(math.isfinite(diag["entropy"]))

                np.testing.assert_array_equal(np.random.get_state()[1], np_before)
                self.assertTrue(torch.equal(torch.get_rng_state(), torch_before))

    def test_checkpoint_roundtrip_bit_exact(self) -> None:
        for method in AVAILABLE_METHODS:
            with self.subTest(method=method):
                kw = self._kwargs(method)
                s1 = build_sampler(method, self.pool, seed=99, device="cpu", **kw)
                for u in range(1, 3):
                    ids = s1.sample(24)
                    s1.record(ids, ids < 128, update=u, scores=np.linspace(0.1, 0.9, 24))
                    s1.step_update(u)
                ckpt = s1.state_dict()
                expected_probs = s1.probabilities()
                expected_draws = s1.sample(40)

                s2 = build_sampler(method, self.pool, seed=9999, device="cpu", **kw)
                s2.load_state_dict(ckpt)
                np.testing.assert_allclose(s2.probabilities(), expected_probs, atol=1e-12)
                np.testing.assert_array_equal(s2.sample(40), expected_draws)

    def test_custom_sampler_registration(self) -> None:
        register_sampler("custom_uniform_test", lambda pool, seed, device="cpu", **kw: UniformSampler(pool, seed=seed))
        s = build_sampler("custom_uniform_test", self.pool, seed=7)
        self.assertEqual(s.sample(16).shape, (16,))

    def test_plr_rejects_bad_scores_atomically(self) -> None:
        sampler = build_sampler("plr", self.pool, seed=17, device="cpu")
        ids = np.array([0, 1, 2], dtype=np.int64)
        succ = np.array([True, False, True], dtype=np.bool_)
        for bad_scores in (
            np.array([0.5], dtype=np.float32),
            np.array([0.1, float("nan"), 0.3], dtype=np.float32),
            np.array([0.1, float("inf"), 0.3], dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                sampler.record(ids, succ, update=1, scores=bad_scores)
            self.assertEqual(sampler.total_completed, 0)


class BenchmarkModulesSmokeTests(unittest.TestCase):
    def test_anymal_terrain_import_optional_trimesh(self) -> None:
        import importlib.util
        import sys
        from pathlib import Path

        if importlib.util.find_spec("trimesh") is None:
            self.skipTest("trimesh not installed in minimal CPU environment")
        src_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "anymal_locomotion" / "src"
        sys.path.insert(0, str(src_dir))
        import trimesh_terrains

        self.assertEqual(len(trimesh_terrains.TERRAIN_NAMES), 13)

    def test_sharpawave_specs_and_ppo_cpu(self) -> None:
        from dexbench import ppo_multitask, specs

        self.assertEqual(specs.NUM_TASKS, 5)
        self.assertEqual(specs.TRAIN_POOL_SIZE_1M, 1_000_000)
        self.assertNotIn("nsgs", specs.ORDERED_METHODS)
        self.assertNotIn("gist", specs.ORDERED_METHODS)
        self.assertTrue(callable(ppo_multitask.build_unified_observation))

    def test_sharpawave_symmetry_and_mechanics_optional_scipy(self) -> None:
        import importlib.util

        if importlib.util.find_spec("scipy") is None:
            self.skipTest("scipy not installed in minimal CPU environment")
        from dexbench import mechanics, symmetry

        self.assertTrue(callable(symmetry.canonicalize_quat_np))
        self.assertTrue(callable(mechanics.quat_geodesic_angle_torch))


if __name__ == "__main__":
    unittest.main()
