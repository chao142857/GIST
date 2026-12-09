"""Public non-neural curriculum sampling baselines for the GIST benchmark suite.

Provides a unified `TaskSampler` contract across:
  - uniform      : UniformSampler
  - tabular_sgs  : TabularSGSSampler (per-configuration SGS)
  - grid_sgs     : GridSGSSampler (sparse feature-space grid SGS)
  - knn_sgs      : KNNSGSSampler (distance + recency weighted kNN-SGS)
  - plr          : PLRSampler (Prioritized Level Replay; Jiang et al., ICML 2021)
"""

from .base import TaskPool, TaskSampler, build_fourier_features, distribution_stats
from .grid import GridSGSSampler, compute_sparse_cell_ids
from .kernels import (
    DEFAULT_KERNEL,
    EMPTY_HISTORY_PRIOR,
    KERNELS,
    SHARP_KERNEL,
    SGSKernel,
    kernel_probabilities,
    kernel_unnormalized_weights,
    resolve_kernel,
)
from .knn import KNNSGSSampler
from .plr import PLRSampler
from .registry import AVAILABLE_METHODS, build_sampler, register_sampler
from .tabular import TabularSGSSampler
from .uniform import UniformSampler

__all__ = [
    "AVAILABLE_METHODS",
    "DEFAULT_KERNEL",
    "EMPTY_HISTORY_PRIOR",
    "GridSGSSampler",
    "KERNELS",
    "KNNSGSSampler",
    "PLRSampler",
    "SGSKernel",
    "SHARP_KERNEL",
    "TabularSGSSampler",
    "TaskPool",
    "TaskSampler",
    "UniformSampler",
    "build_fourier_features",
    "build_sampler",
    "compute_sparse_cell_ids",
    "distribution_stats",
    "kernel_probabilities",
    "kernel_unnormalized_weights",
    "register_sampler",
    "resolve_kernel",
]
