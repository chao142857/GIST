"""Public non-neural curriculum baseline registry and factory."""

from __future__ import annotations

from typing import Any, Callable

from .base import TaskPool, TaskSampler
from .grid import GridSGSSampler
from .knn import KNNSGSSampler
from .plr import PLRSampler
from .tabular import TabularSGSSampler
from .uniform import UniformSampler

AVAILABLE_METHODS: tuple[str, ...] = (
    "uniform",
    "tabular_sgs",
    "grid_sgs",
    "knn_sgs",
    "plr",
)

_CUSTOM_REGISTRY: dict[str, Callable[..., TaskSampler]] = {}


def register_sampler(name: str, factory: Callable[..., TaskSampler]) -> None:
    """Register an external custom TaskSampler factory under `name`."""
    if not name or name in AVAILABLE_METHODS:
        raise ValueError(f"Cannot override built-in or empty method name: {name!r}")
    _CUSTOM_REGISTRY[name] = factory


def build_sampler(
    method: str,
    pool: TaskPool,
    *,
    seed: int,
    device: str = "cpu",
    **kwargs: Any,
) -> TaskSampler:
    """Instantiate a registered public baseline (or custom-registered) TaskSampler."""
    if method == "uniform":
        return UniformSampler(pool, seed=seed, **kwargs)
    if method == "tabular_sgs":
        return TabularSGSSampler(pool, seed=seed, **kwargs)
    if method == "grid_sgs":
        return GridSGSSampler(pool, seed=seed, **kwargs)
    if method == "knn_sgs":
        return KNNSGSSampler(pool, seed=seed, device=device, **kwargs)
    if method == "plr":
        return PLRSampler(pool, seed=seed, **kwargs)
    if method in _CUSTOM_REGISTRY:
        return _CUSTOM_REGISTRY[method](pool, seed=seed, device=device, **kwargs)
    raise ValueError(
        f"Unknown sampler method {method!r}; built-in public baselines are {AVAILABLE_METHODS}"
    )
