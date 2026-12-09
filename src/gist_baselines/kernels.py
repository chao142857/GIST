"""SGS Beta-shaped sampling kernels for curriculum baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import numpy as np

EMPTY_HISTORY_PRIOR = 0.5


@dataclass(frozen=True)
class SGSKernel:
    """Beta-shaped frontier sampling kernel from Success-Guided Sampling."""

    target: float = 0.66
    concentration: float = 5.0
    temperature: float = 2.0
    epsilon: float = 1e-8
    uniform_floor: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.target < 1.0):
            raise ValueError(f"target must be in (0, 1), got {self.target}")
        if not (math.isfinite(self.concentration) and self.concentration > 0.0):
            raise ValueError(f"concentration must be > 0, got {self.concentration}")
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not (math.isfinite(self.epsilon) and self.epsilon > 0.0):
            raise ValueError(f"epsilon must be > 0, got {self.epsilon}")
        if not (0.0 <= self.uniform_floor < 1.0):
            raise ValueError(f"uniform_floor must be in [0, 1), got {self.uniform_floor}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


DEFAULT_KERNEL = SGSKernel(
    target=0.50, concentration=1.0, temperature=2.0, epsilon=1e-4, uniform_floor=0.0
)
SHARP_KERNEL = SGSKernel(
    target=0.66, concentration=5.0, temperature=2.0, epsilon=1e-8, uniform_floor=0.0
)

KERNELS: Mapping[str, SGSKernel] = {
    "default": DEFAULT_KERNEL,
    "sharp": SHARP_KERNEL,
}


def resolve_kernel(kernel: str | SGSKernel) -> SGSKernel:
    if isinstance(kernel, SGSKernel):
        return kernel
    if kernel not in KERNELS:
        raise ValueError(f"Unknown kernel {kernel!r}; expected one of {tuple(KERNELS)}")
    return KERNELS[kernel]


def kernel_unnormalized_weights(rates: np.ndarray, kernel: str | SGSKernel) -> np.ndarray:
    """Compute positive unnormalized SGS scores S_i = exp(log(w_i + eps) / T)."""
    spec = resolve_kernel(kernel)
    p = np.clip(np.asarray(rates, dtype=np.float64), 0.0, 1.0)
    if p.ndim != 1 or p.size == 0 or not np.all(np.isfinite(p)):
        raise ValueError("rates must be a finite, non-empty 1D array")
    a = spec.concentration * spec.target
    b = spec.concentration * (1.0 - spec.target)
    log_w = a * np.log(p + spec.epsilon) + b * np.log(1.0 - p + spec.epsilon)
    log_eps = math.log(spec.epsilon)
    logits = np.logaddexp(log_w, log_eps) / spec.temperature
    logits = logits - float(np.max(logits))
    return np.exp(logits)


def kernel_probabilities(rates: np.ndarray, kernel: str | SGSKernel) -> np.ndarray:
    """Map predicted success rates in [0, 1] to a normalized sampling distribution."""
    spec = resolve_kernel(kernel)
    weights = kernel_unnormalized_weights(rates, spec)
    total = float(weights.sum())
    if not (math.isfinite(total) and total > 0.0):
        probs = np.full(weights.shape, 1.0 / weights.size, dtype=np.float64)
    else:
        probs = weights / total
    if spec.uniform_floor > 0.0:
        probs = (1.0 - spec.uniform_floor) * probs + spec.uniform_floor / probs.size
        probs = probs / float(probs.sum())
    return probs
