"""Base class for scenarios: procedures that sample concrete SceneSpecs.

Scenario logic (what happens in a sequence) is backend-independent and should
use only the explicit NumPy generator it is given, so every sequence is
reproducible from ``(config, seed)``. Given a spec, a scenario also describes
its entities and their per-frame motion, which a backend renders.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from simulation.interface import SceneSpec


Vec3 = tuple[float, float, float]


def int_range(config: Mapping[str, Any], key: str) -> tuple[int, int]:
    """Inclusive, non-negative integer range ``scene.<key>: [lo, hi]``."""
    lo, hi = (int(v) for v in config[key])
    if not 0 <= lo <= hi:
        raise ValueError(f"scene.{key} must be [lo, hi] with 0 <= lo <= hi, got {config[key]}")
    return lo, hi


def float_range(config: Mapping[str, Any], key: str) -> tuple[float, float]:
    """Range ``scene.<key>: [lo, hi]`` of real values (may be negative)."""
    lo, hi = (float(v) for v in config[key])
    if not lo <= hi:
        raise ValueError(f"scene.{key} must be [lo, hi] with lo <= hi, got {config[key]}")
    return lo, hi


def smoothstep(u: float) -> float:
    """Ease-in/out on [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class Scenario(ABC):
    """Samples :class:`SceneSpec` instances from a simulation config."""

    name: ClassVar[str]

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config

    @abstractmethod
    def sample_spec(self, sequence_id: str, seed: int) -> SceneSpec:
        """Return the fully specified sequence for ``seed``."""

    @staticmethod
    @abstractmethod
    def entities(spec: SceneSpec) -> list[dict[str, Any]]:
        """Renderable entities: dicts with ``id``, ``kind`` ("object",
        "container" or "screen"), ``shape``, ``color_rgb`` and shape dimensions."""

    @staticmethod
    @abstractmethod
    def trajectories(spec: SceneSpec) -> dict[str, list[tuple[float, float, float]]]:
        """Per-frame centre position of every entity, keyed by entity id."""

    @staticmethod
    def rng(seed: int) -> np.random.Generator:
        return np.random.default_rng(seed)
