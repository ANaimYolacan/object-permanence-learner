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
        """Renderable entities: dicts with ``id``, ``kind`` ("object" or
        "container"), ``shape``, ``color_rgb`` and shape dimensions."""

    @staticmethod
    @abstractmethod
    def trajectories(spec: SceneSpec) -> dict[str, list[tuple[float, float, float]]]:
        """Per-frame centre position of every entity, keyed by entity id."""

    @staticmethod
    def rng(seed: int) -> np.random.Generator:
        return np.random.default_rng(seed)
