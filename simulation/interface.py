"""Backend-agnostic simulation interface.

A *scenario* (``simulation.scenarios``) turns configuration plus a seed into a
concrete, JSON-serializable :class:`SceneSpec`. A *backend* renders that spec
into frames and returns its ground-truth :class:`SequenceAnnotation`.

Planned Blender backend (not implemented yet): a host-side class implementing
:class:`SimulationBackend` writes the spec to JSON and launches
``blender --background --python <entry script> -- <spec.json>``; the scripts in
``simulation/blender`` (which import ``bpy``) build, animate and render the
scene and export the annotation. Nothing outside ``simulation/blender`` imports
``bpy``, and the ML package never imports ``simulation``.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from object_permanence.data.annotations import SequenceAnnotation


@dataclass(frozen=True)
class SceneSpec:
    """Complete, deterministic description of one sequence to generate.

    ``parameters`` holds scenario-specific choices already sampled by the
    scenario (e.g. which container hides the object, swap schedule, colors),
    so that a backend renders the same sequence for the same spec.
    """

    sequence_id: str
    seed: int
    num_frames: int
    fps: float
    image_width: int
    image_height: int
    num_objects: int
    num_containers: int
    parameters: dict[str, Any] = field(default_factory=dict)
    num_screens: int = 0

    def __post_init__(self) -> None:
        if not self.sequence_id:
            raise ValueError("sequence_id must be non-empty")
        for name in ("num_frames", "image_width", "image_height"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if min(self.num_objects, self.num_containers, self.num_screens) < 0:
            raise ValueError("entity counts must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneSpec:
        return cls(**data)


class SimulationBackend(ABC):
    """Renders scene specifications into frames plus ground truth."""

    name: ClassVar[str]

    @abstractmethod
    def generate(
        self,
        spec: SceneSpec,
        frames_dir: str | os.PathLike[str],
        masks_dir: str | os.PathLike[str],
    ) -> SequenceAnnotation:
        """Render ``spec`` and return its annotation.

        Implementations must write exactly ``spec.num_frames`` RGB images to
        ``frames_dir`` and the same number of instance masks to ``masks_dir``,
        named according to ``docs/dataset_format.md``, and return an
        annotation (with ``mask_indices``) that passes ``validate()``.
        """


def frames_dir_for(frames_root: Path, spec: SceneSpec) -> Path:
    """Standard frame directory for a spec under a dataset's frame root."""
    return frames_root / spec.sequence_id
