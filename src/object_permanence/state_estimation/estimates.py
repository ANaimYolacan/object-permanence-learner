"""Model output types: estimated object states over time.

Every model, whatever its architecture, reports its predictions in these types
so that evaluation code is shared. Identities here are model-internal
``track_id`` values; associating them with ground-truth object ids is done in
``object_permanence.evaluation``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class ObjectEstimate:
    """Estimated state of one tracked object in one frame.

    Attributes:
        track_id: Model-internal identity, stable across the sequence.
        position: Estimated (x, y) in normalized image coordinates; may lie
            outside [0, 1] if the model believes the object is out of frame.
        visible_probability: Predicted probability that the object is visible.
        confidence: Confidence in the position estimate, in [0, 1].
    """

    track_id: int
    position: tuple[float, float]
    visible_probability: float
    confidence: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in self.position):
            raise ValueError("position must be finite")
        _check_probability("visible_probability", self.visible_probability)
        _check_probability("confidence", self.confidence)


@dataclass(frozen=True)
class FrameEstimate:
    frame_index: int
    objects: tuple[ObjectEstimate, ...]

    def __post_init__(self) -> None:
        ids = [o.track_id for o in self.objects]
        if len(set(ids)) != len(ids):
            raise ValueError(f"frame {self.frame_index}: duplicate track ids {ids}")


@dataclass(frozen=True)
class SequenceEstimate:
    sequence_id: str
    frames: tuple[FrameEstimate, ...]

    @property
    def track_ids(self) -> tuple[int, ...]:
        return tuple(sorted({o.track_id for f in self.frames for o in f.objects}))
