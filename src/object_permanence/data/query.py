"""Target query: the only ground-truth-derived input a model may receive."""

from __future__ import annotations

from dataclasses import dataclass

from object_permanence.data.annotations import OcclusionStatus, SequenceAnnotation


@dataclass(frozen=True)
class TargetQuery:
    """"Track the thing at this point": normalized (x, y) in frame 0, like a click."""

    position: tuple[float, float]


def target_query(annotation: SequenceAnnotation, object_id: str) -> TargetQuery:
    """The object's frame-0 position. Refuses if it is not fully visible there."""
    state = annotation.frames[0].object_state(object_id)
    if state.occlusion is not OcclusionStatus.VISIBLE:
        raise ValueError(
            f"{annotation.sequence_id}: {object_id!r} is {state.occlusion.value} in frame 0; "
            "a target query must come from a visible, pre-occlusion frame"
        )
    return TargetQuery(state.position_image)
