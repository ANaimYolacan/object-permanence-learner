"""Shared fixtures: a tiny, hand-built annotation (not generated data)."""

from __future__ import annotations

import numpy as np
import pytest

from object_permanence.data.annotations import (
    ContainerState,
    EntityInfo,
    FrameAnnotation,
    ObjectState,
    OcclusionStatus,
    SequenceAnnotation,
)

IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def make_annotation(sequence_id: str = "seq_000000", num_frames: int = 4) -> SequenceAnnotation:
    """Ball visible, then hidden under cup_a for frames >= 2 while cup_a moves right."""
    frames = []
    for i in range(num_frames):
        hidden = i >= 2
        cup_x = 0.3 + 0.1 * i
        ball_x = cup_x if hidden else 0.3
        frames.append(
            FrameAnnotation(
                frame_index=i,
                timestamp=i / 30.0,
                objects=(
                    ObjectState(
                        object_id="ball",
                        position_image=(ball_x, 0.6),
                        position_world=(ball_x, 0.0, 0.05),
                        occlusion=(
                            OcclusionStatus.FULLY_OCCLUDED if hidden else OcclusionStatus.VISIBLE
                        ),
                        occluder_id="cup_a" if hidden else None,
                        visible_fraction=0.0 if hidden else 1.0,
                        container_id="cup_a" if hidden else None,
                    ),
                ),
                containers=(
                    ContainerState("cup_a", (cup_x, 0.55), (cup_x, 0.0, 0.1), IDENTITY_QUAT),
                    ContainerState("cup_b", (0.7, 0.55), (0.7, 0.0, 0.1), IDENTITY_QUAT),
                ),
            )
        )
    return SequenceAnnotation(
        sequence_id=sequence_id,
        fps=30.0,
        image_width=8,
        image_height=6,
        objects=(EntityInfo("ball", "sphere", {"color_rgb": [1.0, 0.0, 0.0]}),),
        containers=(EntityInfo("cup_a", "cup"), EntityInfo("cup_b", "cup")),
        frames=tuple(frames),
        metadata={"source": "unit-test fixture"},
        mask_indices={"ball": 1, "cup_a": 2, "cup_b": 3},
        has_containment=True,
    )


def make_masks(annotation: SequenceAnnotation) -> np.ndarray:
    """One-pixel-per-entity instance masks consistent with ``annotation``.

    Containers are drawn first; a visible object is drawn on top. Hidden
    objects get no pixels, as in a real visible-pixel (modal) mask.
    """
    h, w = annotation.image_height, annotation.image_width
    masks = np.zeros((annotation.num_frames, h, w), np.uint16)
    for t, frame in enumerate(annotation.frames):
        for c in frame.containers:
            x, y = c.position_image
            masks[t, int(y * h), int(x * w)] = annotation.mask_indices[c.container_id]
        for o in frame.objects:
            if o.is_visible:
                x, y = o.position_image
                masks[t, int(y * h), int(x * w)] = annotation.mask_indices[o.object_id]
    return masks


@pytest.fixture
def annotation() -> SequenceAnnotation:
    return make_annotation()
