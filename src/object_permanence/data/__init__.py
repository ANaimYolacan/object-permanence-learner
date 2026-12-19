"""Dataset access and the ground-truth annotation schema."""

from object_permanence.data.annotations import (
    SCHEMA_VERSION,
    AnnotationError,
    ContainerState,
    EntityInfo,
    FrameAnnotation,
    ObjectState,
    OcclusionStatus,
    ScreenState,
    SequenceAnnotation,
    load_annotation,
    save_annotation,
)
from object_permanence.data.dataset import (
    Observation,
    RenderedSequenceDataset,
    Sample,
    SequenceDataset,
    entity_mask,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnnotationError",
    "ContainerState",
    "EntityInfo",
    "FrameAnnotation",
    "ObjectState",
    "OcclusionStatus",
    "ScreenState",
    "SequenceAnnotation",
    "load_annotation",
    "save_annotation",
    "Observation",
    "RenderedSequenceDataset",
    "Sample",
    "SequenceDataset",
    "entity_mask",
]
