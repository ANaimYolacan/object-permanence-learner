"""Evaluation: the only layer where model estimates are compared with ground truth."""

from object_permanence.evaluation.evaluator import (
    Evaluator,
    align_with_mapping,
    containment_arrays,
    default_metrics,
    format_results,
    ground_truth_arrays,
)
from object_permanence.evaluation.metrics import (
    CONTAINER_SCOPES,
    NO_CONTAINER,
    NO_TRACK,
    OCCLUSION_CODES,
    SUBSETS,
    UNITS,
    AlignedSequence,
    ContainerChoice,
    IdentitySwitches,
    Metric,
    MetricResult,
    PositionError,
)
from object_permanence.evaluation.segmentation import (
    SegmentationEvaluator,
    SegmentationScore,
    SegmentMatch,
    mask_iou,
    match_segments_to_entities,
)

__all__ = [
    "Evaluator",
    "align_with_mapping",
    "containment_arrays",
    "default_metrics",
    "format_results",
    "ground_truth_arrays",
    "CONTAINER_SCOPES",
    "NO_CONTAINER",
    "NO_TRACK",
    "OCCLUSION_CODES",
    "SUBSETS",
    "UNITS",
    "AlignedSequence",
    "ContainerChoice",
    "IdentitySwitches",
    "Metric",
    "MetricResult",
    "PositionError",
    "SegmentMatch",
    "SegmentationEvaluator",
    "SegmentationScore",
    "mask_iou",
    "match_segments_to_entities",
]
