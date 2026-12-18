"""Evaluation: the only layer where model estimates are compared with ground truth."""

from object_permanence.evaluation.evaluator import (
    Evaluator,
    align_with_mapping,
    default_metrics,
    format_results,
    ground_truth_arrays,
)
from object_permanence.evaluation.metrics import (
    NO_TRACK,
    OCCLUSION_CODES,
    SUBSETS,
    UNITS,
    AlignedSequence,
    IdentitySwitches,
    Metric,
    MetricResult,
    PositionError,
)
from object_permanence.evaluation.segmentation import (
    SegmentMatch,
    mask_iou,
    match_segments_to_entities,
)

__all__ = [
    "Evaluator",
    "align_with_mapping",
    "default_metrics",
    "format_results",
    "ground_truth_arrays",
    "NO_TRACK",
    "OCCLUSION_CODES",
    "SUBSETS",
    "UNITS",
    "AlignedSequence",
    "IdentitySwitches",
    "Metric",
    "MetricResult",
    "PositionError",
    "SegmentMatch",
    "mask_iou",
    "match_segments_to_entities",
]
