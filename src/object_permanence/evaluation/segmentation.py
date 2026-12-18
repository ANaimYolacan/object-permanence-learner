"""Segmentation quality against ground-truth instance masks.

Used to measure the perception stage on its own, so that tracking/memory
failures can be told apart from failures to see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from object_permanence.data.annotations import SequenceAnnotation
from object_permanence.perception.segmentation import Segment


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks (NaN if both are empty)."""
    if a.shape != b.shape:
        raise ValueError(f"mask shapes differ: {a.shape} vs {b.shape}")
    union = np.logical_or(a, b).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(a, b).sum() / union)


@dataclass(frozen=True)
class SegmentMatch:
    """Best-matching segment for one ground-truth entity in one frame."""

    entity_id: str
    segment_id: int | None
    iou: float


def match_segments_to_entities(
    segments: list[Segment],
    gt_mask: np.ndarray,
    annotation: SequenceAnnotation,
) -> list[SegmentMatch]:
    """For each entity with visible GT pixels in this frame, find its best segment.

    ``gt_mask`` is one (H, W) instance mask frame. Entities with no visible
    pixels are skipped (there is nothing to segment). An entity with no
    overlapping segment gets ``segment_id=None`` and ``iou=0.0``. Several
    entities may match the same segment, which reveals merged segments.
    """
    matches = []
    for entity_id, index in annotation.mask_indices.items():
        gt = gt_mask == index
        if not gt.any():
            continue
        best_id, best_iou = None, 0.0
        for segment in segments:
            iou = mask_iou(segment.mask, gt)
            if iou > best_iou:
                best_id, best_iou = segment.segment_id, iou
        matches.append(SegmentMatch(entity_id, best_id, best_iou))
    return matches
