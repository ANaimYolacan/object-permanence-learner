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


@dataclass(frozen=True)
class SegmentationScore:
    """Segmentation quality over a group of (frame, entity) cases.

    Only entities with visible ground-truth pixels are counted.

    Attributes:
        count: Number of (frame, entity) cases.
        detection_rate: Fraction whose best segment has IoU >= the threshold.
        mean_iou: Mean best IoU over **all** cases; undetected ones count as
            whatever overlap they got (0 if none), so misses are not hidden.
        merged_rate: Fraction sharing their best segment with another entity.
        centroid_error_px: Mean distance between segment centroid and the
            visible ground-truth mask centroid, **detected cases only**.
    """

    count: int
    detection_rate: float
    mean_iou: float
    merged_rate: float
    centroid_error_px: float


class SegmentationEvaluator:
    """Accumulates segmentation quality per entity category.

    Groups are ``"<category>"`` and ``"<category>/touching"``: cases where the
    entity's visible pixels touch another entity's, i.e. where same-coloured
    objects can merge. ``extra_segments_per_frame`` counts segments that are no
    detected entity's match (false positives and pieces of split entities).
    """

    def __init__(self, iou_threshold: float = 0.5) -> None:
        # Above 0.5, one segment cannot match two disjoint ground-truth masks.
        if not 0.5 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in [0.5, 1]")
        self.iou_threshold = iou_threshold
        self._cases: dict[str, list[tuple[float, bool, float]]] = {}
        self._extra = 0
        self._frames = 0

    def update(
        self, segments: list[Segment], gt_mask: np.ndarray, annotation: SequenceAnnotation
    ) -> None:
        """Add one frame. ``gt_mask`` is the (H, W) instance mask of that frame."""
        category = {e.entity_id: e.category for e in (*annotation.objects, *annotation.containers)}
        by_id = {s.segment_id: s for s in segments}
        matches = match_segments_to_entities(segments, gt_mask, annotation)
        used = [m.segment_id for m in matches if m.segment_id is not None]
        detected_ids = set()
        h, w = gt_mask.shape
        for match in matches:
            gt = gt_mask == annotation.mask_indices[match.entity_id]
            merged = match.segment_id is not None and used.count(match.segment_id) > 1
            error = float("nan")
            if match.segment_id is not None and match.iou >= self.iou_threshold:
                detected_ids.add(match.segment_id)
                rows, cols = np.nonzero(gt)
                x, y = by_id[match.segment_id].centroid
                error = float(np.hypot(x * w - cols.mean() - 0.5, y * h - rows.mean() - 0.5))
            groups = [category[match.entity_id]]
            if _touches_other(gt, gt_mask):
                groups.append(f"{groups[0]}/touching")
            for group in groups:
                self._cases.setdefault(group, []).append((match.iou, merged, error))
        self._extra += len(by_id) - len(detected_ids)
        self._frames += 1

    def merge(self, other: SegmentationEvaluator) -> None:
        """Add the cases accumulated by ``other`` (e.g. in another process)."""
        if other.iou_threshold != self.iou_threshold:
            raise ValueError("cannot merge evaluators with different IoU thresholds")
        for group, cases in other._cases.items():
            self._cases.setdefault(group, []).extend(cases)
        self._extra += other._extra
        self._frames += other._frames

    @property
    def num_frames(self) -> int:
        return self._frames

    @property
    def extra_segments_per_frame(self) -> float:
        return self._extra / self._frames if self._frames else float("nan")

    def compute(self) -> dict[str, SegmentationScore]:
        scores = {}
        for group, cases in sorted(self._cases.items()):
            iou, merged, error = (np.array(column, dtype=float) for column in zip(*cases, strict=True))
            detected = iou >= self.iou_threshold
            scores[group] = SegmentationScore(
                count=len(cases),
                detection_rate=float(detected.mean()),
                mean_iou=float(iou.mean()),
                merged_rate=float(merged.mean()),
                centroid_error_px=float(error[detected].mean()) if detected.any() else float("nan"),
            )
        return scores


def _touches_other(gt: np.ndarray, gt_mask: np.ndarray) -> bool:
    """Whether a 4-neighbour of the entity's pixels belongs to another entity."""
    near = np.zeros_like(gt)
    near[1:] |= gt[:-1]
    near[:-1] |= gt[1:]
    near[:, 1:] |= gt[:, :-1]
    near[:, :-1] |= gt[:, 1:]
    return bool(((gt_mask != 0) & ~gt & near).any())
