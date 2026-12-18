"""Segmentation: separate visible objects from the background, per frame.

Perception answers "what is visible right now?". Its output is a list of
:class:`Segment` objects per frame; everything downstream (target selection,
tracking, memory) depends only on that list, so a classical segmenter can
later be replaced by a learned or pretrained one without other changes.

Segmentation cannot see hidden objects; keeping those alive is the job of the
tracking/memory layers.

Identity rule: ``segment_id`` is a per-frame index ordered spatially (by
centroid y, then x). It carries **no identity across frames**: associating
segments over time is the tracker's job. This also prevents ground-truth
instance ids from leaking when segments are derived from GT masks in oracle
ablations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Segment:
    """One visible region in one frame.

    Attributes:
        segment_id: Per-frame index (spatial order); not a persistent identity.
        frame_index: Frame the segment belongs to.
        mask: (H, W) boolean visible-pixel mask.
        centroid: Mask centroid in normalized image coordinates (x, y).
        bbox: (x_min, y_min, x_max, y_max), normalized; covers whole pixels.
        area: Fraction of image pixels covered, in (0, 1].
        features: Optional appearance descriptor (e.g. mean RGB in [0, 1]).
    """

    segment_id: int
    frame_index: int
    mask: np.ndarray
    centroid: tuple[float, float]
    bbox: tuple[float, float, float, float]
    area: float
    features: np.ndarray | None = None

    def contains(self, point: tuple[float, float]) -> bool:
        """Whether the normalized point falls on a pixel of this segment."""
        h, w = self.mask.shape
        col, row = int(point[0] * w), int(point[1] * h)
        return 0 <= row < h and 0 <= col < w and bool(self.mask[row, col])


def segment_from_mask(
    mask: np.ndarray,
    frame_index: int,
    segment_id: int = 0,
    frame: np.ndarray | None = None,
) -> Segment:
    """Build a :class:`Segment` from a boolean mask (and optionally its RGB frame)."""
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError("mask must be a 2-D boolean array")
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("mask is empty")
    h, w = mask.shape
    centroid = (float((cols.mean() + 0.5) / w), float((rows.mean() + 0.5) / h))
    bbox = (cols.min() / w, rows.min() / h, (cols.max() + 1) / w, (rows.max() + 1) / h)
    features = None
    if frame is not None:
        if frame.shape[:2] != mask.shape:
            raise ValueError("frame and mask sizes differ")
        features = frame[mask].reshape(-1, frame.shape[-1]).mean(axis=0) / 255.0
    return Segment(
        segment_id=segment_id,
        frame_index=frame_index,
        mask=mask,
        centroid=centroid,
        bbox=tuple(float(v) for v in bbox),  # type: ignore[arg-type]
        area=float(rows.size / (h * w)),
        features=features,
    )


def segments_from_label_map(
    label_map: np.ndarray,
    frame_index: int,
    frame: np.ndarray | None = None,
    min_area_px: int = 1,
) -> list[Segment]:
    """Convert an integer label map (0 = background) into segments.

    Shared by any segmenter that produces a label map (e.g. colour
    thresholding + connected components) and by oracle ablations that use
    ground-truth instance masks. Label values are discarded; segments are
    re-indexed in spatial order (see module docstring).
    """
    if label_map.ndim != 2:
        raise ValueError("label_map must be 2-D")
    candidates = []
    for label in np.unique(label_map):
        if label == 0:
            continue
        mask = label_map == label
        if int(mask.sum()) >= min_area_px:
            candidates.append(segment_from_mask(mask, frame_index, frame=frame))
    candidates.sort(key=lambda s: (s.centroid[1], s.centroid[0]))
    return [
        Segment(i, s.frame_index, s.mask, s.centroid, s.bbox, s.area, s.features)
        for i, s in enumerate(candidates)
    ]


def select_segment_at(
    segments: list[Segment],
    point: tuple[float, float],
    max_distance: float | None = None,
) -> Segment | None:
    """Pick the target segment for a query point (e.g. a click on frame 0).

    Returns the smallest segment containing the point; otherwise, if
    ``max_distance`` is given, the segment with the nearest centroid within
    that normalized distance; otherwise ``None``.
    """
    containing = [s for s in segments if s.contains(point)]
    if containing:
        return min(containing, key=lambda s: s.area)
    if max_distance is None or not segments:
        return None
    distances = [float(np.hypot(s.centroid[0] - point[0], s.centroid[1] - point[1])) for s in segments]
    best = int(np.argmin(distances))
    return segments[best] if distances[best] <= max_distance else None


class Segmenter(ABC):
    """Interface for anything that turns one RGB frame into visible segments.

    Implementations must use only the frame itself (and their own learned or
    configured parameters), never annotations or ground-truth masks.
    """

    @abstractmethod
    def segment(self, frame: np.ndarray, frame_index: int) -> list[Segment]:
        """Segment one (H, W, 3) uint8 RGB frame."""
