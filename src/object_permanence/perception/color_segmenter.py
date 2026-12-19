"""Classical segmenter: background colour removal plus notch splitting.

Works on single frames, with no training and no knowledge of the scene's
object colours, counts or shapes. It assumes a *plain background*: a few
colours that each cover a large part of the image. It is a starting point for
synthetic data, not expected to work on cluttered real video.

Steps, per frame:

1. Background: colours covering at least ``min_background_fraction`` of both
   the image and its border, plus darker pixels of the same hue connected to them (soft shadows).
2. Vivid regions (strong hue against the background) are separated by hue and
   trimmed at half their peak saturation to drop the glow they cast nearby.
3. Remaining neutral regions are separated by lightness where it differs strongly
   (e.g. a grey cup behind a black screen), but not for mere shading.
4. Vivid and neutral regions are split where two opposite notches in
   the outline suggest that one convex object overlaps another.

Known limitations: the shaded side of an object whose shade matches the
table is lost; strongly overlapping objects of the same colour stay merged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import cv2
import numpy as np

from object_permanence.perception.segmentation import Segment, Segmenter, segments_from_label_map

REFERENCE_SIZE = 256
"""Pixel lengths in :class:`ColorSegmenterConfig` refer to this short image side."""

_MAX_SPLIT_DEPTH = 5


@dataclass(frozen=True)
class ColorSegmenterConfig:
    """Parameters. Colours are CIELAB units (lightness 0-100); lengths are
    pixels at a 256 px short image side and are rescaled for other sizes."""

    min_background_fraction: float = 0.06
    color_bin: float = 2.0
    lighter_tolerance: float = 2.0
    shadow_tolerance: float = 25.0
    chroma_tolerance: float = 2.0
    vivid_chroma: float = 5.0
    vivid_peak_fraction: float = 0.5
    hue_tolerance: float = 25.0  # degrees
    glow_width: float = 3.0
    min_vivid_area: float = 6.0
    min_neutral_area: float = 40.0
    lightness_step: float = 20.0
    notch_depth: float = 3.5
    max_cut_ratio: float = 0.6
    min_split_area: float = 80.0

    def __post_init__(self) -> None:
        for f in fields(self):
            if not getattr(self, f.name) > 0:
                raise ValueError(f"{f.name} must be positive")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> ColorSegmenterConfig:
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown segmenter parameters: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in values.items()})


class ColorSegmenter(Segmenter):
    """See module docstring."""

    def __init__(self, config: ColorSegmenterConfig | None = None) -> None:
        self.config = config or ColorSegmenterConfig()

    def segment(self, frame: np.ndarray, frame_index: int) -> list[Segment]:
        return segments_from_label_map(self.label_map(frame), frame_index, frame=frame)

    def label_map(self, frame: np.ndarray) -> np.ndarray:
        """(H, W) int32 labels, 0 = background. Label values carry no meaning."""
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("frame must be an (H, W, 3) uint8 RGB array")
        cfg = self.config
        scale = min(frame.shape[:2]) / REFERENCE_SIZE

        smoothed = cv2.medianBlur(np.ascontiguousarray(frame), 3)
        lab = cv2.cvtColor(smoothed.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        background, chroma, hue = self._background(lab)
        foreground = ~background
        # Not scaled down for small images: a few pixels are never reliable evidence.
        min_vivid = cfg.min_vivid_area * max(1.0, scale**2)

        regions: list[np.ndarray] = []
        vivid = foreground & (chroma > cfg.vivid_chroma)
        near_vivid = np.zeros_like(vivid)
        glow = 2 * max(1, round(cfg.glow_width * scale)) + 1
        for blob in _components(vivid, 8, min_vivid):
            for region in _split_by_hue(blob, hue, cfg.hue_tolerance, min_vivid):
                peak = np.percentile(chroma[region], 90)
                core = region & (chroma >= cfg.vivid_peak_fraction * peak)
                regions += _components(core, 8, min_vivid)
            near_vivid |= cv2.dilate(blob.astype(np.uint8), np.ones((glow, glow), np.uint8)) > 0

        neutral = (foreground & ~vivid & ~near_vivid).astype(np.uint8)
        neutral = cv2.morphologyEx(neutral, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        min_neutral = cfg.min_neutral_area * scale**2
        for blob in _components(neutral, 4, min_neutral):
            regions += _split_by_lightness(blob, lab[..., 0], cfg.lightness_step, min_neutral)

        labels = np.zeros(frame.shape[:2], np.int32)
        count = 0
        for region in regions:
            for part in _split_at_notches(
                region, cfg.notch_depth * scale, cfg.max_cut_ratio, cfg.min_split_area * scale**2
            ):
                count += 1
                labels[part] = count
        return labels

    def _background(self, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Background mask, plus each pixel's chroma distance to the nearest
        background colour and the hue angle (degrees) of that difference."""
        cfg = self.config
        size = lab.shape[0] * lab.shape[1]
        bins = np.round(lab / cfg.color_bin).astype(np.int64)
        keys = (bins[..., 0] << 32) + ((bins[..., 1] + 4096) << 16) + (bins[..., 2] + 4096)
        _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(keys.shape)
        # Background also reaches the image border; a large uniform object
        # (e.g. a cup close to the camera) covers as much area but does not.
        edge = np.concatenate([inverse[0], inverse[-1], inverse[1:-1, 0], inverse[1:-1, -1]])
        edge_counts = np.bincount(edge, minlength=len(counts))
        dominant = np.flatnonzero(
            (counts >= cfg.min_background_fraction * size)
            & (edge_counts >= cfg.min_background_fraction * edge.size)
        ).tolist()
        # No large uniform colour: the assumption fails. Use the most common colour
        # so that the result degrades instead of crashing.
        dominant = dominant or [int(np.argmax(counts))]

        background = np.zeros(keys.shape, bool)
        nearest_chroma = np.full(keys.shape, np.inf, np.float32)
        hue = np.zeros(keys.shape, np.float32)
        for i in dominant:
            offset = lab - np.median(lab[inverse == i], axis=0)
            chroma = np.hypot(offset[..., 1], offset[..., 2])
            closer = chroma < nearest_chroma
            nearest_chroma[closer] = chroma[closer]
            hue[closer] = np.degrees(np.arctan2(offset[..., 2], offset[..., 1]))[closer]
            similar = (
                (chroma < cfg.chroma_tolerance)
                & (offset[..., 0] < cfg.lighter_tolerance)
                & (offset[..., 0] > -cfg.shadow_tolerance)
            )
            # Only large connected areas: a grey cup that resembles the grey wall
            # behind the table is not part of that wall.
            for region in _components(similar, 4, cfg.min_background_fraction * size):
                background |= region
        return background, nearest_chroma, hue


def _components(mask: np.ndarray, connectivity: int, min_area: float) -> list[np.ndarray]:
    """Connected regions of ``mask`` with at least ``min_area`` pixels."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=connectivity
    )
    return [labels == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= max(1.0, min_area)]


def _split_by_hue(
    region: np.ndarray, hue: np.ndarray, tolerance: float, min_area: float
) -> list[np.ndarray]:
    """Separate touching objects of different hue (e.g. a red ball at a brown cup).

    Repeatedly takes the most common hue and the connected pixels within
    ``tolerance`` degrees of it, until less than ``min_area`` is left.
    """
    parts: list[np.ndarray] = []
    remaining = region.copy()
    while remaining.any() and remaining.sum() >= min_area:
        counts, edges = np.histogram(hue[remaining], bins=36, range=(-180.0, 180.0))
        centre = float(edges[int(np.argmax(counts))]) + 5.0
        distance = np.abs((hue - centre + 180.0) % 360.0 - 180.0)
        similar = remaining & (distance <= tolerance)
        parts += _components(similar, 8, min_area)
        remaining &= ~similar
    return parts


def _split_by_lightness(
    region: np.ndarray, lightness: np.ndarray, step: float, min_area: float
) -> list[np.ndarray]:
    """Separate touching objects of similar hue but very different lightness.

    Splits at Otsu's threshold if the two sides differ by at least ``step`` on
    average and both contain a part of ``min_area``; otherwise returns the region whole.
    """
    levels = (np.clip(lightness, 0, 100) * 2.55).astype(np.uint8)
    threshold, _ = cv2.threshold(levels[region], 0, 255, cv2.THRESH_OTSU)
    dark = region & (levels <= threshold)
    light = region & ~dark
    if not dark.any() or not light.any():
        return [region]
    if lightness[light].mean() - lightness[dark].mean() < step:
        return [region]
    parts = [_components(side, 4, min_area) for side in (dark, light)]
    return parts[0] + parts[1] if parts[0] and parts[1] else [region]


def _split_at_notches(
    region: np.ndarray, depth: float, max_cut_ratio: float, min_area: float, level: int = 0
) -> list[np.ndarray]:
    """Recursively cut a region between pairs of notches in its outline.

    A notch is a point at least ``depth`` pixels inside the convex hull. A cut
    must be short relative to the outline it separates (``max_cut_ratio``) and
    leave at least two parts of ``min_area``. Convex regions are returned whole.
    """
    if level >= _MAX_SPLIT_DEPTH or region.sum() < 2 * min_area:
        return [region]
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=len).reshape(-1, 1, 2)
    if len(outline) < 8:
        return [region]
    # convexityDefects needs monotonic hull indices; its output shape differs
    # between OpenCV versions, hence the explicit reshapes.
    hull = np.sort(cv2.convexHull(outline, returnPoints=False).reshape(-1))[::-1]
    try:
        defects = cv2.convexityDefects(outline, hull.reshape(-1, 1).astype(np.int32))
    except cv2.error:  # self-touching outline
        return [region]
    if defects is None:
        return [region]
    notches = [(int(i), d / 256.0) for _, _, i, d in defects.reshape(-1, 4) if d / 256.0 >= depth]

    points = outline.reshape(-1, 2)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for a, (i, depth_i) in enumerate(notches):
        for j, depth_j in notches[a + 1 :]:
            length = float(np.hypot(*(points[i] - points[j])))
            along = abs(i - j)
            if length > max_cut_ratio * min(along, len(points) - along):
                continue
            cost = length - (depth_i + depth_j)  # short cuts between deep notches
            if best is None or cost < best[0]:
                best = (cost, points[i], points[j])
    if best is None:
        return [region]

    cut = region.astype(np.uint8)
    cv2.line(cut, tuple(map(int, best[1])), tuple(map(int, best[2])), 0, 1, cv2.LINE_8)
    parts = _components(cut, 4, min_area)
    if len(parts) < 2:
        return [region]
    return [
        piece
        for part in parts
        for piece in _split_at_notches(part, depth, max_cut_ratio, min_area, level + 1)
    ]
