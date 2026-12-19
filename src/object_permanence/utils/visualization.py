"""Ground-truth overlays for visually checking generated data.

Debugging/inspection only: draws annotations onto frames. Must not be imported
by models, perception, tracking or memory code. Uses OpenCV (a core dependency).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from object_permanence.data.annotations import FrameAnnotation, OcclusionStatus, SequenceAnnotation
from object_permanence.perception.segmentation import Segment

STATUS_COLORS_RGB: dict[OcclusionStatus, tuple[int, int, int]] = {
    OcclusionStatus.VISIBLE: (40, 200, 40),
    OcclusionStatus.PARTIALLY_OCCLUDED: (240, 200, 0),
    OcclusionStatus.FULLY_OCCLUDED: (230, 40, 40),
    OcclusionStatus.OUT_OF_FRAME: (200, 0, 200),
}
STATUS_SHORT = {
    OcclusionStatus.VISIBLE: "vis",
    OcclusionStatus.PARTIALLY_OCCLUDED: "part",
    OcclusionStatus.FULLY_OCCLUDED: "full",
    OcclusionStatus.OUT_OF_FRAME: "out",
}


def _px(position: Sequence[float], width: int, height: int) -> tuple[int, int]:
    return int(round(position[0] * width)), int(round(position[1] * height))


def draw_overlay(
    frame: np.ndarray,
    frame_annotation: FrameAnnotation,
    mask: np.ndarray | None = None,
    annotation: SequenceAnnotation | None = None,
    scale: int = 2,
) -> np.ndarray:
    """Return an upscaled RGB copy of ``frame`` with ground truth drawn on it.

    * Each object: ring at its GT image position, coloured by occlusion status
      (green visible, yellow partial, red fully occluded, magenta out of frame).
    * Each container: small grey cross at its GT image position; each screen: grey square.
    * If ``mask`` and ``annotation`` are given, object mask pixels are tinted.
    """
    image = frame.copy()
    if mask is not None and annotation is not None:
        for obj in annotation.objects:
            index = annotation.mask_indices.get(obj.entity_id)
            if index is not None:
                sel = mask == index
                image[sel] = (0.5 * image[sel] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
    h, w = image.shape[:2]
    image = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    h, w = image.shape[:2]
    for c in frame_annotation.containers:
        cv2.drawMarker(image, _px(c.position_image, w, h), (160, 160, 160), cv2.MARKER_CROSS, 8, 1)
    for s in frame_annotation.screens:
        cv2.drawMarker(image, _px(s.position_image, w, h), (160, 160, 160), cv2.MARKER_SQUARE, 8, 1)
    for o in frame_annotation.objects:
        color = STATUS_COLORS_RGB[o.occlusion]
        center = _px(o.position_image, w, h)
        cv2.circle(image, center, 7, color, 2)
        label = STATUS_SHORT[o.occlusion] + (f" {o.occluder_id}" if o.occluder_id else "")
        if o.container_id and o.container_id != o.occluder_id:
            label += f" (in {o.container_id})"  # the visual occluder is not the holder
        cv2.putText(image, label, (center[0] + 9, center[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    cv2.putText(image, f"t={frame_annotation.frame_index}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return image


SEGMENT_COLORS_RGB = (
    (230, 40, 40), (40, 200, 40), (40, 90, 240), (240, 200, 0), (220, 0, 220), (0, 210, 210),
)


def draw_segments(frame: np.ndarray, segments: Sequence[Segment], scale: int = 2) -> np.ndarray:
    """Tint each segment and mark its centroid. Colours follow ``segment_id``, so
    they do not identify the same object across frames."""
    image = frame.copy()
    for s in segments:
        color = np.array(SEGMENT_COLORS_RGB[s.segment_id % len(SEGMENT_COLORS_RGB)])
        image[s.mask] = (0.5 * image[s.mask] + 0.5 * color).astype(np.uint8)
    h, w = image.shape[:2]
    image = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    for s in segments:
        center = _px(s.centroid, w * scale, h * scale)
        cv2.drawMarker(image, center, (255, 255, 255), cv2.MARKER_CROSS, 8, 1)
    if segments:
        cv2.putText(image, f"t={segments[0].frame_index}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return image


def contact_sheet(images: Sequence[np.ndarray], columns: int = 6, pad: int = 2) -> np.ndarray:
    """Tile equally sized RGB images into one grid image."""
    if not images:
        raise ValueError("no images")
    h, w = images[0].shape[:2]
    rows = -(-len(images) // columns)
    sheet = np.zeros((rows * (h + pad) - pad, columns * (w + pad) - pad, 3), np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, columns)
        sheet[r * (h + pad) : r * (h + pad) + h, c * (w + pad) : c * (w + pad) + w] = image
    return sheet
