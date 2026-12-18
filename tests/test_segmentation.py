from __future__ import annotations

import math

import numpy as np
import pytest

from object_permanence.evaluation import mask_iou, match_segments_to_entities
from object_permanence.perception import (
    segment_from_mask,
    segments_from_label_map,
    select_segment_at,
)
from tests.conftest import make_annotation, make_masks


def _label_map() -> np.ndarray:
    """10x10 map: label 7 = 2x2 block at top-right, label 3 = 3x2 block at bottom-left."""
    m = np.zeros((10, 10), np.uint16)
    m[1:3, 6:8] = 7
    m[6:9, 1:3] = 3
    return m


def test_segment_geometry_in_normalized_coordinates():
    mask = np.zeros((10, 10), bool)
    mask[1:3, 6:8] = True
    s = segment_from_mask(mask, frame_index=5)
    assert s.centroid == pytest.approx((0.7, 0.2))
    assert s.bbox == pytest.approx((0.6, 0.1, 0.8, 0.3))
    assert s.area == pytest.approx(0.04)
    assert s.frame_index == 5 and s.features is None


def test_features_are_mean_color():
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = mask[0, 1] = True
    frame = np.zeros((4, 4, 3), np.uint8)
    frame[0, 0] = (255, 0, 0)
    frame[0, 1] = (255, 255, 0)
    s = segment_from_mask(mask, 0, frame=frame)
    np.testing.assert_allclose(s.features, [1.0, 0.5, 0.0])


def test_empty_or_non_boolean_mask_rejected():
    with pytest.raises(ValueError):
        segment_from_mask(np.zeros((4, 4), bool), 0)
    with pytest.raises(ValueError):
        segment_from_mask(np.ones((4, 4), np.uint8), 0)


def test_label_values_do_not_become_segment_ids():
    segments = segments_from_label_map(_label_map(), frame_index=0)
    assert [s.segment_id for s in segments] == [0, 1]
    # Spatial order (top first), not label order (3 < 7).
    assert segments[0].centroid[1] < segments[1].centroid[1]
    assert segments[0].mask[1, 6]


def test_min_area_filters_small_segments():
    m = _label_map()
    assert len(segments_from_label_map(m, 0, min_area_px=5)) == 1


def test_select_segment_at_point():
    segments = segments_from_label_map(_label_map(), 0)
    assert select_segment_at(segments, (0.65, 0.15)) is segments[0]
    assert select_segment_at(segments, (0.5, 0.5)) is None
    near = select_segment_at(segments, (0.5, 0.5), max_distance=0.5)
    assert near is not None
    assert select_segment_at(segments, (0.0, 0.0), max_distance=0.01) is None


def test_mask_iou():
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[0, :2] = True
    b[0, 1:3] = True
    assert mask_iou(a, b) == pytest.approx(1 / 3)
    assert math.isnan(mask_iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)))
    with pytest.raises(ValueError):
        mask_iou(a, np.zeros((3, 3), bool))


def test_oracle_segments_match_ground_truth_perfectly():
    annotation = make_annotation()
    masks = make_masks(annotation)
    for t in range(annotation.num_frames):
        segments = segments_from_label_map(masks[t], t)
        matches = {m.entity_id: m for m in match_segments_to_entities(segments, masks[t], annotation)}
        # The ball has visible pixels only before it is hidden (frames 0-1).
        assert ("ball" in matches) == (t < 2)
        assert all(m.iou == 1.0 for m in matches.values())


def test_missing_segment_scores_zero():
    annotation = make_annotation()
    masks = make_masks(annotation)
    matches = match_segments_to_entities([], masks[0], annotation)
    assert matches and all(m.segment_id is None and m.iou == 0.0 for m in matches)
