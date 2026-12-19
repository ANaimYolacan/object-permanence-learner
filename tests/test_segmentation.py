from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from object_permanence.data.annotations import EntityInfo
from object_permanence.evaluation import (
    SegmentationEvaluator,
    mask_iou,
    match_segments_to_entities,
)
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


# --------------------------------------------------------------------------- #
# SegmentationEvaluator
# --------------------------------------------------------------------------- #
def _gt_frame():
    """6x8 image: ball (1) 1x2 px; cup_a (2) and cup_b (3) 2x2 px, side by side."""
    gt = np.zeros((6, 8), np.uint16)
    gt[0, 0:2] = 1
    gt[3:5, 2:4] = 2
    gt[3:5, 4:6] = 3
    return gt


def _score(label_map, gt, annotation):
    evaluator = SegmentationEvaluator()
    evaluator.update(segments_from_label_map(label_map, 0), gt, annotation)
    return evaluator, evaluator.compute()


def test_segmentation_evaluator_perfect(annotation):
    gt = _gt_frame()
    evaluator, scores = _score(gt, gt, annotation)
    assert scores["cup"].count == 2 and scores["sphere"].count == 1
    assert all(s.detection_rate == s.mean_iou == 1.0 for s in scores.values())
    assert all(s.merged_rate == s.centroid_error_px == 0.0 for s in scores.values())
    # The cups touch each other, the ball touches nothing.
    assert scores["cup/touching"].count == 2 and "sphere/touching" not in scores
    assert evaluator.extra_segments_per_frame == 0.0


def test_segmentation_evaluator_merged_missing_and_extra(annotation):
    gt = _gt_frame()
    pred = np.zeros_like(gt)
    pred[3:5, 2:6] = 1  # both cups in one segment: IoU 4/8 for each
    pred[5, 7] = 2  # false positive; ball missed
    evaluator, scores = _score(pred, gt, annotation)
    assert scores["cup"].merged_rate == 1.0 and scores["cup"].mean_iou == 0.5
    assert scores["cup"].centroid_error_px == pytest.approx(1.0)
    # The missed ball counts as IoU 0 instead of disappearing from the mean.
    assert scores["sphere"].detection_rate == scores["sphere"].mean_iou == 0.0
    assert np.isnan(scores["sphere"].centroid_error_px)
    assert evaluator.extra_segments_per_frame == 1.0


def test_segmentation_evaluator_skips_hidden_entities(annotation):
    gt = _gt_frame()
    gt[gt == 1] = 0
    _, scores = _score(gt, gt, annotation)
    assert "sphere" not in scores


def test_segmentation_evaluator_merge_equals_single_run(annotation):
    gt = _gt_frame()
    merged_cups = np.where(gt == 3, 2, gt)
    whole = SegmentationEvaluator()
    parts = [SegmentationEvaluator(), SegmentationEvaluator()]
    for part, labels in zip(parts, (gt, merged_cups), strict=True):
        for evaluator in (whole, part):
            evaluator.update(segments_from_label_map(labels, 0), gt, annotation)
    parts[0].merge(parts[1])
    assert parts[0].compute() == whole.compute() and parts[0].num_frames == 2
    with pytest.raises(ValueError, match="thresholds"):
        whole.merge(SegmentationEvaluator(iou_threshold=0.75))


def test_segmentation_evaluator_scores_screens(annotation):
    # Screens have masks too; an undeclared category used to be a KeyError.
    with_screen = dataclasses.replace(
        annotation,
        screens=(EntityInfo("screen", "board"),),
        mask_indices={**annotation.mask_indices, "screen": 4},
    )
    gt = np.where(_gt_frame() == 3, 4, _gt_frame())
    evaluator = SegmentationEvaluator()
    evaluator.update(segments_from_label_map(gt, 0), gt, with_screen)
    assert evaluator.compute()["board"].detection_rate == 1.0
