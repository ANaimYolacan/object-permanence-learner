"""ColorSegmenter on small synthetic drawings (no rendered data needed)."""

from __future__ import annotations

import inspect

import cv2
import numpy as np
import pytest

from object_permanence.perception import ColorSegmenter, ColorSegmenterConfig, select_segment_at
from object_permanence.utils.config import load_config

TABLE, WALL = (176, 174, 172), (154, 156, 158)
LIGHT, DARK, RED = (225, 225, 222), (90, 90, 120), (200, 60, 55)


def _scene(size: int = 128) -> np.ndarray:
    frame = np.full((size, size, 3), TABLE, np.uint8)
    frame[: size // 5] = WALL
    return frame


def _box(frame, x0, y0, x1, y1, color):
    frame[y0:y1, x0:x1] = color


def _segment(frame, **kw):
    return ColorSegmenter(ColorSegmenterConfig(**kw)).segment(frame, 0)


def _truth(frame_shape, x0, y0, x1, y1):
    m = np.zeros(frame_shape[:2], bool)
    m[y0:y1, x0:x1] = True
    return m


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_empty_scene_has_no_segments():
    assert _segment(_scene()) == []


def test_finds_light_dark_and_coloured_objects():
    frame = _scene()
    boxes = [(10, 60, 30, 85, LIGHT), (50, 60, 70, 85, DARK), (95, 70, 105, 80, RED)]
    for box in boxes:
        _box(frame, *box)
    segments = _segment(frame)
    assert len(segments) == 3
    for x0, y0, x1, y1, _ in boxes:
        hit = select_segment_at(segments, ((x0 + x1) / 2 / 128, (y0 + y1) / 2 / 128))
        assert hit is not None and _iou(hit.mask, _truth(frame.shape, x0, y0, x1, y1)) > 0.8


def test_shadow_is_background():
    frame = _scene()
    _box(frame, 40, 60, 70, 75, tuple(int(0.75 * c) for c in TABLE))
    assert _segment(frame) == []


def test_object_matching_a_distant_background_colour_is_found():
    # A wall-coloured box on the table is not connected to the wall.
    frame = _scene()
    frame[: 128 // 5] = (100, 110, 135)
    _box(frame, 50, 60, 75, 90, (100, 110, 135))
    segments = _segment(frame)
    assert len(segments) == 1 and segments[0].contains((0.48, 0.58))


@pytest.mark.parametrize("cup_color", [(110, 110, 112), DARK, (140, 100, 70)], ids=["grey", "bluish", "brown"])
def test_vivid_object_touching_another_is_separate(cup_color):
    frame = _scene()
    _box(frame, 40, 50, 70, 80, cup_color)
    _box(frame, 50, 80, 60, 90, RED)
    segments = _segment(frame)
    assert len(segments) == 2
    assert select_segment_at(segments, (0.43, 0.66)) is not select_segment_at(segments, (0.43, 0.5))


def test_overlapping_same_colour_objects_are_split():
    frame = _scene()
    for center in ((45, 70), (75, 70)):
        cv2.circle(frame, center, 18, LIGHT, -1)
    segments = _segment(frame)
    assert len(segments) == 2
    xs = sorted(s.centroid[0] * 128 for s in segments)
    assert xs == pytest.approx([44, 76], abs=3)
    assert len(_segment(frame, notch_depth=100.0)) == 1  # the notch rule did the splitting


def test_single_convex_object_is_not_split():
    frame = _scene()
    cup = np.array([[50, 40], [75, 40], [85, 90], [40, 90]])
    cv2.fillPoly(frame, [cup], LIGHT)
    assert len(_segment(frame)) == 1


def test_small_notches_do_not_cut_at_higher_resolution():
    # Lengths scale with image size: the same scene at 2x gives the same segments.
    frame = _scene(256)
    for center in ((90, 140), (150, 140)):
        cv2.circle(frame, center, 36, LIGHT, -1)
    big = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_NEAREST)
    small_s, big_s = _segment(frame), _segment(big)
    assert len(small_s) == len(big_s) == 2
    for a, b in zip(small_s, big_s, strict=True):
        assert a.centroid == pytest.approx(b.centroid, abs=0.01)


def test_is_deterministic_and_does_not_modify_the_frame():
    frame = _scene()
    _box(frame, 40, 60, 60, 85, LIGHT)
    before = frame.copy()
    a, b = _segment(frame), _segment(frame)
    np.testing.assert_array_equal(frame, before)
    np.testing.assert_array_equal(a[0].mask, b[0].mask)


def test_frame_without_dominant_colour_does_not_crash():
    noise = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    _segment(noise)


def test_input_is_pixels_only():
    assert list(inspect.signature(ColorSegmenter.segment).parameters) == ["self", "frame", "frame_index"]
    with pytest.raises(ValueError, match="uint8 RGB"):
        _segment(np.zeros((8, 8, 3), np.float32))


def test_config_file_matches_defaults_and_rejects_typos():
    values = load_config("configs/model/color_segmenter.yaml")["parameters"]
    assert ColorSegmenterConfig.from_mapping(values) == ColorSegmenterConfig()
    with pytest.raises(ValueError, match="unknown"):
        ColorSegmenterConfig.from_mapping({"notch_dept": 3})
    with pytest.raises(ValueError, match="positive"):
        ColorSegmenterConfig(notch_depth=0)


def test_large_uniform_object_is_not_background():
    # Regression: any colour covering >= 6% of the image used to count as background.
    frame = _scene()
    _box(frame, 30, 40, 90, 100, LIGHT)  # 22% of the image
    segments = _segment(frame)
    assert len(segments) == 1
    assert _iou(segments[0].mask, _truth(frame.shape, 30, 40, 90, 100)) > 0.9


def test_overlapping_vivid_objects_of_same_colour_are_split():
    frame = _scene()
    for center in ((45, 70), (75, 70)):
        cv2.circle(frame, center, 18, (140, 100, 70), -1)
    assert len(_segment(frame)) == 2


GREY_CUP, BLACK_BOARD = (142, 143, 147), (78, 79, 83)  # nearly neutral, so not told apart by hue


def test_grey_object_is_separated_from_a_touching_black_one():
    # Regression (cup_screen_v1_test): a grey cup behind a black screen became one segment.
    frame = _scene()
    # Flush with the board's edge: no pair of notches that would separate them anyway.
    _box(frame, 30, 50, 50, 70, GREY_CUP)
    _box(frame, 30, 62, 100, 95, BLACK_BOARD)
    segments = _segment(frame)
    assert len(segments) == 2
    cup = select_segment_at(segments, (40 / 128, 55 / 128))
    assert _iou(cup.mask, _truth(frame.shape, 30, 50, 50, 62)) > 0.8
    assert len(_segment(frame, lightness_step=100.0)) == 1  # what used to happen


def test_shading_does_not_split_an_object():
    frame = _scene()
    for x in range(50, 75):  # lightness falls smoothly by about 25 units across the object
        _box(frame, x, 50, x + 1, 80, (128 - 2 * (x - 50),) * 2 + (132 - 2 * (x - 50),))
    assert len(_segment(frame)) == 1
