"""Tests for evaluation metrics. Expected values are computed by hand in comments."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from object_permanence.data.annotations import OcclusionStatus
from object_permanence.evaluation import (
    CONTAINER_SCOPES,
    NO_CONTAINER,
    NO_TRACK,
    OCCLUSION_CODES,
    SUBSETS,
    AlignedSequence,
    ContainerChoice,
    Evaluator,
    IdentitySwitches,
    PositionError,
    align_with_mapping,
    default_metrics,
    format_results,
    ground_truth_arrays,
)
from object_permanence.state_estimation import FrameEstimate, ObjectEstimate, SequenceEstimate

V, P, F, O = (OCCLUSION_CODES[s] for s in OcclusionStatus)  # visible, partial, full, out


def _aligned(
    gt: np.ndarray,
    pred: np.ndarray,
    occlusion: np.ndarray,
    width: int,
    height: int,
    valid: np.ndarray | None = None,
    sequence_id: str = "s",
) -> AlignedSequence:
    t, n = occlusion.shape
    valid = np.ones((t, n), bool) if valid is None else valid
    return AlignedSequence(
        sequence_id,
        image_width=width,
        image_height=height,
        gt_positions=gt,
        gt_occlusion=occlusion,
        pred_positions=np.where(valid[..., None], pred, np.nan),
        pred_valid=valid,
        pred_track_ids=np.where(valid, 0, NO_TRACK),
        pred_confidence=np.where(valid, 0.5, np.nan),
    )


def _run(metric: PositionError, *sequences: AlignedSequence):
    for seq in sequences:
        metric.update(seq)
    return metric.compute()


def _estimate(annotation, offset: float, track_id: int = 7, skip: tuple[int, ...] = ()):
    frames = []
    for frame in annotation.frames:
        objects = ()
        if frame.frame_index not in skip:
            x, y = frame.object_state("ball").position_image
            objects = (ObjectEstimate(track_id, (x + offset, y), 0.5, 0.8),)
        frames.append(FrameEstimate(frame.frame_index, objects))
    return SequenceEstimate(annotation.sequence_id, tuple(frames))


# --------------------------------------------------------------------------- #
# Resolution-independent distance
# --------------------------------------------------------------------------- #
def test_pixel_distance_on_non_square_image():
    # 320x240 image, diagonal 400 px. Equal normalized offsets of 0.1:
    #   object 0 off by 0.1 in x -> 32 px -> 0.08 diagonals
    #   object 1 off by 0.1 in y -> 24 px -> 0.06 diagonals
    # (Euclidean distance on normalized coords would wrongly give 0.1 for both.)
    gt = np.full((1, 2, 2), 0.5)
    pred = gt + np.array([[[0.1, 0.0], [0.0, 0.1]]])
    seq = _aligned(gt, pred, np.full((1, 2), V), width=320, height=240)
    np.testing.assert_allclose(seq.pixel_errors(), [[32.0, 24.0]])
    np.testing.assert_allclose(seq.diagonal_errors(), [[0.08, 0.06]])
    assert _run(PositionError(unit="pixel"), seq).value == pytest.approx(28.0)
    assert _run(PositionError(unit="diagonal"), seq).value == pytest.approx(0.07)


def test_errors_are_nan_where_prediction_missing():
    gt = np.zeros((2, 1, 2))
    seq = _aligned(gt, gt, np.full((2, 1), V), 10, 10, valid=np.array([[True], [False]]))
    errors = seq.pixel_errors()
    assert errors[0, 0] == 0.0 and math.isnan(errors[1, 0])


# --------------------------------------------------------------------------- #
# Occlusion subsets
# --------------------------------------------------------------------------- #
def test_subsets_follow_occlusion_status():
    # 10x10 image; one object over 4 frames with statuses V, P, F, O and
    # x-offsets 0.1..0.4 -> pixel errors 1, 2, 3, 4.
    gt = np.zeros((4, 1, 2))
    pred = gt + np.array([0.1, 0.2, 0.3, 0.4])[:, None, None] * np.array([1.0, 0.0])
    seq = _aligned(gt, pred, np.array([[V], [P], [F], [O]]), 10, 10)
    expected = {
        "all": 2.5,
        "visible": 1.0,
        "partially_occluded": 2.0,
        "fully_occluded": 3.0,
        "out_of_frame": 4.0,
        "hidden": 3.5,  # fully_occluded + out_of_frame
    }
    assert set(expected) == set(SUBSETS)
    for subset, value in expected.items():
        result = _run(PositionError(subset, unit="pixel"), seq)
        assert result.value == pytest.approx(value), subset
        assert result.coverage == 1.0


def test_gt_visible_includes_partial_occlusion():
    seq = _aligned(np.zeros((4, 1, 2)), np.zeros((4, 1, 2)), np.array([[V], [P], [F], [O]]), 4, 4)
    assert seq.gt_visible[:, 0].tolist() == [True, True, False, False]


def test_fixture_subsets_end_to_end(annotation):
    # Fixture: 8x6 image (diagonal 10 px); ball visible in frames 0-1, fully
    # occluded in 2-3. x-offset 0.1 -> 0.8 px -> 0.08 diagonals everywhere.
    aligned = align_with_mapping(_estimate(annotation, 0.1), annotation, {7: "ball"})
    assert (aligned.image_width, aligned.image_height) == (8, 6)
    evaluator = Evaluator([PositionError(s) for s in SUBSETS])
    evaluator.update(aligned)
    results = evaluator.compute()
    for subset, count in (("all", 4), ("visible", 2), ("fully_occluded", 2), ("hidden", 2)):
        r = results[f"position_error_diagonal/{subset}"]
        assert r.value == pytest.approx(0.08) and r.count == count and r.coverage == 1.0
    # No partially occluded or out-of-frame frames: nothing to measure.
    for subset in ("partially_occluded", "out_of_frame"):
        r = results[f"position_error_diagonal/{subset}"]
        assert math.isnan(r.value) and math.isnan(r.coverage) and r.count == 0


def test_ground_truth_arrays(annotation):
    ids, positions, occlusion = ground_truth_arrays(annotation)
    assert ids == ("ball",)
    assert positions.shape == (4, 1, 2)
    assert occlusion[:, 0].tolist() == [V, V, F, F]


# --------------------------------------------------------------------------- #
# Coverage and missing predictions
# --------------------------------------------------------------------------- #
def test_missing_predictions_reported_not_dropped(annotation):
    # Frame 3 (fully occluded) has no prediction. Hidden subset: 2 expected,
    # 1 predicted with error 0.08 diagonals.
    aligned = align_with_mapping(_estimate(annotation, 0.1, skip=(3,)), annotation, {7: "ball"})
    r = _run(PositionError("hidden"), aligned)
    assert r.value == pytest.approx(0.08)
    assert r.count == 1
    assert r.coverage == 0.5
    assert r.details["num_expected"] == 2
    assert r.details["num_missing"] == 1
    assert r.details["missing_penalty"] is None


def test_configurable_missing_penalty(annotation):
    aligned = align_with_mapping(_estimate(annotation, 0.1, skip=(3,)), annotation, {7: "ball"})
    # Penalty 0.5 diagonals: (0.08 + 0.5) / 2 = 0.29 ; in pixels (0.8 + 5.0) / 2 = 2.9
    diag = _run(PositionError("hidden", "diagonal", missing_penalty=0.5), aligned)
    pix = _run(PositionError("hidden", "pixel", missing_penalty=0.5), aligned)
    assert diag.value == pytest.approx(0.29) and diag.count == 2
    assert pix.value == pytest.approx(2.9)
    assert diag.coverage == 0.5
    assert diag.details["mean_predicted_only"] == pytest.approx(0.08)


def test_penalty_scales_with_each_sequence_diagonal():
    # All predictions missing in two sequences with diagonals 10 px and 400 px.
    a = _aligned(np.zeros((1, 1, 2)), np.zeros((1, 1, 2)), np.full((1, 1), F), 6, 8,
                 valid=np.zeros((1, 1), bool))
    b = _aligned(np.zeros((1, 1, 2)), np.zeros((1, 1, 2)), np.full((1, 1), F), 320, 240,
                 valid=np.zeros((1, 1), bool))
    assert _run(PositionError(unit="pixel", missing_penalty=0.5), a, b).value == pytest.approx(102.5)
    assert _run(PositionError(unit="diagonal", missing_penalty=0.5), a, b).value == pytest.approx(0.5)


def test_no_predictions_is_nan_not_zero():
    seq = _aligned(np.zeros((2, 1, 2)), np.zeros((2, 1, 2)), np.full((2, 1), F), 10, 10,
                   valid=np.zeros((2, 1), bool))
    r = _run(PositionError(), seq)
    assert math.isnan(r.value) and r.coverage == 0.0 and r.details["num_missing"] == 2


def test_empty_metric_is_nan_with_coverage_field():
    r = PositionError().compute()
    assert math.isnan(r.value) and r.coverage is not None and math.isnan(r.coverage)


@pytest.mark.parametrize("penalty", [-0.1, float("nan"), float("inf")])
def test_invalid_penalty_rejected(penalty):
    with pytest.raises(ValueError, match="missing_penalty"):
        PositionError(missing_penalty=penalty)


def test_invalid_subset_and_unit_rejected():
    with pytest.raises(ValueError, match="subset"):
        PositionError("occluded")  # type: ignore[arg-type]  # old, ambiguous name
    with pytest.raises(ValueError, match="unit"):
        PositionError(unit="normalized")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def test_default_metrics_cover_every_subset_and_unit():
    metrics = default_metrics()
    names = [m.name for m in metrics]
    assert len(names) == len(set(names)) == 2 * len(SUBSETS) + len(CONTAINER_SCOPES) + 1
    assert "position_error_pixel/hidden" in names and "identity_switches" in names
    assert all(m.missing_penalty == 0.3 for m in default_metrics(0.3) if isinstance(m, PositionError))


def test_every_position_result_carries_coverage(annotation):
    evaluator = Evaluator(default_metrics())
    evaluator.update(align_with_mapping(_estimate(annotation, 0.1), annotation, {7: "ball"}))
    for name, result in evaluator.compute().items():
        if name.startswith("position_error"):
            assert result.coverage is not None, name


def test_format_results_always_shows_coverage(annotation):
    aligned = align_with_mapping(_estimate(annotation, 0.1, skip=(3,)), annotation, {7: "ball"})
    evaluator = Evaluator([PositionError("hidden"), PositionError("out_of_frame"), IdentitySwitches()])
    evaluator.update(aligned)
    report = format_results(evaluator.compute()).splitlines()
    assert "coverage=50.0%" in report[0]
    assert "coverage=n/a" in report[1]
    assert "coverage=75.0%" in report[2]  # identity switches: 3 of 4 frames tracked
    penalised = Evaluator([PositionError("hidden", missing_penalty=0.5)])
    penalised.update(aligned)
    assert "missing_penalty=0.5" in format_results(penalised.compute())


# --------------------------------------------------------------------------- #
# Other metrics and validation
# --------------------------------------------------------------------------- #
def test_unmapped_tracks_are_ignored(annotation):
    aligned = align_with_mapping(_estimate(annotation, 0.0, track_id=3), annotation, {7: "ball"})
    assert not aligned.pred_valid.any()


def test_identity_switches():
    ids = np.array([[1], [1], [NO_TRACK], [1], [2], [2]])
    valid = ids != NO_TRACK
    seq = AlignedSequence(
        "s", 10, 10,
        gt_positions=np.zeros((6, 1, 2)),
        gt_occlusion=np.full((6, 1), V),
        pred_positions=np.where(valid[..., None], np.zeros((6, 1, 2)), np.nan),
        pred_valid=valid,
        pred_track_ids=ids,
        pred_confidence=np.full((6, 1), 0.5),
    )
    metric = IdentitySwitches()
    metric.update(seq)
    assert metric.compute().value == 1.0  # 1 -> (gap) -> 1 is not a switch; 1 -> 2 is


def test_aligned_sequence_validation():
    ok = dict(
        sequence_id="s", image_width=4, image_height=4,
        gt_positions=np.zeros((2, 1, 2)), gt_occlusion=np.full((2, 1), V),
        pred_positions=np.zeros((2, 1, 2)), pred_valid=np.ones((2, 1), bool),
        pred_track_ids=np.zeros((2, 1), int), pred_confidence=np.zeros((2, 1)),
    )
    AlignedSequence(**ok)
    with pytest.raises(ValueError, match="shape"):
        AlignedSequence(**{**ok, "pred_positions": np.zeros((3, 1, 2))})
    with pytest.raises(ValueError, match="occlusion codes"):
        AlignedSequence(**{**ok, "gt_occlusion": np.full((2, 1), 9)})
    with pytest.raises(ValueError, match="image size"):
        AlignedSequence(**{**ok, "image_width": 0})
    with pytest.raises(ValueError, match="finite"):
        AlignedSequence(**{**ok, "pred_positions": np.full((2, 1, 2), np.nan)})


def test_mapping_validation(annotation):
    est = _estimate(annotation, 0.0)
    with pytest.raises(ValueError, match="unknown object"):
        align_with_mapping(est, annotation, {7: "nope"})
    with pytest.raises(ValueError, match="different sequences"):
        align_with_mapping(SequenceEstimate("other", est.frames), annotation, {7: "ball"})


def test_estimate_validation():
    with pytest.raises(ValueError):
        ObjectEstimate(0, (0.5, 0.5), visible_probability=1.2, confidence=0.5)
    with pytest.raises(ValueError, match="duplicate"):
        e = ObjectEstimate(0, (0.5, 0.5), 0.5, 0.5)
        FrameEstimate(0, (e, e))


# --------------------------------------------------------------------------- #
# Final-review checks (end to end through align_with_mapping)
# --------------------------------------------------------------------------- #
def _sparse_estimate(annotation, frames: tuple[int, ...], offset: float = 0.0, track_id: int = 7):
    """Predict only on the given frames (ball position + x-offset)."""
    out = []
    for f in annotation.frames:
        if f.frame_index in frames:
            x, y = f.object_state("ball").position_image
            out.append(FrameEstimate(f.frame_index, (ObjectEstimate(track_id, (x + offset, y), 0.5, 0.8),)))
    return SequenceEstimate(annotation.sequence_id, tuple(out))


def _evaluate(estimate, annotation, metrics):
    evaluator = Evaluator(metrics)
    evaluator.update(align_with_mapping(estimate, annotation, {7: "ball"}))
    return evaluator.compute()


def test_penalty_denominator_is_expected_count(annotation):
    # 4 expected frames, 1 predicted with error 0.08 diagonals, 3 missing.
    # Penalty 0 isolates the denominator: 0.08 / 4 = 0.02, not 0.08 / 1.
    estimate = _sparse_estimate(annotation, (0,), offset=0.1)
    zero = _evaluate(estimate, annotation, [PositionError(missing_penalty=0.0)])
    r = zero["position_error_diagonal/all"]
    assert r.value == pytest.approx(0.02) and r.count == 4
    # Penalty 1: (0.08 + 3 * 1.0) / 4 = 0.77
    one = _evaluate(estimate, annotation, [PositionError(missing_penalty=1.0)])
    assert one["position_error_diagonal/all"].value == pytest.approx(0.77)


def test_zero_predictions_default_metrics(annotation):
    empty = SequenceEstimate(annotation.sequence_id, ())
    results = _evaluate(empty, annotation, default_metrics())
    for name, r in results.items():
        if not name.startswith("position_error"):
            continue
        assert math.isnan(r.value), name
        assert r.details["num_predicted"] == 0
        if r.details["num_expected"]:
            assert r.coverage == 0.0, name
        else:  # subset absent from this sequence (partial / out of frame)
            assert math.isnan(r.coverage), name
    assert results["position_error_diagonal/all"].coverage == 0.0
    # Zero switches must not look like success: coverage exposes it.
    switches = results["identity_switches"]
    assert switches.value == 0.0 and switches.coverage == 0.0
    assert "coverage=0.0%" in format_results(results)


def test_visible_only_model_cannot_hide_low_coverage(annotation):
    # Perfect predictions on visible frames 0-1, nothing while hidden (2-3).
    results = _evaluate(_sparse_estimate(annotation, (0, 1)), annotation, default_metrics())
    all_ = results["position_error_diagonal/all"]
    hidden = results["position_error_diagonal/hidden"]
    visible = results["position_error_diagonal/visible"]
    assert all_.value == 0.0 and all_.coverage == 0.5          # looks perfect -> 50% coverage
    assert visible.value == 0.0 and visible.coverage == 1.0
    assert math.isnan(hidden.value) and hidden.coverage == 0.0  # no permanence evidence at all
    assert results["identity_switches"].coverage == 0.5
    report = {line.split()[0]: line for line in format_results(results).splitlines()}
    assert "coverage=50.0%" in report["position_error_diagonal/all"]
    assert "coverage=0.0%" in report["position_error_diagonal/hidden"]
    # With a penalty the gap shows up in the value itself: (0 + 0 + 1 + 1) / 4
    penalised = _evaluate(_sparse_estimate(annotation, (0, 1)), annotation, default_metrics(1.0))
    assert penalised["position_error_diagonal/all"].value == pytest.approx(0.5)
    assert penalised["position_error_diagonal/hidden"].value == pytest.approx(1.0)


def _annotation_with_all_statuses(annotation):
    """Frames 0-3: visible, partially occluded, fully occluded, out of frame."""
    frames = list(annotation.frames)

    def set_ball(i, **changes):
        f = frames[i]
        frames[i] = dataclasses.replace(f, objects=(dataclasses.replace(f.objects[0], **changes),))

    set_ball(1, occlusion=OcclusionStatus.PARTIALLY_OCCLUDED, occluder_id="cup_a", visible_fraction=0.4)
    set_ball(2, occlusion=OcclusionStatus.FULLY_OCCLUDED, occluder_id="cup_a", visible_fraction=0.0)
    set_ball(3, occlusion=OcclusionStatus.OUT_OF_FRAME, occluder_id=None, visible_fraction=0.0,
             position_image=(1.25, 0.6))
    result = dataclasses.replace(annotation, frames=tuple(frames))
    result.validate()
    return result


def test_fully_occluded_and_out_of_frame_stay_distinct(annotation):
    ann = _annotation_with_all_statuses(annotation)
    _, positions, occlusion = ground_truth_arrays(ann)
    assert occlusion[:, 0].tolist() == [V, P, F, O]
    assert positions[3, 0, 0] == pytest.approx(1.25)  # out-of-frame GT kept, not clipped

    # Different errors per frame: x-offsets 0.1, 0.2, 0.3, 0.4 on an 8 px wide
    # image (6 px high) -> 0.8, 1.6, 2.4, 3.2 px.
    frames = []
    for f in ann.frames:
        x, y = f.object_state("ball").position_image
        dx = 0.1 * (f.frame_index + 1)
        frames.append(FrameEstimate(f.frame_index, (ObjectEstimate(7, (x + dx, y), 0.5, 0.8),)))
    results = _evaluate(SequenceEstimate(ann.sequence_id, tuple(frames)), ann,
                        [PositionError(s, "pixel") for s in SUBSETS])
    expected = {"visible": 0.8, "partially_occluded": 1.6, "fully_occluded": 2.4,
                "out_of_frame": 3.2, "hidden": 2.8, "all": 2.0}
    for subset, value in expected.items():
        r = results[f"position_error_pixel/{subset}"]
        assert r.value == pytest.approx(value), subset
        assert r.details["num_expected"] == (2 if subset == "hidden" else 4 if subset == "all" else 1)


def test_duplicate_estimate_frames_rejected(annotation):
    est = _sparse_estimate(annotation, (0, 1))
    duplicated = SequenceEstimate(est.sequence_id, est.frames + est.frames[:1])
    with pytest.raises(ValueError, match="twice"):
        align_with_mapping(duplicated, annotation, {7: "ball"})


# --------------------------------------------------------------------------- #
# Container choice
# --------------------------------------------------------------------------- #
def _choice_seq(occlusion, held_by, pred_x, width=100, height=100, pred_y=0.5, centres=None):
    """One object, two static containers at x = 0.2 and 0.8. pred_x None = no prediction."""
    t = len(occlusion)
    valid = np.array([[x is not None] for x in pred_x])
    pred = np.array([[[np.nan if x is None else x, pred_y]] for x in pred_x], dtype=float)
    centres = [[0.2, 0.5], [0.8, 0.5]] if centres is None else centres
    base = _aligned(
        np.full((t, 1, 2), 0.5), pred, np.array(occlusion)[:, None], width, height, valid=valid
    )
    return dataclasses.replace(
        base,
        gt_container_positions=np.tile(np.array(centres, dtype=float), (t, 1, 1)),
        gt_container_index=np.array(held_by)[:, None],
    )


def test_container_choice_accuracy_by_hand():
    # Scored: frames 1-4 (hidden, in container 0). Nearest: 0, 1, missing, 0.
    none = NO_CONTAINER
    seq = _choice_seq([V, F, F, F, F, V], [none, 0, 0, 0, 0, none], [0.9, 0.1, 0.7, None, 0.3, 0.9])
    r = _run(ContainerChoice("hidden"), seq)
    assert r.value == pytest.approx(2 / 3) and r.count == 3 and r.coverage == 0.75
    assert r.details["accuracy_missing_as_wrong"] == 0.5
    assert r.details["chance_level"] == 0.5
    # Reveal: only frame 4, the last hidden frame before the object reappears.
    r = _run(ContainerChoice("reveal"), seq)
    assert r.value == 1.0 and r.details["num_expected"] == 1


def test_reveal_scores_each_reappearance_and_ignores_unrevealed_end():
    none = NO_CONTAINER
    # Hidden 0-1 (revealed at 2), hidden 3 (revealed at 4), hidden 5-6 (video ends).
    seq = _choice_seq([F, F, V, F, V, F, F], [0, 0, none, 1, none, 1, 1], [0.8, 0.2, 0.5, 0.2, 0.5, 0.8, 0.8])
    r = _run(ContainerChoice("reveal"), seq)
    assert r.details["num_expected"] == 2 and r.value == 0.5  # frame 1 right, frame 3 wrong


def test_reveal_uses_last_contained_frame_of_the_hidden_period():
    # The cup is already off at frame 1 but the ball is still hidden behind something.
    seq = _choice_seq([F, F, V], [0, NO_CONTAINER, NO_CONTAINER], [0.2, 0.8, 0.5])
    r = _run(ContainerChoice("reveal"), seq)
    assert r.details["num_expected"] == 1 and r.value == 1.0


def test_hidden_without_container_is_not_scored():
    # Hidden behind a screen and out of frame: position error covers these, not this metric.
    r = _run(ContainerChoice("hidden"), _choice_seq([F, O], [NO_CONTAINER] * 2, [0.2, 0.8]))
    assert math.isnan(r.value) and math.isnan(r.coverage) and r.count == 0


def test_container_choice_uses_pixel_distance_on_non_square_images():
    # 400x100 image, prediction (0.5, 0.5). Container 0 is off 0.1 in x = 40 px,
    # container 1 off 0.2 in y = 20 px: 1 is nearer, though normalized coords say 0.
    seq = _choice_seq([F], [1], [0.5], width=400, height=100, centres=[[0.6, 0.5], [0.5, 0.7]])
    assert _run(ContainerChoice("hidden"), seq).value == 1.0


@pytest.mark.parametrize("held_by", [0, 1])
def test_container_choice_tie_is_wrong_regardless_of_order(held_by):
    seq = _choice_seq([F], [held_by], [0.5], centres=[[0.25, 0.5], [0.75, 0.5]])
    assert _run(ContainerChoice("hidden"), seq).value == 0.0


def test_container_choice_scores_holder_not_visual_occluder(annotation):
    # cup_a blocks the view but the ball is in cup_b; predicting cup_b is correct.
    frames = list(annotation.frames)
    for i in (2, 3):
        ball = dataclasses.replace(frames[i].objects[0], container_id="cup_b")
        frames[i] = dataclasses.replace(frames[i], objects=(ball,))
    moved = dataclasses.replace(annotation, frames=tuple(frames))
    estimate = SequenceEstimate(
        moved.sequence_id,
        tuple(FrameEstimate(i, (ObjectEstimate(7, (0.7, 0.55), 0.1, 0.8),)) for i in range(4)),
    )
    assert _evaluate(estimate, moved, [ContainerChoice()])["container_choice/hidden"].value == 1.0


def test_unannotated_containment_is_skipped_not_scored(annotation):
    frames = tuple(
        dataclasses.replace(f, objects=(dataclasses.replace(f.objects[0], container_id=None),))
        for f in annotation.frames
    )
    unknown = dataclasses.replace(annotation, frames=frames, has_containment=False)
    r = _evaluate(_estimate(unknown, 0.0), unknown, [ContainerChoice()])["container_choice/hidden"]
    assert math.isnan(r.value) and r.details["num_sequences_skipped"] == 1


def test_container_choice_coverage_cannot_be_hidden(annotation):
    results = _evaluate(_sparse_estimate(annotation, (0, 1)), annotation, default_metrics())
    r = results["container_choice/hidden"]
    assert math.isnan(r.value) and r.coverage == 0.0
    assert r.details["accuracy_missing_as_wrong"] == 0.0
    line = next(x for x in format_results(results).splitlines() if x.startswith("container_choice/hidden"))
    assert "coverage=0.0%" in line and "chance=0.500" in line


def test_container_choice_validation():
    with pytest.raises(ValueError, match="scope"):
        ContainerChoice("final")  # type: ignore[arg-type]
    seq = _choice_seq([F], [0], [0.2])
    with pytest.raises(ValueError, match="go together"):
        dataclasses.replace(seq, gt_container_index=None)
    with pytest.raises(ValueError, match="out of range"):
        dataclasses.replace(seq, gt_container_index=np.array([[2]]))
