"""Assignment, tracker and hand-written baselines, on small drawn segments."""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import math

import numpy as np
import pytest

from object_permanence.data.annotations import OcclusionStatus
from object_permanence.data.query import TargetQuery, target_query
from object_permanence.perception import segments_from_label_map
from object_permanence.state_estimation.position_estimator import (
    FollowOccluder,
    KeepRolling,
    LastSeen,
    estimate_sequence,
)
from object_permanence.tracking import ObjectTracker, TrackerConfig, assign
from object_permanence.utils.config import load_config

SIZE = 100
CUP, BALL = (225, 225, 222), (200, 60, 55)


def _frame(boxes, t=0, size=SIZE):
    """Segments of one frame. ``boxes``: (x, y, width, height, colour) in pixels, centred."""
    image = np.zeros((size, size, 3), np.uint8)
    labels = np.zeros((size, size), np.int32)
    for label, (x, y, w, h, color) in enumerate(boxes, start=1):
        rows, cols = slice(y - h // 2, y + (h + 1) // 2), slice(x - w // 2, x + (w + 1) // 2)
        labels[rows, cols] = label
        image[rows, cols] = color
    return segments_from_label_map(labels, t, frame=image)


def _cup(x, y=50):
    return (x, y, 12, 16, CUP)


def _ball(x, y=50):
    return (x, y, 6, 6, BALL)


def _run(rule, scenes, query_px=(20, 50)):
    segments = [_frame(boxes, t) for t, boxes in enumerate(scenes)]
    estimate = estimate_sequence("s", segments, TargetQuery((query_px[0] / SIZE, query_px[1] / SIZE)), rule)
    return np.array([f.objects[0].position for f in estimate.frames]) * SIZE, estimate


# --------------------------------------------------------------------------- #
# Assignment
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(40))
def test_assign_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(1, 6, 2)
    cost = rng.uniform(0, 10, (rows, cols))
    cost[rng.random((rows, cols)) < 0.3] = np.inf
    best = (0, 0.0)  # (-pairs, cost): most pairs first, then cheapest
    for k in range(1, min(rows, cols) + 1):
        for rs in itertools.combinations(range(rows), k):
            for cs in itertools.permutations(range(cols), k):
                total = sum(cost[r, c] for r, c in zip(rs, cs, strict=True))
                if math.isfinite(total):
                    best = min(best, (-k, total))
    pairs = assign(cost)
    assert len({r for r, _ in pairs}) == len({c for _, c in pairs}) == len(pairs) == -best[0]
    assert sum(cost[r, c] for r, c in pairs) == pytest.approx(best[1])


def test_assign_edge_cases():
    assert assign(np.empty((0, 3))) == [] and assign(np.full((2, 2), np.inf)) == []
    with pytest.raises(ValueError):
        assign(np.array([[np.nan]]))


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
def _track(scenes, **config):
    tracker = ObjectTracker(TrackerConfig(**config))
    history = []
    for t, boxes in enumerate(scenes):
        segments = _frame(boxes, t)
        tracker.start(segments, None, t) if t == 0 else tracker.step(segments, t)
        history.append(tracker.tracks())
    return history


def _x(track):
    return track.position[0] * SIZE


def test_identical_objects_keep_identity_through_a_merge():
    # Two identical cups pass each other; for 4 frames they form one blob.
    scenes = []
    for t in range(25):
        a, b = 20 + 2 * t, 80 - 2 * t
        if abs(a - b) < 13:
            left, right = min(a, b) - 6, max(a, b) + 6
            scenes.append([((left + right) // 2, 50, right - left, 16, CUP)])
        else:
            scenes.append([_cup(a), _cup(b)])
    assert sum(len(s) == 1 for s in scenes) >= 4
    history = _track(scenes)
    going_right = next(i for i, track in history[0].items() if _x(track) < 50)
    assert set(history[-1]) == set(history[0])  # no ids lost or invented
    for t, tracks in enumerate(history):
        assert _x(tracks[going_right]) == pytest.approx(20 + 2 * t, abs=3), t


def test_partly_covered_object_does_not_drag_its_position():
    full, half = [_cup(50)], [(53, 50, 6, 16, CUP)]  # left half hidden, centroid off by 3 px
    history = _track([full] * 3 + [half] * 3 + [full])
    assert all(_x(tracks[0]) == pytest.approx(50, abs=0.6) for tracks in history)


def _speck_swallowed_by_accelerating_cup():
    """A speck lives long enough to become a track, then disappears into a cup
    that speeds up: the cup must not be mistaken for a merged blob."""
    xs = [40] * 5 + [41, 43, 46, 50, 55, 61, 68]
    speck = (40, 60, 4, 4, CUP)  # just below the cup (rows 42-57)
    return [[_cup(x), speck] if t < 4 else [(x, 52, 12, 20, CUP)] for t, x in enumerate(xs)], xs


def test_speck_inside_a_cup_is_not_a_merge():
    # Regression (synthetic_v0_test seq_000032): the cup coasted and fell behind.
    scenes, xs = _speck_swallowed_by_accelerating_cup()
    history = _track(scenes)
    cup = next(i for i, track in history[0].items() if track.position[1] < 0.55)
    assert [_x(tracks[cup]) for tracks in history] == pytest.approx(xs, abs=0.6)
    # Without the two merge conditions, the old failure is back.
    old = _track(scenes, min_merge_partner=1e-6, merge_growth=1.0)
    assert abs(_x(old[-1][cup]) - xs[-1]) > 5


def test_tracks_survive_a_blob_that_none_of_them_claims():
    # Regression (synthetic_v0_test seq_000049): all cups merge at once, and the
    # blob's centroid is too far from every cup to be matched to any.
    def scene(t):
        return [_cup(18 + 2 * t, 30), _cup(50, 50), _cup(82 - 2 * t, 70)]

    scenes = [scene(t) for t in range(30)]
    merged = range(14, 18)
    for t in merged:
        scenes[t] = [(50, 56, 14, 56, CUP)]  # centroid (50, 56) lies beyond the gate of the outer cups
    history = _track(scenes, max_jump=0.03)
    ids = {i: round(_x(track)) for i, track in history[0].items()}
    assert set(history[-1]) == set(ids)  # nothing lost, the blob made no new track
    for i, start in ids.items():
        velocity = {18: 2, 50: 0, 82: -2}[start]
        for t, tracks in enumerate(history):
            assert _x(tracks[i]) == pytest.approx(start + velocity * t, abs=2.5), (start, t)


SCREEN = (40, 60, 150)


def _behind_screen(cup, screen=(50, 56, 40, 16, SCREEN)):
    """Segments with ``cup`` partly hidden by ``screen`` (drawn last, so in front)."""
    return [cup, screen]


def _there_and_out_again():
    """A cup slides behind a low screen until only its top shows, rests there for
    longer than the coasting limit, and comes out on the other side."""
    xs = [15] * 3 + list(range(17, 51, 2)) + [50] * 20 + list(range(52, 86, 2)) + [85] * 3
    return [_behind_screen(_cup(x, 52)) for x in xs], xs


def test_cup_is_tracked_while_a_screen_hides_most_of_it():
    # Regression (cup_screen_v1_test): the remembered size shrank along with the visible
    # part, so the cup was lost or misplaced behind the screen and when it came out.
    scenes, xs = _there_and_out_again()
    history = _track(scenes)
    cup = next(i for i, track in history[0].items() if _x(track) < 20)
    for t, (tracks, x) in enumerate(zip(history, xs, strict=True)):
        assert set(tracks) == set(history[0]), t
        assert tracks[cup].observed
        position = np.array(tracks[cup].position) * SIZE
        assert position == pytest.approx([x, 52], abs=1.0), t


def test_visible_sliver_stays_with_the_hidden_cup():
    # Regression (cup_screen_v1_test, seq_000038): a large screen of similar colour made the
    # cup's small visible part look like a poor match, so another track took it over.
    grey, black = (142, 143, 147), (100, 101, 105)
    cup, fragment = (50, 40, 12, 16, grey), (50, 28, 12, 5, grey)
    screen = lambda y: (50, y, 80, 20, black)  # noqa: E731
    covering = [[cup, fragment, screen(y)] for y in (60, 60, 60, 56, 52)]
    history = _track(covering + [[cup, screen(48)]] * 6)
    track = next(i for i, state in history[0].items() if 0.35 < state.position[1] < 0.45)
    for t, tracks in enumerate(history):
        assert tracks[track].observed, t
        assert np.array(tracks[track].position) * SIZE == pytest.approx([50, 40], abs=1), t


def test_speck_beside_a_cup_does_not_steal_its_track():
    # Regression (synthetic_v0_test3, seq_000012): a 6-pixel shadow speck touching a cup was
    # taken for the cup, almost fully hidden behind itself. The cup's track followed the speck.
    ys = [40, 40, 40, 42, 44, 46, 47, 47, 47, 47]
    scenes = [[_cup(50, y)] for y in ys]
    # The cup brakes (predicted 48, seen at 47) just as the speck shows up below it.
    scenes[6] = [(53, 55, 4, 2, CUP), _cup(50, 47)]
    history = _track(scenes)
    for t, (tracks, y) in enumerate(zip(history, ys, strict=True)):
        assert list(tracks) == list(history[0]), t
        assert np.array(tracks[0].position) * SIZE == pytest.approx([50, y], abs=1.5), t


def test_covered_part_that_fits_no_outline_is_followed_by_its_own_motion():
    # A pale cup whose body blends into the table: only its top is segmented, so no
    # position of the full outline explains the picture. The top still moves as the cup does.
    screen = (50, 70, 60, 16, SCREEN)
    xs = [40] * 8 + list(range(41, 61))
    scenes = [[_cup(40, 52), screen]] * 3 + [[(x, 46, 12, 4, CUP), (x + 3, 56, 6, 12, SCREEN), screen] for x in xs]
    history = _track(scenes)
    cup = next(i for i, track in history[0].items() if track.position[1] < 0.6)
    for tracks, x in zip(history[3:], xs, strict=True):  # centre of the whole cup, not of its top
        assert np.array(tracks[cup].position) * SIZE == pytest.approx([x, 52], abs=1.5)


def test_real_size_change_is_accepted_after_the_coasting_limit():
    history = _track([[_cup(50)]] * 3 + [[(53, 50, 6, 16, CUP)]] * 6, max_coast_frames=3)
    assert _x(history[-1][0]) == pytest.approx(53, abs=0.6)


def test_short_lived_specks_never_become_tracks():
    speck = (80, 80, 3, 3, CUP)
    history = _track([[_cup(50)], [_cup(50), speck], [_cup(50), speck], [_cup(50)], [_cup(50)]])
    assert all(len(tracks) == 1 for tracks in history)


def test_tracker_usage_errors():
    tracker = ObjectTracker()
    with pytest.raises(RuntimeError, match="start"):
        tracker.step([], 1)
    tracker.start(_frame([_cup(50)]), None, 0)
    with pytest.raises(ValueError, match="increasing"):
        tracker.step([], 0)
    without_color = [dataclasses.replace(s, features=None) for s in _frame([_cup(50)])]
    with pytest.raises(ValueError, match="colour"):
        tracker.step(without_color, 1)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def _shell_game():
    """Ball at 20 gets covered (cup arrives, rests), cup carries it to 50, lifts up."""
    scenes = [[_ball(20), _cup(20, 20), _cup(80)] for _ in range(3)]
    scenes += [[_cup(20, 20 + 10 * k), _cup(80)] for k in (2, 3)]  # covers the ball
    scenes += [[_cup(20), _cup(80)] for _ in range(4)]
    scenes += [[_cup(20 + 3 * k), _cup(80)] for k in range(1, 11)]
    scenes += [[_cup(50), _cup(80)] for _ in range(3)]
    reveal = len(scenes)
    scenes += [[_ball(50), _cup(50, 30), _cup(80)] for _ in range(3)]
    return scenes, reveal


def test_baselines_differ_only_while_hidden():
    scenes, reveal = _shell_game()
    last, _ = _run(LastSeen(), scenes)
    follow, estimate = _run(FollowOccluder(), scenes)
    assert last[reveal - 1] == pytest.approx([20, 50], abs=0.6)  # still where it vanished
    assert follow[reveal - 1] == pytest.approx([50, 50], abs=1.5)  # carried along
    for positions in (last, follow):  # both find it again at once
        assert positions[reveal] == pytest.approx([50, 50], abs=0.6)
    visible = [f.objects[0].visible_probability for f in estimate.frames]
    assert visible == [1.0] * 3 + [0.0] * (reveal - 3) + [1.0] * 3


def test_follow_ignores_a_decoy_passing_in_front():
    scenes, _ = _shell_game()
    hidden = scenes[:9]  # covered and at rest at x = 20
    decoy = [[_cup(20), _cup(80 - 6 * k, 64)] for k in range(1, 11)]
    positions, _ = _run(FollowOccluder(), hidden + decoy)
    assert positions[-1] == pytest.approx([20, 50], abs=1.5)


def test_follow_does_not_follow_something_that_only_passes_by():
    # A cup sweeps over the ball without stopping; the ball stays and reappears.
    scenes = []
    for t in range(20):
        x = 60 - 3 * t
        cups = [_cup(x)] if x >= 8 else []
        scenes.append(cups if abs(x - 20) < 9 else [_ball(20), *cups])
    positions, _ = _run(FollowOccluder(), scenes)
    np.testing.assert_allclose(positions, np.tile([20.0, 50.0], (20, 1)), atol=0.6)


def _rolling(xs, flicker=None):
    """A ball at ``xs`` (pixels) passes behind a screen that spans x = 40..70.
    At frame ``flicker`` it is missing although partly in view."""
    screen = (55, 50, 30, 30, SCREEN)
    return [[screen] if t == flicker else [_ball(x), screen] for t, x in enumerate(xs)]


def test_keep_rolling_continues_at_the_last_speed_and_direction():
    xs = list(range(20, 96, 2))
    scenes = _rolling(xs)
    rolling, estimate = _run(KeepRolling(), scenes)
    still, _ = _run(LastSeen(), scenes)
    hidden = np.array([f.objects[0].visible_probability == 0 for f in estimate.frames])
    assert sum(hidden) >= 10
    np.testing.assert_allclose(rolling[hidden], np.array([[x, 50] for x in xs])[hidden], atol=1.2)
    assert np.abs(still[:, 0] - xs)[hidden].max() > 20


def test_keep_rolling_ignores_a_flicker_while_being_covered():
    # After the flicker only a sliver is in view; its position says little about the speed.
    xs = list(range(21, 96, 2))
    positions, _ = _run(KeepRolling(), _rolling(xs, flicker=xs.index(39)))
    np.testing.assert_allclose(positions[: xs.index(69)], [[x, 50] for x in xs[: xs.index(69)]], atol=2.5)


def test_keep_rolling_measures_the_speed_anew_after_reappearing():
    # Rolls through, stops on the far side, and is then covered by a cup.
    xs = list(range(20, 86, 2)) + [85] * 12
    scenes = _rolling(xs) + [[(55, 50, 30, 30, SCREEN), _cup(85)]] * 8
    positions, _ = _run(KeepRolling(), scenes)
    assert positions[-1] == pytest.approx([85, 50], abs=0.6)


def test_keep_rolling_equals_last_seen_for_a_resting_object():
    scenes, reveal = _shell_game()
    rolling, _ = _run(KeepRolling(), scenes)
    still, _ = _run(LastSeen(), scenes)
    np.testing.assert_allclose(rolling, still, atol=1e-9)


def test_keep_rolling_stops_at_the_image_border():
    scenes = [[_ball(x), _cup(20, 80)] for x in range(50, 90, 4)] + [[_cup(20, 80)]] * 20
    positions, _ = _run(KeepRolling(), scenes, query_px=(50, 50))
    assert positions[-1] == pytest.approx([100, 50], abs=1e-6)


def test_keep_rolling_rejects_bad_settings():
    for bad in ({"window": 1}, {"min_visible": 0.0}, {"min_speed": -1.0}):
        with pytest.raises(ValueError):
            KeepRolling(**bad)


def test_target_is_reclaimed_if_first_seen_again_in_another_colour():
    # Regression: in a tinted light the ball was registered as a new track and
    # could never be matched to the target again.
    scenes, reveal = _shell_game()
    odd = (50, 50, 6, 6, (60, 60, 200))
    scenes = scenes[:reveal] + [[odd, _cup(50, 30), _cup(80)]] * 4 + [[_ball(50), _cup(50, 30), _cup(80)]] * 2
    positions, estimate = _run(LastSeen(), scenes)
    assert positions[-1] == pytest.approx([50, 50], abs=0.6)
    assert estimate.frames[-1].objects[0].visible_probability == 1.0


def test_shadowed_target_is_recognised():
    scenes, reveal = _shell_game()
    dark = (50, 50, 6, 6, (140, 22, 22))
    positions, _ = _run(LastSeen(), scenes[:reveal] + [[dark, _cup(50, 30), _cup(80)]])
    assert positions[-1] == pytest.approx([50, 50], abs=0.6)


def test_estimates_use_only_past_and_current_frames():
    scenes, _ = _shell_game()
    for rule, scenes in ((FollowOccluder, scenes), (KeepRolling, _rolling(range(20, 96, 2)))):
        full, _ = _run(rule(), scenes)
        for cut in (4, 10, 15):
            prefix, _ = _run(rule(), scenes[:cut])
            np.testing.assert_array_equal(prefix, full[:cut])


def test_query_without_a_segment_reports_the_query_position():
    positions, estimate = _run(FollowOccluder(), [[_cup(80)]] * 3, query_px=(20, 50))
    np.testing.assert_allclose(positions, np.tile([20.0, 50.0], (3, 1)))
    assert estimate.frames[0].objects[0].visible_probability == 0.0


def test_target_query_requires_a_fully_visible_first_frame(annotation):
    assert target_query(annotation, "ball") == TargetQuery((0.3, 0.6))
    first = annotation.frames[0]
    hidden = dataclasses.replace(
        first.objects[0], occlusion=OcclusionStatus.PARTIALLY_OCCLUDED, occluder_id="cup_a"
    )
    frames = (dataclasses.replace(first, objects=(hidden,)), *annotation.frames[1:])
    with pytest.raises(ValueError, match="pre-occlusion"):
        target_query(dataclasses.replace(annotation, frames=frames), "ball")


def test_config_file_matches_defaults_and_rejects_typos():
    model = load_config("configs/model/tracking_baselines.yaml")
    assert TrackerConfig.from_mapping(model["tracker"]) == TrackerConfig()
    configured, default = FollowOccluder(**model["follow_occluder"]), FollowOccluder()
    assert (configured.rest_speed, configured.margin) == (default.rest_speed, default.margin)
    parameters = inspect.signature(KeepRolling).parameters
    assert model["keep_rolling"] == {name: p.default for name, p in parameters.items()}
    with pytest.raises(ValueError, match="unknown"):
        TrackerConfig.from_mapping({"max_jmup": 1})
