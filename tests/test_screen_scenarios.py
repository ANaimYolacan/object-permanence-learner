"""Scenarios with a screen: physical rules, line of sight and ground truth."""

from __future__ import annotations

import json
import math
import os

import pytest

from object_permanence.data.annotations import OcclusionStatus
from object_permanence.utils.config import load_config
from object_permanence.utils.reproducibility import derive_seed
from simulation.blender.backend import BlenderBackend
from simulation.ground_truth import build_annotation, find_container
from simulation.interface import SceneSpec
from simulation.scenarios import SCENARIOS
from simulation.scenarios.screens import ball_coverage, covered_fraction

# Cases: scenario + overrides. The two outcomes of cup_screen are tested separately.
CASES = {
    "rolling_screen": ("rolling_screen", {}),
    "sliding_screen": ("sliding_screen", {}),
    "cup_screen": ("cup_screen", {"keep_ball_probability": 0}),
    "cup_screen_keep": ("cup_screen", {"keep_ball_probability": 1}),
}
NAMES = tuple(CASES)
SEEDS = [derive_seed(0, "screen-test", i) for i in range(30)]
UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def _scenario(case, **scene):
    name, defaults = CASES[case]
    config = load_config(f"configs/simulation/{name}.yaml", {"scene": {**defaults, **scene}})
    return SCENARIOS[name](config)


@pytest.fixture(scope="module")
def specs():
    return {n: [_scenario(n).sample_spec(f"seq_{i}", s) for i, s in enumerate(SEEDS)] for n in NAMES}


def _paths(spec):
    return SCENARIOS[spec.parameters["scenario"]].trajectories(spec)


def _entities(spec):
    return SCENARIOS[spec.parameters["scenario"]].entities(spec)


def _events(spec):
    return {e["type"]: e for e in spec.parameters["events"]}


@pytest.mark.parametrize("name", NAMES)
def test_specs_are_deterministic_serializable_and_complete(specs, name):
    for seed, spec in zip(SEEDS, specs[name], strict=True):
        assert _scenario(name).sample_spec(spec.sequence_id, seed) == spec
        assert SceneSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec
        entities = _entities(spec)
        kinds = [e["kind"] for e in entities]
        assert kinds.count("object") == spec.num_objects
        assert kinds.count("container") == spec.num_containers
        assert kinds.count("screen") == spec.num_screens == 1
        paths = _paths(spec)
        assert set(paths) == {e["id"] for e in entities}
        assert all(len(p) == spec.num_frames for p in paths.values())


def test_rolling_ball_keeps_speed_and_direction(specs):
    for spec in specs["rolling_screen"]:
        path = SCENARIOS["rolling_screen"].trajectories(spec)["ball"]
        steps = [(b[0] - a[0], b[1] - a[1], b[2] - a[2]) for a, b in zip(path, path[1:])]
        for step in steps:
            assert step == pytest.approx(steps[0], abs=1e-12)
        assert 0.25 <= math.hypot(*steps[0]) * spec.fps <= 0.80
        assert path[0][0] * path[-1][0] < 0  # ends on the other side


def test_rolling_ball_hides_once_and_comes_out_again(specs):
    for spec in specs["rolling_screen"]:
        cover = ball_coverage(spec.parameters, SCENARIOS["rolling_screen"].trajectories(spec))
        hidden = [t for t, c in enumerate(cover) if c == 1]
        assert cover[0] == cover[-1] == 0
        assert hidden and hidden == list(range(hidden[0], hidden[-1] + 1))


def test_cup_carries_the_ball_only_while_resting_on_the_table(specs):
    for spec in specs["cup_screen"]:
        paths = SCENARIOS["cup_screen"].trajectories(spec)
        cup_spec, events = spec.parameters["cup"], _events(spec)
        rest = cup_spec["geometry"]["height"] / 2
        for t in range(1, spec.num_frames):
            ball, before = paths["ball"][t], paths["ball"][t - 1]
            cup, cup_before = paths["cup_0"][t], paths["cup_0"][t - 1]
            if ball != before:  # moves only with a resting cup around it
                assert cup[2] == cup_before[2] == pytest.approx(rest)
                assert ball[:2] == pytest.approx(cup[:2])
        left_at = paths["ball"][events["lift"]["start"]]
        assert all(p == left_at for p in paths["ball"][events["lift"]["start"] :])
        assert abs(paths["cup_0"][-1][0] - left_at[0]) > 2 * cup_spec["geometry"]["bottom_radius"]


def test_ball_stays_hidden_by_the_screen_until_the_reveal(specs):
    for spec in specs["cup_screen"]:
        events = _events(spec)
        cover = ball_coverage(spec.parameters, SCENARIOS["cup_screen"].trajectories(spec))
        assert set(cover[events["carry"]["end"] : events["reveal"]["start"] + 1]) == {1.0}
        assert cover[0] == cover[-1] == 0


def test_containment_ends_when_the_cup_is_lifted_behind_the_screen(specs):
    for spec in specs["cup_screen"]:
        cups = [e for e in SCENARIOS["cup_screen"].entities(spec) if e["kind"] == "container"]
        paths, events = SCENARIOS["cup_screen"].trajectories(spec), _events(spec)
        held = [
            find_container(paths["ball"][t], cups, {"cup_0": {"world": paths["cup_0"][t], "quat": UPRIGHT}})
            for t in range(spec.num_frames)
        ]
        assert set(held[events["lower"]["end"] : events["lift"]["start"] + 1]) == {"cup_0"}
        assert held[0] is None and set(held[events["lift"]["end"] :]) == {None}


def test_nothing_ever_touches_the_screen(specs):
    for name in NAMES:
        for spec in specs[name]:
            paths, screen = _paths(spec), spec.parameters["screen"]
            (screen_y,) = {y for _, y, _ in paths["screen"]}
            back = screen_y + screen["geometry"]["thickness"] / 2
            assert min(y for _, y, _ in paths["ball"]) - spec.parameters["ball"]["radius"] > back
            if "cup_0" in paths:
                radius = spec.parameters["cup"]["geometry"]["bottom_radius"]
                assert min(y for _, y, _ in paths["cup_0"]) - radius > back


def test_colors_are_disjoint(specs):
    for name in NAMES:
        for spec in specs[name]:
            colors = [tuple(e["color_rgb"]) for e in _entities(spec)]
            assert len(set(colors)) == len(colors)


@pytest.mark.parametrize(
    "name, scene",
    [
        ("rolling_screen", {"screen_height": [0.05, 0.05]}),  # too low to hide the ball
        ("rolling_screen", {"ball_start_x": [0.10, 0.10]}),  # starts behind the screen
        ("cup_screen", {"screen_height": [0.08, 0.08]}),  # ball in view once the cup is lifted
        ("cup_screen", {"screen_travel": 0.05}),  # never revealed
        ("cup_screen_keep", {"screen_width": [0.05, 0.05]}),  # cup never really behind it
        ("sliding_screen", {"screen_open_x": [0.2, 0.2], "ball_x": [0.2, 0.2], "screen_width": [0.4, 0.4]}),
        ("sliding_screen", {"screen_offset": [0.3, 0.3]}),  # stops beside the ball
    ],
)
def test_configs_that_break_the_premise_are_rejected(name, scene):
    with pytest.raises(ValueError, match="plain view"):
        _scenario(name, **scene).sample_spec("s", 1)


def test_covered_fraction():
    camera, size = (0.0, -1.0, 0.5), {"width": 0.4, "height": 0.3, "thickness": 0.02}
    screen = (0.0, 0.0, 0.15)
    assert covered_fraction(camera, screen, size, (0.0, 0.1, 0.03), 0.03) == 1
    assert covered_fraction(camera, screen, size, (0.0, -0.1, 0.03), 0.03) == 0  # in front of it
    assert covered_fraction(camera, screen, size, (0.5, 0.1, 0.03), 0.03) == 0  # beside it
    assert 0 < covered_fraction(camera, screen, size, (0.22, 0.1, 0.03), 0.03) < 1


def test_outcome_probability_and_backward_compatibility(specs):
    mixed = [_scenario("cup_screen", keep_ball_probability=0.5).sample_spec("s", s) for s in SEEDS]
    assert 5 < sum(s.parameters["keeps_ball"] for s in mixed) < 25
    assert all(s.parameters["keeps_ball"] for s in specs["cup_screen_keep"])
    # Configs from before the option existed still give the same sequences.
    config = load_config("configs/simulation/cup_screen.yaml")
    del config["scene"]["keep_ball_probability"]
    assert SCENARIOS["cup_screen"](config).sample_spec("seq_0", SEEDS[0]) == specs["cup_screen"][0]
    with pytest.raises(ValueError, match="keep_ball_probability"):
        _scenario("cup_screen", keep_ball_probability=1.5).sample_spec("s", 1)


def test_kept_ball_moves_with_the_cup_and_is_held_until_shown(specs):
    for spec in specs["cup_screen_keep"]:
        paths, events = _paths(spec), _events(spec)
        assert "lift" not in events and "set_down" not in events
        cups = [e for e in _entities(spec) if e["kind"] == "container"]
        rest = cups[0]["geometry"]["height"] / 2
        for ball, cup in zip(paths["ball"], paths["cup_0"], strict=True):
            assert ball[:2] == cup[:2]
        for t in range(events["lower"]["end"], events["show"]["start"] + 1):
            cup = paths["cup_0"][t]
            assert cup[2] == pytest.approx(rest)
            assert find_container(paths["ball"][t], cups, {"cup_0": {"world": cup, "quat": UPRIGHT}})
        assert paths["cup_0"][-1][2] == pytest.approx(rest + spec.parameters["lift_height"])


def test_both_outcomes_look_the_same_until_the_cup_is_behind_the_screen(specs):
    # Same seed, other outcome: nothing before the decision may give it away.
    for left, kept in zip(specs["cup_screen"], specs["cup_screen_keep"], strict=True):
        for spec in (left, kept):
            assert [e["type"] for e in spec.parameters["events"]][:2] == ["lower", "carry"]
            carried = ball_coverage(spec.parameters, _paths(spec))[_events(spec)["carry"]["end"]]
            assert carried == 1
        for key in ("ball", "cup", "screen"):
            assert left.parameters[key] == kept.parameters[key]


def test_sliding_screen_passes_a_ball_that_never_moves(specs):
    directions = set()
    for spec in specs["sliding_screen"]:
        paths, events, screen = _paths(spec), _events(spec), spec.parameters["screen"]
        assert len(set(paths["ball"])) == 1
        xs = [x for x, _, _ in paths["screen"]]
        assert xs[0] == pytest.approx(screen["start_x"]) and xs[-1] == pytest.approx(screen["final_x"])
        cover = ball_coverage(spec.parameters, paths)
        assert cover[0] == cover[-1] == 0
        paused = slice(events["cover"]["end"], events["uncover"]["start"] + 1)
        assert set(cover[paused]) == {1.0} and max(xs[paused]) - min(xs[paused]) < 1e-12
        directions.add((xs[0] > 0, xs[-1] > 0))
    assert len(directions) == 4  # from either side, on or back


@pytest.mark.parametrize("name", NAMES)
def test_annotation_declares_the_screen_as_screen(specs, name, tmp_path):
    spec = specs[name][0]
    job = BlenderBackend("unused", samples=1).build_job(spec, tmp_path, tmp_path, tmp_path / "raw.json")
    label = {e["id"]: e["label"] for e in job["entities"]}
    frames = [
        {
            e["id"]: {
                "world": job["trajectories"][e["id"]][t],
                "image": [0.5, 0.5],
                "quat": list(UPRIGHT),
                "visible_px": 0 if e["kind"] == "object" else 9,
                "amodal_px": 9 if e["kind"] == "object" else None,
                "occluder_label": label["screen"],
            }
            for e in job["entities"]
        }
        for t in range(spec.num_frames)
    ]
    annotation = build_annotation(spec, job["entities"], {"frames": frames})
    assert annotation.screen_ids == ("screen",) and "screen" not in annotation.container_ids
    assert annotation.mask_indices == label
    assert annotation.frames[-1].screens[0].position_world == tuple(job["trajectories"]["screen"][-1])
    assert {f.objects[0].occluder_id for f in annotation.frames} == {"screen"}
    assert annotation.frames[-1].objects[0].container_id is None


@pytest.mark.blender
@pytest.mark.skipif(not os.environ.get("BLENDER_EXECUTABLE"), reason="set BLENDER_EXECUTABLE to run")
@pytest.mark.parametrize("name", NAMES)
def test_blender_agrees_with_the_line_of_sight_check(name, tmp_path):
    """Rendered occlusion (the ground truth) must match what the sampler promised."""
    overrides = {"sequence": {"image_width": 64, "image_height": 64}, "render": {"samples": 1}}
    scenario, outcome = CASES[name]
    if name == "rolling_screen":
        overrides["scene"] = {"ball_speed": [1.5, 1.5]}
    elif name == "sliding_screen":
        overrides["scene"] = {f"{k}_frames": [4, 4] for k in ("hold", "slide", "pause")}
    else:
        overrides["scene"] = {f"{k}_frames": [2, 2] for k in ("hold", "gap")} | {
            f"{k}_frames": [4, 4] for k in ("lower", "carry", "leave", "reveal")
        }
    overrides["scene"].update(outcome)
    config = load_config(f"configs/simulation/{scenario}.yaml", overrides)
    spec = SCENARIOS[scenario](config).sample_spec("seq_tiny", 3)
    annotation = BlenderBackend.from_config(config).generate(spec, tmp_path / "f", tmp_path / "m")
    balls = [f.objects[0] for f in annotation.frames]
    assert balls[0].occlusion is balls[-1].occlusion is OcclusionStatus.VISIBLE
    for ball, cover in zip(
        balls, ball_coverage(spec.parameters, _paths(spec)), strict=True
    ):
        if cover == 1:
            assert ball.occlusion is OcclusionStatus.FULLY_OCCLUDED
            assert ball.occluder_id == "screen"
