from __future__ import annotations

import itertools
import math

import pytest

from object_permanence.utils.config import load_config
from object_permanence.utils.reproducibility import derive_seed
from simulation.interface import SceneSpec
from simulation.scenarios import SCENARIOS, ShellGameScenario
from simulation.scenarios.shell_game import compute_trajectories

SEEDS = [derive_seed(0, "test", i) for i in range(40)]


@pytest.fixture(scope="module")
def config():
    return load_config("configs/simulation/default.yaml")


@pytest.fixture(scope="module")
def specs(config):
    scenario = ShellGameScenario(config)
    return [scenario.sample_spec(f"seq_{i:06d}", s) for i, s in enumerate(SEEDS)]


def test_registry_and_determinism(config):
    assert SCENARIOS["shell_game"] is ShellGameScenario
    a = ShellGameScenario(config).sample_spec("s", 123)
    b = ShellGameScenario(config).sample_spec("s", 123)
    assert a == b
    assert compute_trajectories(a) == compute_trajectories(b)
    assert ShellGameScenario(config).sample_spec("s", 124) != a


def test_spec_is_json_serializable_and_round_trips(specs):
    import json

    for spec in specs[:5]:
        assert SceneSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec


def test_trajectory_lengths_match_num_frames(specs):
    for spec in specs:
        traj = compute_trajectories(spec)
        assert set(traj) == {"ball"} | {c["id"] for c in spec.parameters["cups"]}
        assert all(len(v) == spec.num_frames for v in traj.values())


def test_ball_always_under_its_covering_cup(specs):
    # The physical rule the ground truth relies on.
    for spec in specs:
        traj = compute_trajectories(spec)
        cover = traj[spec.parameters["cover_cup"]]
        for ball, cup in zip(traj["ball"], cover):
            assert ball[:2] == pytest.approx(cup[:2])


def test_cover_cup_lifted_at_ends_and_resting_during_swaps(specs):
    for spec in specs:
        p = spec.parameters
        traj = compute_trajectories(spec)[p["cover_cup"]]
        rest = p["cup_geometry"]["height"] / 2
        lifted = rest + p["lift_height"]
        assert traj[0][2] == pytest.approx(lifted)
        assert traj[-1][2] == pytest.approx(lifted)
        for e in p["events"]:
            if e["type"] == "swap":
                for t in range(e["start"], e["end"] + 1):
                    assert traj[t][2] == pytest.approx(rest)


def test_cups_never_intersect(specs):
    # Cup footprints are discs of bottom_radius; centres must stay apart.
    for spec in specs:
        p = spec.parameters
        min_dist = 2 * p["cup_geometry"]["bottom_radius"]
        traj = compute_trajectories(spec)
        cups = [c["id"] for c in p["cups"]]
        for t in range(spec.num_frames):
            for a, b in itertools.combinations(cups, 2):
                (xa, ya, _), (xb, yb, _) = traj[a][t], traj[b][t]
                assert math.hypot(xa - xb, ya - yb) > min_dist, (spec.sequence_id, t, a, b)


def test_cups_end_events_on_slots(specs):
    for spec in specs:
        p = spec.parameters
        traj = compute_trajectories(spec)
        slots = p["slot_x"]
        for c in p["cups"]:
            x, y, _ = traj[c["id"]][-1]
            assert y == pytest.approx(0.0)
            assert min(abs(x - s) for s in slots) == pytest.approx(0.0, abs=1e-12)


def test_events_are_ordered_and_non_overlapping(specs):
    for spec in specs:
        events = spec.parameters["events"]
        assert events[0]["type"] == "lower" and events[-1]["type"] == "lift"
        for prev, nxt in zip(events, events[1:]):
            assert prev["end"] < nxt["start"]
        assert events[-1]["end"] < spec.num_frames - 1


def test_ball_and_cup_colors_differ(specs):
    for spec in specs:
        p = spec.parameters
        assert all(c["color_rgb"] != p["ball"]["color_rgb"] for c in p["cups"])
        assert len({tuple(c["color_rgb"]) for c in p["cups"]}) == 1  # identical cups


def test_invalid_ranges_rejected(config):
    bad = {**config, "scene": {**config["scene"], "num_swaps": [3, 1]}}
    with pytest.raises(ValueError, match="num_swaps"):
        ShellGameScenario(bad).sample_spec("s", 1)
