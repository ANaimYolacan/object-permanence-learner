"""Shell game: one ball, identical cups, one cover, random swaps, one reveal.

Timeline (frames, all lengths sampled from the config ranges)::

    hold      the covering cup hovers above the ball; other cups rest on slots
    lower     the covering cup is lowered over the ball (occlusion on camera)
    swaps     pairs of cups exchange slots along arcs (also decoy swaps)
    lift      the covering cup is lifted; the ball reappears where it ended up
    hold      final view

Physical rule (the ground truth depends on it): the ball's horizontal
position always equals its covering cup's, i.e. a covered ball slides with
its cup. The cup is directly above the ball during the first and last holds,
so the rule holds for the whole sequence.

Coordinates: metres, Z up, cups move in the table plane (z = 0 surface).
Every entity position is its geometric centre.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from simulation.interface import SceneSpec
from simulation.scenarios.base_scenario import Scenario

Vec3 = tuple[float, float, float]

MAX_CONTAINERS = 6  # mask palette in simulation/blender/renderer.py supports 1 + 6 entities


def _range(config: Mapping[str, Any], key: str) -> tuple[int, int]:
    lo, hi = (int(v) for v in config[key])
    if not 0 <= lo <= hi:
        raise ValueError(f"scene.{key} must be [lo, hi] with 0 <= lo <= hi, got {config[key]}")
    return lo, hi


def smoothstep(u: float) -> float:
    """Ease-in/out on [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class ShellGameScenario(Scenario):
    """Samples shell-game :class:`SceneSpec` instances from a simulation config."""

    name = "shell_game"

    def sample_spec(self, sequence_id: str, seed: int) -> SceneSpec:
        scene = self.config["scene"]
        seq = self.config["sequence"]
        rng = self.rng(seed)

        def draw(key: str) -> int:
            lo, hi = _range(scene, key)
            return int(rng.integers(lo, hi + 1))

        n_cups = draw("num_containers")
        if not 2 <= n_cups <= MAX_CONTAINERS:
            raise ValueError(f"num_containers must be in [2, {MAX_CONTAINERS}], got {n_cups}")
        spacing = float(scene["slot_spacing"])
        slot_x = [(k - (n_cups - 1) / 2.0) * spacing for k in range(n_cups)]
        ball_slot = int(rng.integers(0, n_cups))

        ball_colors = scene["ball_colors"]
        cup_colors = scene["cup_colors"]
        ball_color = [float(c) for c in ball_colors[int(rng.integers(0, len(ball_colors)))]]
        cup_color = [float(c) for c in cup_colors[int(rng.integers(0, len(cup_colors)))]]

        events: list[dict[str, Any]] = []
        t = draw("hold_frames")
        lower = draw("lower_frames")
        events.append({"type": "lower", "start": t, "end": t + lower})
        t += lower
        for _ in range(draw("num_swaps")):
            t += draw("gap_frames")
            duration = draw("swap_frames")
            i, j = sorted(int(v) for v in rng.choice(n_cups, size=2, replace=False))
            events.append({"type": "swap", "start": t, "end": t + duration, "slots": [i, j]})
            t += duration
        t += draw("gap_frames")
        events.append({"type": "lift", "start": t, "end": t + lower})
        t += lower
        num_frames = t + 1 + draw("hold_frames")

        cup_ids = [f"cup_{k}" for k in range(n_cups)]
        parameters = {
            "scenario": self.name,
            "ball": {
                "id": "ball",
                "radius": float(scene["ball_radius"]),
                "color_rgb": ball_color,
            },
            "cups": [{"id": cup_id, "color_rgb": cup_color} for cup_id in cup_ids],
            "cup_geometry": {k: float(v) for k, v in scene["cup"].items()},
            "slot_x": slot_x,
            "ball_slot": ball_slot,
            "cover_cup": cup_ids[ball_slot],
            "lift_height": float(scene["lift_height"]),
            "arc_depth": float(scene["arc_depth"]),
            "events": events,
            "camera": dict(self.config["camera"]),
        }
        return SceneSpec(
            sequence_id=sequence_id,
            seed=seed,
            num_frames=num_frames,
            fps=float(seq["fps"]),
            image_width=int(seq["image_width"]),
            image_height=int(seq["image_height"]),
            num_objects=1,
            num_containers=n_cups,
            parameters=parameters,
        )

    @staticmethod
    def entities(spec: SceneSpec) -> list[dict[str, Any]]:
        p = spec.parameters
        ball = {
            "id": p["ball"]["id"],
            "kind": "object",
            "shape": "sphere",
            "color_rgb": p["ball"]["color_rgb"],
            "radius": p["ball"]["radius"],
        }
        cups = [
            {
                "id": c["id"],
                "kind": "container",
                "shape": "cup",
                "color_rgb": c["color_rgb"],
                "geometry": dict(p["cup_geometry"]),
            }
            for c in p["cups"]
        ]
        return [ball, *cups]

    @staticmethod
    def trajectories(spec: SceneSpec) -> dict[str, list[Vec3]]:
        return compute_trajectories(spec)


def compute_trajectories(spec: SceneSpec) -> dict[str, list[Vec3]]:
    """Per-frame centre positions of every entity, keyed by entity id.

    Deterministic function of the spec. Events are non-overlapping and active
    over frames ``start..end`` inclusive, with progress ``u = (t-start)/(end-start)``.
    """
    p = spec.parameters
    cup_ids: Sequence[str] = [c["id"] for c in p["cups"]]
    slot_x: Sequence[float] = p["slot_x"]
    half_h = p["cup_geometry"]["height"] / 2.0
    lift = p["lift_height"]
    arc = p["arc_depth"]
    cover = p["cover_cup"]
    ball_z = p["ball"]["radius"]

    slot_of_cup = {cup_id: k for k, cup_id in enumerate(cup_ids)}
    cover_lifted = 1.0  # 1 = hovering at lift height, 0 = resting on the table
    events = sorted(p["events"], key=lambda e: e["start"])

    out: dict[str, list[Vec3]] = {cup_id: [] for cup_id in cup_ids}
    out[p["ball"]["id"]] = []
    for t in range(spec.num_frames):
        xy = {c: (slot_x[slot_of_cup[c]], 0.0) for c in cup_ids}
        lifted = cover_lifted
        finished: dict[str, Any] | None = None
        for e in events:
            if not e["start"] <= t <= e["end"]:
                continue
            u = smoothstep((t - e["start"]) / (e["end"] - e["start"]))
            if e["type"] == "lower":
                lifted = 1.0 - u
            elif e["type"] == "lift":
                lifted = u
            elif e["type"] == "swap":
                i, j = e["slots"]
                a = next(c for c in cup_ids if slot_of_cup[c] == i)
                b = next(c for c in cup_ids if slot_of_cup[c] == j)
                xa, xb = slot_x[i], slot_x[j]
                bulge = arc * math.sin(math.pi * u)
                xy[a] = (xa + (xb - xa) * u, -bulge)  # passes in front (towards camera)
                xy[b] = (xb + (xa - xb) * u, +bulge)  # passes behind
            if t == e["end"]:
                finished = e
        for c in cup_ids:
            z = half_h + (lift * lifted if c == cover else 0.0)
            out[c].append((xy[c][0], xy[c][1], z))
        bx, by = xy[cover]
        out[p["ball"]["id"]].append((bx, by, ball_z))

        # Commit the state change of an event on its last frame.
        if finished is not None:
            if finished["type"] == "lower":
                cover_lifted = 0.0
            elif finished["type"] == "lift":
                cover_lifted = 1.0
            elif finished["type"] == "swap":
                i, j = finished["slots"]
                a = next(c for c in cup_ids if slot_of_cup[c] == i)
                b = next(c for c in cup_ids if slot_of_cup[c] == j)
                slot_of_cup[a], slot_of_cup[b] = j, i
    return out
