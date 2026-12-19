"""A cup carries the ball behind a low screen, then leaves without it.

Timeline (frames, all lengths sampled from the config ranges)::

    hold      the cup hovers above the ball, in plain view
    lower     the cup covers the ball
    carry     the cup slides behind the screen, taking the ball along
    lift      the cup rises above the screen; the ball stays on the table, hidden
    leave     the raised cup moves to one side
    set_down  the empty cup is put down in plain view
    reveal    the screen slides away to the other side; the ball is visible again
    hold      final view

Between ``lift`` and ``reveal`` the ball is hidden by the screen alone. The only
evidence that it stayed behind is seeing the cup rise before it moves away, so
"it moves with what covered it" is right up to the lift and wrong after it.

Physical rules: a cup resting on the table carries its ball, a raised cup does
not, and a screen never carries anything.

Coordinates: metres, Z up. Every entity position is its geometric centre.
"""

from __future__ import annotations

from typing import Any

from simulation.interface import SceneSpec
from simulation.scenarios.base_scenario import Scenario, Vec3, float_range, int_range, smoothstep
from simulation.scenarios.screens import ball_coverage, ball_entity, screen_entity

# Event -> config key of its duration. A pause of scene.gap_frames precedes each.
PHASES = {
    "lower": "lower_frames",
    "carry": "carry_frames",
    "lift": "lower_frames",
    "leave": "leave_frames",
    "set_down": "lower_frames",
    "reveal": "reveal_frames",
}


class CupScreenScenario(Scenario):
    """Samples "cup leaves empty" :class:`SceneSpec` instances from a simulation config."""

    name = "cup_screen"

    def sample_spec(self, sequence_id: str, seed: int) -> SceneSpec:
        scene, seq = self.config["scene"], self.config["sequence"]
        rng = self.rng(seed)

        def draw(key: str) -> float:
            return float(rng.uniform(*float_range(scene, key)))

        def frames(key: str) -> int:
            lo, hi = int_range(scene, key)
            return int(rng.integers(lo, hi + 1))

        def pick(key: str) -> list[float]:
            return [float(c) for c in scene[key][int(rng.integers(0, len(scene[key])))]]

        def side() -> float:
            return 1.0 if rng.integers(0, 2) else -1.0

        leave_side = side()
        screen_x = draw("screen_x")
        parameters: dict[str, Any] = {
            "scenario": self.name,
            "ball": {
                "id": "ball",
                "radius": float(scene["ball_radius"]),
                "color_rgb": pick("ball_colors"),
            },
            "cup": {
                "id": "cup_0",
                "color_rgb": pick("cup_colors"),
                "geometry": {k: float(v) for k, v in scene["cup"].items()},
                "start_x": side() * draw("cup_open_x"),
                "hidden_x": draw("hidden_x"),
                "final_x": leave_side * draw("cup_open_x"),
                "y": float(scene["cup_y"]),
            },
            "screen": {
                "id": "screen",
                "color_rgb": pick("screen_colors"),
                "xy": [screen_x, float(scene["screen_y"])],
                "final_x": screen_x - leave_side * float(scene["screen_travel"]),
                "geometry": {
                    "width": draw("screen_width"),
                    "height": draw("screen_height"),
                    "thickness": float(scene["screen_thickness"]),
                },
            },
            "lift_height": float(scene["lift_height"]),
            "camera": dict(self.config["camera"]),
        }
        events, t = [], frames("hold_frames")
        for phase, key in PHASES.items():
            t += frames("gap_frames")
            duration = frames(key)
            if duration < 1:
                raise ValueError(f"scene.{key} must be at least 1")
            events.append({"type": phase, "start": t, "end": t + duration})
            t += duration
        parameters["events"] = events

        spec = SceneSpec(
            sequence_id=sequence_id,
            seed=seed,
            num_frames=t + 1 + frames("hold_frames"),
            fps=float(seq["fps"]),
            image_width=int(seq["image_width"]),
            image_height=int(seq["image_height"]),
            num_objects=1,
            num_containers=1,
            num_screens=1,
            parameters=parameters,
        )
        _check_line_of_sight(spec)
        return spec

    @staticmethod
    def entities(spec: SceneSpec) -> list[dict[str, Any]]:
        cup = spec.parameters["cup"]
        return [
            ball_entity(spec.parameters["ball"]),
            {
                "id": cup["id"],
                "kind": "container",
                "shape": "cup",
                "color_rgb": cup["color_rgb"],
                "geometry": dict(cup["geometry"]),
            },
            screen_entity(spec.parameters["screen"]),
        ]

    @staticmethod
    def trajectories(spec: SceneSpec) -> dict[str, list[Vec3]]:
        p = spec.parameters
        ball, cup, screen = p["ball"], p["cup"], p["screen"]
        event = {e["type"]: e for e in p["events"]}
        rest_z = cup["geometry"]["height"] / 2

        def done(phase: str, t: int) -> float:
            """Progress of a phase: 0 before it, 1 after it."""
            e = event[phase]
            return smoothstep((t - e["start"]) / (e["end"] - e["start"]))

        out: dict[str, list[Vec3]] = {ball["id"]: [], cup["id"]: [], screen["id"]: []}
        for t in range(spec.num_frames):
            ball_x = cup["start_x"] + done("carry", t) * (cup["hidden_x"] - cup["start_x"])
            cup_x = ball_x + done("leave", t) * (cup["final_x"] - cup["hidden_x"])
            raised = 1.0 - done("lower", t) + done("lift", t) - done("set_down", t)
            screen_x = screen["xy"][0] + done("reveal", t) * (screen["final_x"] - screen["xy"][0])
            out[ball["id"]].append((ball_x, cup["y"], ball["radius"]))
            out[cup["id"]].append((cup_x, cup["y"], rest_z + p["lift_height"] * raised))
            out[screen["id"]].append((screen_x, screen["xy"][1], screen["geometry"]["height"] / 2))
        return out


def _check_line_of_sight(spec: SceneSpec) -> None:
    """The screen must hide the ball from before the lift until the reveal."""
    event = {e["type"]: e for e in spec.parameters["events"]}
    coverage = ball_coverage(spec.parameters, CupScreenScenario.trajectories(spec))
    hidden = coverage[event["carry"]["end"] : event["reveal"]["start"] + 1]
    if max(coverage[: event["lower"]["end"] + 1]) > 0 or min(hidden) < 1 or coverage[-1] > 0:
        raise ValueError(
            f"{spec.sequence_id}: the screen must hide the ball from the lift until the reveal and "
            "leave it in plain view at both ends; check the screen size, hidden_x, cup_open_x "
            "and screen_travel"
        )
