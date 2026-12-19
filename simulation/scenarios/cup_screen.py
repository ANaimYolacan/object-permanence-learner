"""A cup carries the ball behind a low screen, then comes out with or without it.

Timeline (frames, all lengths sampled from the config ranges)::

    ball left behind                       ball kept
    ----------------                       ---------
    hold      cup hovers above the ball    hold
    lower     cup covers the ball          lower
    carry     cup slides behind the        carry
              screen with the ball
    lift      cup rises, ball stays        (the cup stays down)
    leave     raised cup moves aside       leave     cup slides aside with the ball
    set_down  empty cup is put down
    reveal    screen slides away to the    reveal    ... and shows an empty table
              other side: the ball
                                           show      cup is lifted: the ball
    hold      final view                   hold

The only evidence for which of the two happens is whether the cup rises above
the screen before it moves on. "It moves with what covered it" is right when the
ball is kept and wrong after the lift when it is left behind.

Physical rules: a cup resting on the table carries its ball, a raised cup does
not, and a screen never carries anything.

Coordinates: metres, Z up. Every entity position is its geometric centre.
"""

from __future__ import annotations

from typing import Any

from simulation.interface import SceneSpec
from simulation.scenarios.base_scenario import Sampler, Scenario, Vec3, smoothstep
from simulation.scenarios.screens import ball_coverage, ball_entity, screen_entity

# Event -> config key of its duration. A pause of scene.gap_frames precedes each.
LEAVES_BALL = {
    "lower": "lower_frames",
    "carry": "carry_frames",
    "lift": "lower_frames",
    "leave": "leave_frames",
    "set_down": "lower_frames",
    "reveal": "reveal_frames",
}
KEEPS_BALL = {
    "lower": "lower_frames",
    "carry": "carry_frames",
    "leave": "leave_frames",
    "reveal": "reveal_frames",
    "show": "lower_frames",
}


class CupScreenScenario(Scenario):
    """Samples cup-behind-a-screen :class:`SceneSpec` instances from a simulation config.

    ``scene.keep_ball_probability`` (default 0) is the chance that the cup
    keeps its ball. Without it, specs are the same as before the option existed.
    """

    name = "cup_screen"

    def sample_spec(self, sequence_id: str, seed: int) -> SceneSpec:
        scene, seq = self.config["scene"], self.config["sequence"]
        rng = self.rng(seed)
        draw = Sampler(rng, scene)

        leave_side = draw.side()
        screen_x = draw.real("screen_x")
        parameters: dict[str, Any] = {
            "scenario": self.name,
            "ball": {
                "id": "ball",
                "radius": float(scene["ball_radius"]),
                "color_rgb": draw.choice("ball_colors"),
            },
            "cup": {
                "id": "cup_0",
                "color_rgb": draw.choice("cup_colors"),
                "geometry": {k: float(v) for k, v in scene["cup"].items()},
                "start_x": draw.side() * draw.real("cup_open_x"),
                "hidden_x": draw.real("hidden_x"),
                "final_x": leave_side * draw.real("cup_open_x"),
                "y": float(scene["cup_y"]),
            },
            "screen": {
                "id": "screen",
                "color_rgb": draw.choice("screen_colors"),
                "xy": [screen_x, float(scene["screen_y"])],
                "final_x": screen_x - leave_side * float(scene["screen_travel"]),
                "geometry": {
                    "width": draw.real("screen_width"),
                    "height": draw.real("screen_height"),
                    "thickness": float(scene["screen_thickness"]),
                },
            },
            "lift_height": float(scene["lift_height"]),
            "camera": dict(self.config["camera"]),
        }
        keep_probability = float(scene.get("keep_ball_probability", 0.0))
        if not 0.0 <= keep_probability <= 1.0:
            raise ValueError("scene.keep_ball_probability must be in [0, 1]")
        keeps = keep_probability > 0 and bool(rng.random() < keep_probability)
        parameters["keeps_ball"] = keeps

        events, t = [], draw.integer("hold_frames")
        for phase, key in (KEEPS_BALL if keeps else LEAVES_BALL).items():
            t += draw.integer("gap_frames")
            duration = draw.integer(key)
            if duration < 1:
                raise ValueError(f"scene.{key} must be at least 1")
            events.append({"type": phase, "start": t, "end": t + duration})
            t += duration
        parameters["events"] = events

        spec = SceneSpec(
            sequence_id=sequence_id,
            seed=seed,
            num_frames=t + 1 + draw.integer("hold_frames"),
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
            """Progress of a phase: 0 before it (or if it never happens), 1 after it."""
            if phase not in event:
                return 0.0
            e = event[phase]
            return smoothstep((t - e["start"]) / (e["end"] - e["start"]))

        out: dict[str, list[Vec3]] = {ball["id"]: [], cup["id"]: [], screen["id"]: []}
        for t in range(spec.num_frames):
            carried_x = cup["start_x"] + done("carry", t) * (cup["hidden_x"] - cup["start_x"])
            cup_x = carried_x + done("leave", t) * (cup["final_x"] - cup["hidden_x"])
            ball_x = carried_x if "lift" in event else cup_x
            raised = 1 - done("lower", t) + done("lift", t) - done("set_down", t) + done("show", t)
            screen_x = screen["xy"][0] + done("reveal", t) * (screen["final_x"] - screen["xy"][0])
            out[ball["id"]].append((ball_x, cup["y"], ball["radius"]))
            out[cup["id"]].append((cup_x, cup["y"], rest_z + p["lift_height"] * raised))
            out[screen["id"]].append((screen_x, screen["xy"][1], screen["geometry"]["height"] / 2))
        return out


def _check_line_of_sight(spec: SceneSpec) -> None:
    """The screen must hide the ball until it is revealed (left behind) or taken away (kept)."""
    event = {e["type"]: e for e in spec.parameters["events"]}
    coverage = ball_coverage(spec.parameters, CupScreenScenario.trajectories(spec))
    until = event["reveal"] if "lift" in event else event["leave"]
    hidden = coverage[event["carry"]["end"] : until["start"] + 1]
    if max(coverage[: event["lower"]["end"] + 1]) > 0 or min(hidden) < 1 or coverage[-1] > 0:
        raise ValueError(
            f"{spec.sequence_id}: the screen must hide the ball behind it and leave it in plain "
            "view at both ends; check the screen size, hidden_x, cup_open_x and screen_travel"
        )
