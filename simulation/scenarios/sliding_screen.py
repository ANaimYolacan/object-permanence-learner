"""A screen slides in front of a resting ball, pauses, and slides away again.

Timeline (frames, all lengths sampled from the config ranges)::

    hold      ball in plain view, screen standing to one side
    cover     the screen slides in front of the ball
    pause     the screen stands still, hiding the ball
    uncover   the screen slides on, or back where it came from
    hold      final view

The ball never moves. This is the counterpart of the scenarios in which hidden
objects move: here "it stayed where I last saw it" is right, and following
the thing that covered the ball is wrong.

Coordinates: metres, Z up. Every entity position is its geometric centre.
"""

from __future__ import annotations

from typing import Any

from simulation.interface import SceneSpec
from simulation.scenarios.base_scenario import Sampler, Scenario, Vec3, smoothstep
from simulation.scenarios.screens import ball_coverage, ball_entity, screen_entity


class SlidingScreenScenario(Scenario):
    """Samples "screen passes a resting ball" :class:`SceneSpec` instances from a config."""

    name = "sliding_screen"

    def sample_spec(self, sequence_id: str, seed: int) -> SceneSpec:
        scene, seq = self.config["scene"], self.config["sequence"]
        camera = dict(self.config["camera"])
        draw = Sampler(self.rng(seed), scene)

        ball_xy = [draw.real("ball_x"), draw.real("ball_y")]
        screen_y = float(scene["screen_y"])
        # Where the line of sight to the ball crosses the screen's plane.
        cam_x, cam_y = float(camera["location"][0]), float(camera["location"][1])
        sight_x = cam_x + (ball_xy[0] - cam_x) * (screen_y - cam_y) / (ball_xy[1] - cam_y)

        t = draw.integer("hold_frames")
        events: list[dict[str, Any]] = []
        for phase in ("cover", "uncover"):
            duration = draw.integer("slide_frames")
            if duration < 1:
                raise ValueError("scene.slide_frames must be at least 1")
            events.append({"type": phase, "start": t, "end": t + duration})
            t += duration + (draw.integer("pause_frames") if phase == "cover" else 0)

        spec = SceneSpec(
            sequence_id=sequence_id,
            seed=seed,
            num_frames=t + 1 + draw.integer("hold_frames"),
            fps=float(seq["fps"]),
            image_width=int(seq["image_width"]),
            image_height=int(seq["image_height"]),
            num_objects=1,
            num_containers=0,
            num_screens=1,
            parameters={
                "scenario": self.name,
                "ball": {
                    "id": "ball",
                    "radius": float(scene["ball_radius"]),
                    "color_rgb": draw.choice("ball_colors"),
                    "xy": ball_xy,
                },
                "screen": {
                    "id": "screen",
                    "color_rgb": draw.choice("screen_colors"),
                    "y": screen_y,
                    "start_x": draw.side() * draw.real("screen_open_x"),
                    "cover_x": sight_x + draw.real("screen_offset"),
                    "final_x": draw.side() * draw.real("screen_open_x"),
                    "geometry": {
                        "width": draw.real("screen_width"),
                        "height": draw.real("screen_height"),
                        "thickness": float(scene["screen_thickness"]),
                    },
                },
                "events": events,
                "camera": camera,
            },
        )
        coverage = ball_coverage(spec.parameters, self.trajectories(spec))
        hidden = coverage[events[0]["end"] : events[1]["start"] + 1]
        if coverage[0] > 0 or coverage[-1] > 0 or min(hidden) < 1:
            raise ValueError(
                f"{sequence_id}: the screen must hide the ball while it pauses and leave it in plain "
                "view at both ends; check the screen size, screen_offset, screen_open_x and ball_x"
            )
        return spec

    @staticmethod
    def entities(spec: SceneSpec) -> list[dict[str, Any]]:
        return [ball_entity(spec.parameters["ball"]), screen_entity(spec.parameters["screen"])]

    @staticmethod
    def trajectories(spec: SceneSpec) -> dict[str, list[Vec3]]:
        ball, screen = spec.parameters["ball"], spec.parameters["screen"]
        cover, uncover = spec.parameters["events"]

        def screen_x(t: int) -> float:
            into = smoothstep((t - cover["start"]) / (cover["end"] - cover["start"]))
            away = smoothstep((t - uncover["start"]) / (uncover["end"] - uncover["start"]))
            return (
                screen["start_x"]
                + into * (screen["cover_x"] - screen["start_x"])
                + away * (screen["final_x"] - screen["cover_x"])
            )

        return {
            ball["id"]: [(*ball["xy"], ball["radius"])] * spec.num_frames,
            screen["id"]: [
                (screen_x(t), screen["y"], screen["geometry"]["height"] / 2)
                for t in range(spec.num_frames)
            ],
        }
