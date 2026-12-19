"""Rolling behind a screen: a ball rolls in on one side and out on the other.

The ball moves in a straight line at constant speed for the whole sequence,
including while hidden. It is fully visible in the first and last frame and
fully hidden in between. There is no container, so neither "it stayed where I
last saw it" nor "it moves with what covered it" gives the right position.

Coordinates: metres, Z up. Every entity position is its geometric centre.
"""

from __future__ import annotations

import math
from typing import Any

from simulation.interface import SceneSpec
from simulation.scenarios.base_scenario import Sampler, Scenario, Vec3
from simulation.scenarios.screens import ball_coverage, ball_entity, screen_entity


class RollingScreenScenario(Scenario):
    """Samples rolling-ball :class:`SceneSpec` instances from a simulation config."""

    name = "rolling_screen"

    def sample_spec(self, sequence_id: str, seed: int) -> SceneSpec:
        scene, seq = self.config["scene"], self.config["sequence"]
        draw = Sampler(self.rng(seed), scene)

        direction = draw.side()
        start = [-direction * draw.real("ball_start_x"), draw.real("ball_y")]
        end = [direction * draw.real("ball_start_x"), draw.real("ball_y")]
        speed = draw.real("ball_speed") / float(seq["fps"])  # metres per frame
        if speed <= 0:
            raise ValueError("scene.ball_speed must be positive")
        distance = math.hypot(end[0] - start[0], end[1] - start[1])
        steps = int(distance / speed)
        velocity = [speed * (e - s) / distance for s, e in zip(start, end, strict=True)]

        spec = SceneSpec(
            sequence_id=sequence_id,
            seed=seed,
            num_frames=steps + 1,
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
                    "start_xy": start,
                    "velocity_xy": velocity,  # metres per frame
                },
                "screen": {
                    "id": "screen",
                    "color_rgb": draw.choice("screen_colors"),
                    "xy": [draw.real("screen_x"), float(scene["screen_y"])],
                    "geometry": {
                        "width": draw.real("screen_width"),
                        "height": draw.real("screen_height"),
                        "thickness": float(scene["screen_thickness"]),
                    },
                },
                "camera": dict(self.config["camera"]),
            },
        )
        coverage = ball_coverage(spec.parameters, self.trajectories(spec))
        if coverage[0] > 0 or coverage[-1] > 0 or max(coverage) < 1:
            raise ValueError(
                f"{sequence_id}: the ball must start and end in plain view and be fully hidden in "
                "between; check scene.ball_start_x, ball_y, ball_speed and the screen size"
            )
        return spec

    @staticmethod
    def entities(spec: SceneSpec) -> list[dict[str, Any]]:
        return [ball_entity(spec.parameters["ball"]), screen_entity(spec.parameters["screen"])]

    @staticmethod
    def trajectories(spec: SceneSpec) -> dict[str, list[Vec3]]:
        ball, screen = spec.parameters["ball"], spec.parameters["screen"]
        (x, y), (vx, vy) = ball["start_xy"], ball["velocity_xy"]
        standing = (*screen["xy"], screen["geometry"]["height"] / 2)
        return {
            ball["id"]: [(x + vx * t, y + vy * t, ball["radius"]) for t in range(spec.num_frames)],
            screen["id"]: [standing] * spec.num_frames,
        }
