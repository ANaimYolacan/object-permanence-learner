"""Shared pieces of the scenarios with a screen: entities and line-of-sight checks.

A screen is an upright board standing on the table between the camera and the
objects. It blocks the view and nothing else: it never carries an object.

The line-of-sight checks run when a spec is sampled, so that a configuration
that would break a scenario's premise ("the ball is hidden when the cup is
lifted") fails at once instead of yielding sequences that do not show what they
are meant to show. The occlusion *ground truth* still comes from rendered pixels only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from simulation.scenarios.base_scenario import Vec3


def ball_entity(ball: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": ball["id"],
        "kind": "object",
        "shape": "sphere",
        "color_rgb": ball["color_rgb"],
        "radius": ball["radius"],
    }


def screen_entity(screen: Mapping[str, Any]) -> dict[str, Any]:
    """``screen["geometry"]``: ``width`` (x), ``height`` (z) and ``thickness`` (y) in metres."""
    return {
        "id": screen["id"],
        "kind": "screen",
        "shape": "board",
        "color_rgb": screen["color_rgb"],
        "geometry": dict(screen["geometry"]),
    }


def covered_fraction(
    camera: Sequence[float],
    screen_position: Sequence[float],
    screen_geometry: Mapping[str, float],
    ball_position: Sequence[float],
    ball_radius: float,
) -> float:
    """Fraction of sampled ball-surface points whose line of sight the screen blocks.

    0.0 = in plain view, 1.0 = fully hidden. The board is treated as a rectangle
    in its centre plane and the ball as 10% larger, so both extremes are conservative.
    """
    radius = 1.1 * ball_radius
    blocked = total = 0
    for i in range(1, 12):
        polar = math.pi * i / 12
        for j in range(24):
            azimuth = 2 * math.pi * j / 24
            point = (
                ball_position[0] + radius * math.sin(polar) * math.cos(azimuth),
                ball_position[1] + radius * math.sin(polar) * math.sin(azimuth),
                ball_position[2] + radius * math.cos(polar),
            )
            total += 1
            u = (screen_position[1] - camera[1]) / (point[1] - camera[1])
            if not 0.0 < u < 1.0:
                continue  # the point is in front of the screen
            x = camera[0] + u * (point[0] - camera[0])
            z = camera[2] + u * (point[2] - camera[2])
            blocked += (
                abs(x - screen_position[0]) <= screen_geometry["width"] / 2
                and z <= screen_position[2] + screen_geometry["height"] / 2
            )
    return blocked / total


def ball_coverage(
    parameters: Mapping[str, Any], trajectories: Mapping[str, Sequence[Vec3]]
) -> list[float]:
    """:func:`covered_fraction` of ``parameters["ball"]`` by ``parameters["screen"]``, per frame."""
    ball, screen = parameters["ball"], parameters["screen"]
    return [
        covered_fraction(
            parameters["camera"]["location"], at_screen, screen["geometry"], at_ball, ball["radius"]
        )
        for at_ball, at_screen in zip(
            trajectories[ball["id"]], trajectories[screen["id"]], strict=True
        )
    ]
