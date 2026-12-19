"""Blender-side: place entities for a given frame.

Motion is computed on the host (``simulation.scenarios``) and passed in as
per-frame centre positions, so Blender holds no scenario logic. Objects are
positioned directly per frame rather than keyframed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import bpy


def place_frame(
    objects: Mapping[str, bpy.types.Object],
    trajectories: Mapping[str, Sequence[Sequence[float]]],
    frame: int,
) -> None:
    for entity_id, obj in objects.items():
        obj.location = tuple(trajectories[entity_id][frame])
    bpy.context.view_layer.update()
