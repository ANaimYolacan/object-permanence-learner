"""Blender-side: create containers (currently: inverted cups) from job entities.

Runs inside Blender's Python (imports bpy). A cup is a closed truncated cone,
wide end down, with its origin at the geometric centre. From the outside it
renders like a hollow cup, which is all the camera can see.
"""

from __future__ import annotations

from typing import Any

import bpy

from simulation.blender.scene_builder import make_material


def create_container(entity: dict[str, Any], label_color: tuple[float, float, float]) -> bpy.types.Object:
    if entity["shape"] != "cup":
        raise ValueError(f"Unsupported container shape {entity['shape']!r}")
    geometry = entity["geometry"]
    bpy.ops.mesh.primitive_cone_add(
        vertices=48,
        radius1=float(geometry["bottom_radius"]),
        radius2=float(geometry["top_radius"]),
        depth=float(geometry["height"]),
        location=(0.0, 0.0, 0.0),
    )
    obj = bpy.context.active_object
    obj.name = entity["id"]
    obj.data.materials.append(make_material(entity["id"], tuple(entity["color_rgb"]), 0.55))
    obj.color = (*label_color, 1.0)
    return obj
