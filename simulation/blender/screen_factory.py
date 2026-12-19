"""Blender-side: create screens (upright boards that only block the view) from job entities.

Runs inside Blender's Python (imports bpy). The origin is the geometric centre.
"""

from __future__ import annotations

from typing import Any

import bpy

from simulation.blender.scene_builder import make_material


def create_screen(entity: dict[str, Any], label_color: tuple[float, float, float]) -> bpy.types.Object:
    if entity["shape"] != "board":
        raise ValueError(f"Unsupported screen shape {entity['shape']!r}")
    geometry = entity["geometry"]
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = entity["id"]
    obj.scale = (float(geometry["width"]), float(geometry["thickness"]), float(geometry["height"]))
    # Into the mesh, so that the object's transform stays a pure pose.
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(make_material(entity["id"], tuple(entity["color_rgb"]), 0.7))
    obj.color = (*label_color, 1.0)
    return obj
