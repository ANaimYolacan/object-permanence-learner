"""Blender-side: create target objects (currently: spheres) from job entities.

Runs inside Blender's Python (imports bpy). Object origins are geometric centres.
"""

from __future__ import annotations

from typing import Any

import bpy

from simulation.blender.scene_builder import make_material


def create_object(entity: dict[str, Any], label_color: tuple[float, float, float]) -> bpy.types.Object:
    if entity["shape"] != "sphere":
        raise ValueError(f"Unsupported object shape {entity['shape']!r}")
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=float(entity["radius"]), segments=48, ring_count=24, location=(0.0, 0.0, 0.0)
    )
    obj = bpy.context.active_object
    obj.name = entity["id"]
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    obj.data.materials.append(make_material(entity["id"], tuple(entity["color_rgb"]), 0.35))
    obj.color = (*label_color, 1.0)  # flat colour for the mask pass
    return obj
