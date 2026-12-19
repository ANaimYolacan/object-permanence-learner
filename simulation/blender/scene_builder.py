"""Blender-side: build the static scene (camera, light, table, world) from a job.

Runs inside Blender's Python (imports bpy). Never import this from object_permanence.
"""

from __future__ import annotations

from typing import Any

import bpy
from mathutils import Vector

TABLE_COLOR = (0.55, 0.52, 0.48)
WORLD_COLOR = (0.60, 0.62, 0.65)


def _material(name: str, rgb: tuple[float, float, float], roughness: float = 0.5) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def clear_scene() -> bpy.types.Scene:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    return bpy.context.scene


def build_scene(job: dict[str, Any]) -> bpy.types.Scene:
    scene = clear_scene()
    scene.render.resolution_x = int(job["image_width"])
    scene.render.resolution_y = int(job["image_height"])
    scene.render.resolution_percentage = 100
    scene.render.fps = int(round(job["fps"]))

    cam_cfg = job["camera"]
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    cam.data.lens = float(cam_cfg["lens_mm"])
    cam.data.clip_start = 0.01
    cam.location = Vector(cam_cfg["location"])
    direction = Vector(cam_cfg["target"]) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 3.0
    sun.data.angle = 0.2
    sun.rotation_euler = (0.7, 0.3, 0.6)

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "table"
    table.data.materials.append(_material("table", TABLE_COLOR, roughness=0.8))
    table.color = (0.0, 0.0, 0.0, 1.0)  # label 0 (background) in the mask pass

    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.color = (0.0, 0.0, 0.0)  # Workbench background = label 0
    if world.node_tree is None:
        world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (*WORLD_COLOR, 1.0)
        background.inputs["Strength"].default_value = 0.6
    return scene


def make_material(name: str, rgb: tuple[float, float, float], roughness: float = 0.5) -> bpy.types.Material:
    return _material(name, rgb, roughness)
