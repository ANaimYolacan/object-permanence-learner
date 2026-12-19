"""Blender-side rendering and raw ground-truth measurement.

Three renders per frame:

1. RGB frame: Cycles (configurable device, fixed seed), written as PNG. This is model input.
2. Instance labels: Workbench, flat shading, per-object flat colours, no
   anti-aliasing or dithering, decoded to integer labels and written as an
   8-bit PNG mask (0 = background). Only visible pixels: a modal mask.
3. Amodal pixels: for each *object*, a Workbench render of that object
   alone, giving how many pixels it would cover if nothing occluded it.

Measurements (world/image positions, pixel counts, dominant occluder label)
are written as raw JSON. Turning them into occlusion statuses is done on the
host (``simulation.ground_truth``), where it is unit-tested.

Runs inside Blender's Python (imports bpy).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from typing import Any

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from simulation.blender.png_io import write_gray_png

# Label colours use only 0/1 channels so colour management cannot alter them.
LABEL_COLORS: dict[int, tuple[float, float, float]] = {
    0: (0.0, 0.0, 0.0),
    1: (1.0, 0.0, 0.0),
    2: (0.0, 1.0, 0.0),
    3: (0.0, 0.0, 1.0),
    4: (1.0, 1.0, 0.0),
    5: (1.0, 0.0, 1.0),
    6: (0.0, 1.0, 1.0),
    7: (1.0, 1.0, 1.0),
}
_PALETTE = np.array([LABEL_COLORS[k] for k in sorted(LABEL_COLORS)], dtype=np.float32)
_MAX_DECODE_DISTANCE = 0.02  # tolerance for 8-bit quantisation only


def select_device(scene: bpy.types.Scene, device: str) -> str:
    """Render Cycles on ``device`` ("CPU", "OPTIX" or "CUDA"); return its name.

    Fails if a requested GPU is missing instead of falling back to the CPU:
    devices give slightly different pixels, so a silent switch would mix them
    within a dataset.
    """
    if device == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = device
    preferences.refresh_devices()
    names = []
    for candidate in preferences.devices:
        candidate.use = candidate.type == device  # exactly one kind: never CPU + GPU
        if candidate.use:
            names.append(candidate.name)
    if not names:
        raise RuntimeError(f"no {device} device found; set render.device to CPU to render without a GPU")
    scene.cycles.device = "GPU"
    return ", ".join(names)


def configure_cycles(scene: bpy.types.Scene, samples: int, seed: int, device: str) -> str:
    """Set up the RGB pass; returns the name of the device in use."""
    scene.render.engine = "CYCLES"
    device_name = select_device(scene, device)
    # Keep the scene loaded between frames; only object positions change.
    scene.render.use_persistent_data = True
    scene.cycles.samples = int(samples)
    scene.cycles.seed = int(seed) % 2**31
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "AgX"
    scene.render.dither_intensity = 1.0
    _png_rgb(scene)
    return device_name


def configure_workbench(scene: bpy.types.Scene) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "OBJECT"
    shading.show_shadows = False
    shading.show_cavity = False
    shading.show_object_outline = False
    shading.show_specular_highlight = False
    scene.display.render_aa = "OFF"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.dither_intensity = 0.0
    _png_rgb(scene)


def _png_rgb(scene: bpy.types.Scene) -> None:
    settings = scene.render.image_settings
    settings.file_format = "PNG"
    settings.color_mode = "RGB"
    settings.color_depth = "8"


def render_to_file(scene: bpy.types.Scene, path: str) -> None:
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def render_rgb_array(scene: bpy.types.Scene, path: str) -> np.ndarray:
    """Render, reload the written PNG, return (H, W, 3) floats, top row first."""
    render_to_file(scene, path)
    image = bpy.data.images.load(path)
    try:
        w, h = image.size
        pixels = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return pixels.reshape(h, w, 4)[::-1, :, :3]


def decode_labels(rgb: np.ndarray) -> np.ndarray:
    """Map flat label colours to integer labels; fail on unexpected colours."""
    distances = np.linalg.norm(rgb[:, :, None, :] - _PALETTE[None, None, :, :], axis=-1)
    labels = distances.argmin(axis=-1)
    worst = float(distances.min(axis=-1).max())
    if worst > _MAX_DECODE_DISTANCE:
        raise RuntimeError(f"Mask render contains non-palette colours (distance {worst:.3f})")
    return labels.astype(np.uint8)


def project(scene: bpy.types.Scene, point: Vector) -> tuple[list[float], float]:
    """Normalized image coordinates (origin top-left, y down) and camera depth."""
    v = world_to_camera_view(scene, scene.camera, point)
    return [float(v.x), float(1.0 - v.y)], float(v.z)


def render_labels(scene: bpy.types.Scene, tmp_dir: str) -> np.ndarray:
    return decode_labels(render_rgb_array(scene, os.path.join(tmp_dir, "labels.png")))


def render_amodal(
    scene: bpy.types.Scene,
    target: bpy.types.Object,
    tmp_dir: str,
) -> np.ndarray:
    """Labels with every mesh except ``target`` hidden from render."""
    hidden = [o for o in scene.objects if o.type == "MESH" and o is not target and not o.hide_render]
    for o in hidden:
        o.hide_render = True
    try:
        return render_labels(scene, tmp_dir)
    finally:
        for o in hidden:
            o.hide_render = False


def measure_frame(
    scene: bpy.types.Scene,
    objects: Mapping[str, bpy.types.Object],
    entities: list[dict[str, Any]],
    labels: np.ndarray,
    tmp_dir: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for entity in entities:
        obj = objects[entity["id"]]
        label = int(entity["label"])
        world = obj.matrix_world.translation.copy()
        image, depth = project(scene, world)
        q = obj.matrix_world.to_quaternion()
        record: dict[str, Any] = {
            "world": [float(world.x), float(world.y), float(world.z)],
            "image": image,
            "depth": depth,
            "quat": [float(q.w), float(q.x), float(q.y), float(q.z)],
            "visible_px": int(np.count_nonzero(labels == label)),
            "amodal_px": None,
            "occluder_label": 0,
        }
        if entity["kind"] == "object":
            amodal = render_amodal(scene, obj, tmp_dir) == label
            record["amodal_px"] = int(np.count_nonzero(amodal))
            covering = labels[amodal & (labels != label)]
            covering = covering[covering != 0]
            if covering.size:
                record["occluder_label"] = int(np.bincount(covering).argmax())
        out[entity["id"]] = record
    return out


def write_mask(path: str, labels: np.ndarray) -> None:
    write_gray_png(path, [row.tobytes() for row in labels.astype(np.uint8)], labels.shape[1])


def new_tmp_dir() -> str:
    return tempfile.mkdtemp(prefix="opl_render_")
