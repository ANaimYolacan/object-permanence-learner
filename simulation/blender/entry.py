"""Blender entry point: render one sequence described by a job JSON file.

Invoked by the host-side backend (``simulation/blender/backend.py``)::

    blender --background --factory-startup --python-exit-code 1 \\
            --python simulation/blender/entry.py -- <job.json>

Writes RGB frames, instance masks and a raw ground-truth JSON. Imports no
project code outside ``simulation/blender``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import bpy  # noqa: E402

from simulation.blender import renderer, scene_builder  # noqa: E402
from simulation.blender.container_factory import create_container  # noqa: E402
from simulation.blender.motion_generator import place_frame  # noqa: E402
from simulation.blender.object_factory import create_object  # noqa: E402
from simulation.blender.screen_factory import create_screen  # noqa: E402

FACTORIES = {"object": create_object, "container": create_container, "screen": create_screen}


def main(job_path: str) -> None:
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    started = time.time()
    scene = scene_builder.build_scene(job)

    objects = {}
    for entity in job["entities"]:
        color = renderer.LABEL_COLORS[int(entity["label"])]
        objects[entity["id"]] = FACTORIES[entity["kind"]](entity, color)

    os.makedirs(job["frames_dir"], exist_ok=True)
    os.makedirs(job["masks_dir"], exist_ok=True)
    trajectories = job["trajectories"]
    num_frames = int(job["num_frames"])
    name = job.get("frame_name_format", "{index:06d}.png")

    # Pass 1: RGB frames (model input).
    render = job["render"]
    device_name = renderer.configure_cycles(scene, render["samples"], job["seed"], render["device"])
    for t in range(num_frames):
        place_frame(objects, trajectories, t)
        renderer.render_to_file(scene, os.path.join(job["frames_dir"], name.format(index=t)))

    rgb_done = time.time()

    # Pass 2: masks and measurements (ground truth).
    renderer.configure_workbench(scene)
    tmp_dir = renderer.new_tmp_dir()
    frames = []
    try:
        for t in range(num_frames):
            place_frame(objects, trajectories, t)
            labels = renderer.render_labels(scene, tmp_dir)
            renderer.write_mask(os.path.join(job["masks_dir"], name.format(index=t)), labels)
            frames.append(renderer.measure_frame(scene, objects, job["entities"], labels, tmp_dir))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    raw = {
        "blender_version": bpy.app.version_string,
        "device_name": device_name,
        "render_seconds": round(time.time() - started, 2),
        "rgb_seconds": round(rgb_done - started, 2),
        "frames": frames,
    }
    with open(job["raw_ground_truth_path"], "w", encoding="utf-8") as f:
        json.dump(raw, f)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
