"""Host-side Blender backend: runs Blender as a subprocess for each sequence.

This module does **not** import bpy. It writes a job JSON (entities,
per-frame positions, camera, render settings, output paths), launches
``blender --background ... --python simulation/blender/entry.py -- job.json``
and converts Blender's raw measurements into a validated annotation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from object_permanence.data.annotations import SequenceAnnotation
from simulation.ground_truth import GenerationError, build_annotation
from simulation.interface import SceneSpec, SimulationBackend
from simulation.scenarios import SCENARIOS

ENTRY_SCRIPT = Path(__file__).with_name("entry.py")
BLENDER_ENV = "BLENDER_EXECUTABLE"
DEVICES = ("CPU", "OPTIX", "CUDA")
MAX_ENTITIES = 7  # label palette size in simulation/blender/renderer.py


def find_blender(configured: str | None = None) -> str:
    """Config value, then ``$BLENDER_EXECUTABLE``, then ``blender`` on PATH."""
    for candidate in (configured, os.environ.get(BLENDER_ENV), shutil.which("blender")):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise GenerationError(
        "Blender executable not found. Set blender.executable in the simulation "
        f"config or the {BLENDER_ENV} environment variable."
    )


class BlenderBackend(SimulationBackend):
    name: ClassVar[str] = "blender"

    def __init__(
        self,
        executable: str,
        samples: int,
        device: str = "CPU",
        timeout_s: float = 3600,
        frame_name_format: str = "{index:06d}.png",
    ) -> None:
        if device not in DEVICES:
            raise ValueError(f"unknown render device {device!r}; expected one of {DEVICES}")
        self.executable = executable
        self.device = device
        self.samples = int(samples)
        self.timeout_s = timeout_s
        self.frame_name_format = frame_name_format

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> BlenderBackend:
        blender_cfg = config.get("blender", {}) or {}
        return cls(
            executable=find_blender(blender_cfg.get("executable")),
            samples=config["render"]["samples"],
            device=config["render"].get("device", "CPU"),
            timeout_s=float(blender_cfg.get("timeout_s", 3600)),
        )

    def build_job(self, spec: SceneSpec, frames_dir: Path, masks_dir: Path, raw_path: Path) -> dict[str, Any]:
        scenario = SCENARIOS[spec.parameters["scenario"]]
        entities = scenario.entities(spec)
        if len(entities) > MAX_ENTITIES:
            raise GenerationError(f"at most {MAX_ENTITIES} entities supported, got {len(entities)}")
        for label, entity in enumerate(entities, start=1):
            entity["label"] = label
        return {
            "sequence_id": spec.sequence_id,
            "seed": spec.seed,
            "num_frames": spec.num_frames,
            "fps": spec.fps,
            "image_width": spec.image_width,
            "image_height": spec.image_height,
            "camera": spec.parameters["camera"],
            "render": {"samples": self.samples, "device": self.device},
            "entities": entities,
            "trajectories": {k: [list(p) for p in v] for k, v in scenario.trajectories(spec).items()},
            "frames_dir": str(frames_dir),
            "masks_dir": str(masks_dir),
            "raw_ground_truth_path": str(raw_path),
            "frame_name_format": self.frame_name_format,
        }

    def generate(
        self,
        spec: SceneSpec,
        frames_dir: str | os.PathLike[str],
        masks_dir: str | os.PathLike[str],
    ) -> SequenceAnnotation:
        # Absolute paths: Blender resolves relative render output paths
        # differently from Python's open(), which once split frames and masks.
        frames_dir, masks_dir = Path(frames_dir).resolve(), Path(masks_dir).resolve()
        with tempfile.TemporaryDirectory(prefix="opl_job_") as tmp:
            raw_path = Path(tmp) / "raw_ground_truth.json"
            job = self.build_job(spec, frames_dir, masks_dir, raw_path)
            job_path = Path(tmp) / "job.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")
            command = [
                self.executable, "--background", "--factory-startup",
                "--python-exit-code", "1", "--python", str(ENTRY_SCRIPT), "--", str(job_path),
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=self.timeout_s, check=False
            )
            if result.returncode != 0 or not raw_path.is_file():
                log = (result.stdout + result.stderr).strip().splitlines()[-40:]
                raise GenerationError(
                    f"Blender failed for {spec.sequence_id} (exit {result.returncode}):\n"
                    + "\n".join(log)
                )
            raw = json.loads(raw_path.read_text(encoding="utf-8"))

        metadata = {
            "scenario": spec.parameters["scenario"],
            "generator": {
                "backend": self.name,
                "blender_version": raw.get("blender_version"),
                "rgb_engine": "CYCLES",
                "samples": self.samples,
                "device": self.device,
                "device_name": raw.get("device_name"),
                "mask_engine": "BLENDER_WORKBENCH",
                "render_seconds": raw.get("render_seconds"),
                "rgb_seconds": raw.get("rgb_seconds"),
            },
        }
        return build_annotation(spec, job["entities"], raw, metadata)
