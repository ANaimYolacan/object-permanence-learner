"""Turn raw renderer measurements into a validated SequenceAnnotation.

Backend-independent and runs on the host, so the occlusion rules are unit-
tested without Blender. Occlusion status comes from pixel counts, not from
the scenario script:

* ``amodal_px`` = pixels the object would cover with nothing in front of it
  (object rendered alone); ``visible_px`` = its pixels in the full render.
* amodal 0                -> ``out_of_frame`` (nothing of it in the image)
* visible == amodal       -> ``visible``
* visible == 0            -> ``fully_occluded``
* otherwise               -> ``partially_occluded``

No thresholds: equality on exact (non-anti-aliased) pixel counts. Truncation
at the image border is not occlusion (an object half outside the image but
otherwise unobstructed is ``visible``). The occluder is the entity covering
most of the object's hidden pixels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from object_permanence.data.annotations import (
    ContainerState,
    EntityInfo,
    FrameAnnotation,
    ObjectState,
    OcclusionStatus,
    SequenceAnnotation,
)
from simulation.interface import SceneSpec


class GenerationError(RuntimeError):
    """Raised when rendered output is inconsistent with the scene description."""


def classify_visibility(visible_px: int, amodal_px: int) -> OcclusionStatus:
    if visible_px < 0 or amodal_px < 0:
        raise GenerationError("pixel counts must be non-negative")
    if visible_px > amodal_px:
        raise GenerationError(f"visible pixels ({visible_px}) exceed amodal pixels ({amodal_px})")
    if amodal_px == 0:
        return OcclusionStatus.OUT_OF_FRAME
    if visible_px == amodal_px:
        return OcclusionStatus.VISIBLE
    if visible_px == 0:
        return OcclusionStatus.FULLY_OCCLUDED
    return OcclusionStatus.PARTIALLY_OCCLUDED


def _entity_info(entity: Mapping[str, Any]) -> EntityInfo:
    attributes: dict[str, Any] = {"color_rgb": list(entity["color_rgb"])}
    if "radius" in entity:
        attributes["radius"] = entity["radius"]
    attributes.update(entity.get("geometry", {}))
    return EntityInfo(entity["id"], entity["shape"], attributes)


def build_annotation(
    spec: SceneSpec,
    entities: Sequence[Mapping[str, Any]],
    raw: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> SequenceAnnotation:
    """Build and validate the annotation for one rendered sequence.

    Args:
        spec: The scene specification that was rendered.
        entities: Entities as passed to the renderer, each with an integer ``label``.
        raw: Renderer output: ``{"frames": [{entity_id: measurement}, ...]}``.
        metadata: Extra provenance merged into the annotation metadata.
    """
    frames_raw = raw["frames"]
    if len(frames_raw) != spec.num_frames:
        raise GenerationError(f"renderer produced {len(frames_raw)} frames, spec has {spec.num_frames}")
    label_to_id = {int(e["label"]): e["id"] for e in entities}
    if len(label_to_id) != len(entities) or 0 in label_to_id:
        raise GenerationError("entity labels must be unique and non-zero")

    frames = []
    for t, measured in enumerate(frames_raw):
        objects, containers = [], []
        for entity in entities:
            m = measured[entity["id"]]
            if entity["kind"] == "object":
                status = classify_visibility(int(m["visible_px"]), int(m["amodal_px"]))
                occluder = None
                if status.is_occluded:
                    occluder = label_to_id.get(int(m["occluder_label"]))
                    if occluder is None:
                        raise GenerationError(
                            f"frame {t}: {entity['id']} is {status.value} but no known "
                            f"entity covers it (label {m['occluder_label']})"
                        )
                amodal = int(m["amodal_px"])
                objects.append(
                    ObjectState(
                        object_id=entity["id"],
                        position_image=tuple(m["image"]),
                        position_world=tuple(m["world"]),
                        occlusion=status,
                        occluder_id=occluder,
                        visible_fraction=int(m["visible_px"]) / amodal if amodal else 0.0,
                    )
                )
            else:
                containers.append(
                    ContainerState(
                        container_id=entity["id"],
                        position_image=tuple(m["image"]),
                        position_world=tuple(m["world"]),
                        orientation_world=tuple(m["quat"]),
                    )
                )
        frames.append(FrameAnnotation(t, t / spec.fps, tuple(objects), tuple(containers)))

    annotation = SequenceAnnotation(
        sequence_id=spec.sequence_id,
        fps=spec.fps,
        image_width=spec.image_width,
        image_height=spec.image_height,
        objects=tuple(_entity_info(e) for e in entities if e["kind"] == "object"),
        containers=tuple(_entity_info(e) for e in entities if e["kind"] == "container"),
        frames=tuple(frames),
        metadata={"seed": spec.seed, "scene_spec": spec.to_dict(), **(metadata or {})},
        mask_indices={e["id"]: int(e["label"]) for e in entities},
    )
    annotation.validate()
    return annotation
