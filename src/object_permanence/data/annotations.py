"""Ground-truth annotation schema for rendered (or hand-labelled) sequences.

This is the contract between data producers (the simulation layer, later also
real-world labelling tools) and consumers (training-target construction and
evaluation). It is **ground truth**: it must never be fed to a model's
forward pass. See ``docs/dataset_format.md`` for the full specification.

Conventions:
    * Image coordinates are normalized: ``(x, y)`` with origin at the top-left
      image corner, x to the right, y downwards; ``(0, 0)`` is the top-left
      corner and ``(1, 1)`` the bottom-right corner of the image.
    * ``position_image`` is the projection of the entity's reference point
      (its 3D centre) and is defined even while the entity is hidden. It may
      lie outside ``[0, 1]`` when the entity is out of frame.
    * World coordinates are metres in a right-handed, Z-up frame (Blender's).
    * Orientations are unit quaternions ``(w, x, y, z)``.

This module intentionally depends only on the standard library so that it can
also be imported from Blender's bundled Python when exporting annotations.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

# 0.2.0: optional instance masks (mask_indices)
# 0.3.0: optional containment (container_id, has_containment)
# 0.4.0: optional screens
SCHEMA_VERSION = "0.4.0"

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


class AnnotationError(ValueError):
    """Raised when an annotation violates the schema."""


class OcclusionStatus(StrEnum):
    """Visibility state of an object in one frame."""

    VISIBLE = "visible"
    PARTIALLY_OCCLUDED = "partially_occluded"
    FULLY_OCCLUDED = "fully_occluded"
    OUT_OF_FRAME = "out_of_frame"

    @property
    def is_visible(self) -> bool:
        """True if at least part of the object is visible in the image."""
        return self in (OcclusionStatus.VISIBLE, OcclusionStatus.PARTIALLY_OCCLUDED)

    @property
    def is_occluded(self) -> bool:
        """True if another entity covers (part of) the object."""
        return self in (
            OcclusionStatus.PARTIALLY_OCCLUDED,
            OcclusionStatus.FULLY_OCCLUDED,
        )


@dataclass(frozen=True)
class EntityInfo:
    """Static, per-sequence description of an object, container or screen.

    ``attributes`` holds free-form, JSON-serializable properties such as
    ``{"color_rgb": [0.9, 0.1, 0.1], "size": 0.05}``; they are used to slice
    evaluation results (e.g. unseen colors), not as model input.
    """

    entity_id: str
    category: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectState:
    """Ground-truth state of one tracked object in one frame.

    ``occluder_id`` and ``container_id`` answer different questions:
    ``occluder_id`` is what blocks the camera's view of the object;
    ``container_id`` is the container physically enclosing it (``None`` = in no
    container, but only if the sequence has ``has_containment``). They differ
    e.g. when a decoy cup passes in front of the cup holding the ball.
    """

    object_id: str
    position_image: Vec2
    position_world: Vec3
    occlusion: OcclusionStatus
    occluder_id: str | None = None
    visible_fraction: float | None = None
    container_id: str | None = None

    @property
    def is_visible(self) -> bool:
        return self.occlusion.is_visible


@dataclass(frozen=True)
class ContainerState:
    """Ground-truth state of one container in one frame."""

    container_id: str
    position_image: Vec2
    position_world: Vec3
    orientation_world: Quat


@dataclass(frozen=True)
class ScreenState:
    """Ground-truth state of one screen in one frame.

    A screen only blocks the view: it never holds or carries an object, so it
    can be an ``occluder_id`` but never a ``container_id``.
    """

    screen_id: str
    position_image: Vec2
    position_world: Vec3
    orientation_world: Quat


@dataclass(frozen=True)
class FrameAnnotation:
    """All entity states for a single frame."""

    frame_index: int
    timestamp: float
    objects: tuple[ObjectState, ...]
    containers: tuple[ContainerState, ...]
    screens: tuple[ScreenState, ...] = ()

    def object_state(self, object_id: str) -> ObjectState:
        for state in self.objects:
            if state.object_id == object_id:
                return state
        raise KeyError(object_id)


@dataclass(frozen=True)
class SequenceAnnotation:
    """Ground truth for one video sequence.

    ``mask_indices`` maps entity ids to the integer value that entity's
    *visible* pixels carry in the per-frame instance masks (0 is background).
    It is empty when the sequence has no masks.

    ``has_containment`` states whether ``ObjectState.container_id`` was
    annotated. Without it, ``container_id=None`` means "unknown", not "in no
    container", and container metrics must not be computed.
    """

    sequence_id: str
    fps: float
    image_width: int
    image_height: int
    objects: tuple[EntityInfo, ...]
    containers: tuple[EntityInfo, ...]
    frames: tuple[FrameAnnotation, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    mask_indices: dict[str, int] = field(default_factory=dict)
    has_containment: bool = False
    schema_version: str = SCHEMA_VERSION
    screens: tuple[EntityInfo, ...] = ()

    @property
    def has_masks(self) -> bool:
        return bool(self.mask_indices)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def object_ids(self) -> tuple[str, ...]:
        return tuple(o.entity_id for o in self.objects)

    @property
    def container_ids(self) -> tuple[str, ...]:
        return tuple(c.entity_id for c in self.containers)

    @property
    def screen_ids(self) -> tuple[str, ...]:
        return tuple(s.entity_id for s in self.screens)

    @property
    def entities(self) -> tuple[EntityInfo, ...]:
        """All declared entities: objects, containers and screens."""
        return (*self.objects, *self.containers, *self.screens)

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """Check internal consistency; raise :class:`AnnotationError` if invalid."""
        errors = list(_validation_errors(self))
        if errors:
            shown = "\n  - ".join(errors[:20])
            more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
            raise AnnotationError(
                f"Invalid annotation for sequence {self.sequence_id!r}:\n  - {shown}{more}"
            )

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence_id": self.sequence_id,
            "fps": self.fps,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "objects": [_entity_to_dict(e) for e in self.objects],
            "containers": [_entity_to_dict(e) for e in self.containers],
            "screens": [_entity_to_dict(e) for e in self.screens],
            "frames": [_frame_to_dict(f) for f in self.frames],
            "mask_indices": self.mask_indices,
            "has_containment": self.has_containment,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SequenceAnnotation:
        try:
            return cls(
                schema_version=str(data["schema_version"]),
                sequence_id=str(data["sequence_id"]),
                fps=float(data["fps"]),
                image_width=int(data["image_width"]),
                image_height=int(data["image_height"]),
                objects=tuple(_entity_from_dict(e) for e in data["objects"]),
                containers=tuple(_entity_from_dict(e) for e in data["containers"]),
                # Absent before 0.4.0: no screens.
                screens=tuple(_entity_from_dict(e) for e in data.get("screens", ())),
                frames=tuple(_frame_from_dict(f) for f in data["frames"]),
                metadata=dict(data.get("metadata", {})),
                # Absent in 0.1.x files: no masks.
                mask_indices={str(k): int(v) for k, v in data.get("mask_indices", {}).items()},
                # Absent before 0.3.0: containment unknown.
                has_containment=bool(data.get("has_containment", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AnnotationError(f"Malformed annotation data: {exc!r}") from exc


def save_annotation(annotation: SequenceAnnotation, path: str | os.PathLike[str]) -> None:
    """Validate and write an annotation as JSON."""
    annotation.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(annotation.to_dict(), f, indent=2)


def load_annotation(path: str | os.PathLike[str], validate: bool = True) -> SequenceAnnotation:
    """Read an annotation JSON file, validating it by default."""
    with Path(path).open("r", encoding="utf-8") as f:
        annotation = SequenceAnnotation.from_dict(json.load(f))
    if validate:
        annotation.validate()
    return annotation


# ---------------------------------------------------------------------- #
# Internal helpers
# ---------------------------------------------------------------------- #
def _entity_to_dict(e: EntityInfo) -> dict[str, Any]:
    return {"entity_id": e.entity_id, "category": e.category, "attributes": e.attributes}


def _entity_from_dict(d: dict[str, Any]) -> EntityInfo:
    return EntityInfo(str(d["entity_id"]), str(d["category"]), dict(d.get("attributes", {})))


def _frame_to_dict(f: FrameAnnotation) -> dict[str, Any]:
    return {
        "frame_index": f.frame_index,
        "timestamp": f.timestamp,
        "objects": [
            {
                "object_id": o.object_id,
                "position_image": list(o.position_image),
                "position_world": list(o.position_world),
                "occlusion": o.occlusion.value,
                "occluder_id": o.occluder_id,
                "visible_fraction": o.visible_fraction,
                "container_id": o.container_id,
            }
            for o in f.objects
        ],
        "containers": [
            {
                "container_id": c.container_id,
                "position_image": list(c.position_image),
                "position_world": list(c.position_world),
                "orientation_world": list(c.orientation_world),
            }
            for c in f.containers
        ],
        "screens": [
            {
                "screen_id": s.screen_id,
                "position_image": list(s.position_image),
                "position_world": list(s.position_world),
                "orientation_world": list(s.orientation_world),
            }
            for s in f.screens
        ],
    }


def _floats(values: Iterable[Any], n: int, name: str) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    if len(out) != n:
        raise ValueError(f"{name} must have {n} components, got {len(out)}")
    return out


def _frame_from_dict(d: dict[str, Any]) -> FrameAnnotation:
    objects = tuple(
        ObjectState(
            object_id=str(o["object_id"]),
            position_image=_floats(o["position_image"], 2, "position_image"),  # type: ignore[arg-type]
            position_world=_floats(o["position_world"], 3, "position_world"),  # type: ignore[arg-type]
            occlusion=OcclusionStatus(o["occlusion"]),
            occluder_id=o.get("occluder_id"),
            visible_fraction=(
                None if o.get("visible_fraction") is None else float(o["visible_fraction"])
            ),
            container_id=o.get("container_id"),
        )
        for o in d["objects"]
    )
    containers = tuple(
        ContainerState(
            container_id=str(c["container_id"]),
            position_image=_floats(c["position_image"], 2, "position_image"),  # type: ignore[arg-type]
            position_world=_floats(c["position_world"], 3, "position_world"),  # type: ignore[arg-type]
            orientation_world=_floats(c["orientation_world"], 4, "orientation_world"),  # type: ignore[arg-type]
        )
        for c in d["containers"]
    )
    screens = tuple(
        ScreenState(
            screen_id=str(s["screen_id"]),
            position_image=_floats(s["position_image"], 2, "position_image"),  # type: ignore[arg-type]
            position_world=_floats(s["position_world"], 3, "position_world"),  # type: ignore[arg-type]
            orientation_world=_floats(s["orientation_world"], 4, "orientation_world"),  # type: ignore[arg-type]
        )
        for s in d.get("screens", ())
    )
    return FrameAnnotation(
        int(d["frame_index"]), float(d["timestamp"]), objects, containers, screens
    )


def _all_finite(values: Iterable[float]) -> bool:
    return all(math.isfinite(v) for v in values)


def _validation_errors(a: SequenceAnnotation) -> Iterable[str]:
    if a.schema_version.split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        yield f"schema_version {a.schema_version!r} incompatible with {SCHEMA_VERSION!r}"
    if not a.sequence_id:
        yield "sequence_id is empty"
    if not (math.isfinite(a.fps) and a.fps > 0):
        yield f"fps must be positive, got {a.fps}"
    if a.image_width <= 0 or a.image_height <= 0:
        yield f"image size must be positive, got {a.image_width}x{a.image_height}"
    if not a.frames:
        yield "sequence has no frames"

    object_ids = a.object_ids
    container_ids = a.container_ids
    screen_ids = a.screen_ids
    all_ids = object_ids + container_ids + screen_ids
    if len(set(all_ids)) != len(all_ids):
        yield "entity ids must be unique across objects, containers and screens"
    known = set(all_ids)

    if a.mask_indices:
        unknown = set(a.mask_indices) - known
        if unknown:
            yield f"mask_indices refers to unknown entities {sorted(unknown)}"
        values = list(a.mask_indices.values())
        if len(set(values)) != len(values):
            yield "mask_indices values must be unique"
        if any(not 1 <= v <= 65535 for v in values):
            yield "mask_indices values must be in [1, 65535] (0 is background)"

    previous_time = -math.inf
    for i, frame in enumerate(a.frames):
        where = f"frame {i}"
        if frame.frame_index != i:
            yield f"{where}: frame_index is {frame.frame_index}, expected {i}"
        if not math.isfinite(frame.timestamp) or frame.timestamp <= previous_time:
            yield f"{where}: timestamps must be finite and strictly increasing"
        previous_time = frame.timestamp

        frame_object_ids = [o.object_id for o in frame.objects]
        if sorted(frame_object_ids) != sorted(object_ids):
            # Every object is annotated in every frame, including while hidden.
            yield f"{where}: object ids {frame_object_ids} != declared {list(object_ids)}"
        frame_container_ids = [c.container_id for c in frame.containers]
        if sorted(frame_container_ids) != sorted(container_ids):
            yield f"{where}: container ids {frame_container_ids} != declared {list(container_ids)}"
        frame_screen_ids = [s.screen_id for s in frame.screens]
        if sorted(frame_screen_ids) != sorted(screen_ids):
            yield f"{where}: screen ids {frame_screen_ids} != declared {list(screen_ids)}"

        for o in frame.objects:
            ow = f"{where}, object {o.object_id!r}"
            if not _all_finite((*o.position_image, *o.position_world)):
                yield f"{ow}: positions must be finite"
            elif o.is_visible and not all(0.0 <= v <= 1.0 for v in o.position_image):
                yield f"{ow}: visible object has position_image outside [0, 1]"
            if o.occlusion.is_occluded:
                if o.occluder_id is None:
                    yield f"{ow}: occluded object needs an occluder_id"
                elif o.occluder_id not in known or o.occluder_id == o.object_id:
                    yield f"{ow}: invalid occluder_id {o.occluder_id!r}"
            elif o.occluder_id is not None:
                yield f"{ow}: occluder_id set but status is {o.occlusion.value}"
            if o.container_id is not None:
                if not a.has_containment:
                    yield f"{ow}: container_id set but has_containment is false"
                if o.container_id not in container_ids:
                    yield f"{ow}: container_id {o.container_id!r} is not a declared container"
            if o.visible_fraction is not None:
                vf = o.visible_fraction
                if not 0.0 <= vf <= 1.0:
                    yield f"{ow}: visible_fraction must be in [0, 1]"
                elif not o.is_visible and vf != 0.0:
                    yield f"{ow}: hidden object must have visible_fraction 0"

        posed = [(f"container {c.container_id!r}", c) for c in frame.containers]
        posed += [(f"screen {s.screen_id!r}", s) for s in frame.screens]
        for label, p in posed:
            if not _all_finite((*p.position_image, *p.position_world, *p.orientation_world)):
                yield f"{where}, {label}: values must be finite"
            elif abs(math.sqrt(sum(q * q for q in p.orientation_world)) - 1.0) > 1e-3:
                yield f"{where}, {label}: orientation_world must be a unit quaternion"
