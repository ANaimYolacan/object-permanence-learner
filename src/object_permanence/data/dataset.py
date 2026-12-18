"""Sequence datasets with an explicit split between model input and ground truth.

A :class:`Sample` has two parts:

* ``sample.observation`` – the **only** thing a model may receive at inference:
  RGB frames and their timestamps.
* ``sample.annotation`` – ground truth (:class:`SequenceAnnotation`), used to
  build training targets and to evaluate. Never pass it into ``forward()``.
* ``sample.masks`` – optional ground-truth instance masks (T, H, W). Same rule:
  training targets / evaluation / clearly labelled oracle ablations only.

Datasets are plain Python sequences (``__len__`` / ``__getitem__``) and can be
wrapped by ``torch.utils.data.DataLoader`` with a custom collate function once
the training pipeline exists.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from object_permanence.data.annotations import SequenceAnnotation, load_annotation
from object_permanence.utils.config import resolve_path

FrameLoader = Callable[[Path], np.ndarray]
"""Callable that loads one frame as an RGB ``uint8`` array of shape (H, W, 3)."""

MaskLoader = Callable[[Path], np.ndarray]
"""Callable that loads one instance mask as an integer array of shape (H, W)."""

DEFAULT_FRAME_NAME_FORMAT = "{index:06d}.png"


def load_frame_cv2(path: Path) -> np.ndarray:
    """Load an image file as RGB ``uint8`` (H, W, 3) using OpenCV."""
    import cv2  # imported lazily: only needed when frames are actually read

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read frame: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mask_cv2(path: Path) -> np.ndarray:
    """Load a single-channel 8/16-bit instance-mask PNG as (H, W) ``uint16``."""
    import cv2

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    if mask.ndim != 2:
        raise ValueError(f"{path}: instance mask must be single-channel, got shape {mask.shape}")
    return mask.astype(np.uint16)


def entity_mask(masks: np.ndarray, annotation: SequenceAnnotation, entity_id: str) -> np.ndarray:
    """Boolean visible-pixel mask(s) of one entity from an instance-mask array."""
    if entity_id not in annotation.mask_indices:
        raise KeyError(f"No mask index for entity {entity_id!r}")
    return masks == annotation.mask_indices[entity_id]


@dataclass(frozen=True)
class Observation:
    """Model input for one sequence: pixels and timing only.

    ``sequence_id`` is bookkeeping for logging/evaluation; models must not use it.
    """

    sequence_id: str
    frames: np.ndarray  # (T, H, W, 3) uint8, RGB
    timestamps: np.ndarray  # (T,) float64, seconds

    def __post_init__(self) -> None:
        if self.frames.ndim != 4 or self.frames.shape[-1] != 3:
            raise ValueError(f"frames must have shape (T, H, W, 3), got {self.frames.shape}")
        if self.timestamps.shape != (self.frames.shape[0],):
            raise ValueError("timestamps must have shape (T,) matching frames")

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])


@dataclass(frozen=True)
class Sample:
    """One sequence: model input plus ground truth, kept in separate fields."""

    observation: Observation
    annotation: SequenceAnnotation
    masks: np.ndarray | None = None  # (T, H, W) uint16 instance ids; ground truth


class SequenceDataset(ABC):
    """Base interface: an indexable collection of :class:`Sample` objects."""

    @property
    @abstractmethod
    def sequence_ids(self) -> tuple[str, ...]:
        """Sequence ids in index order."""

    @abstractmethod
    def load_annotation(self, index: int) -> SequenceAnnotation:
        """Load only the ground truth (cheap; no pixels)."""

    @abstractmethod
    def __getitem__(self, index: int) -> Sample: ...

    def __len__(self) -> int:
        return len(self.sequence_ids)


class RenderedSequenceDataset(SequenceDataset):
    """Sequences stored as image files plus one annotation JSON per sequence.

    Layout (see ``docs/dataset_format.md``)::

        <frames_root>/<sequence_id>/000000.png, 000001.png, ...
        <annotations_root>/<sequence_id>.json
        <masks_root>/<sequence_id>/000000.png, ...      (optional)

    Sequences are discovered from the annotation files, sorted by id. Masks
    are loaded only if ``load_masks`` is True and the annotation declares
    ``mask_indices``.
    """

    def __init__(
        self,
        frames_root: str | os.PathLike[str],
        annotations_root: str | os.PathLike[str],
        frame_name_format: str = DEFAULT_FRAME_NAME_FORMAT,
        frame_loader: FrameLoader = load_frame_cv2,
        validate: bool = True,
        masks_root: str | os.PathLike[str] | None = None,
        mask_name_format: str = DEFAULT_FRAME_NAME_FORMAT,
        mask_loader: MaskLoader = load_mask_cv2,
        load_masks: bool = False,
    ) -> None:
        self.frames_root = resolve_path(frames_root)
        self.annotations_root = resolve_path(annotations_root)
        self.frame_name_format = frame_name_format
        self.frame_loader = frame_loader
        self.validate = validate
        self.masks_root = resolve_path(masks_root) if masks_root is not None else None
        self.mask_name_format = mask_name_format
        self.mask_loader = mask_loader
        self.load_masks = load_masks
        if load_masks and self.masks_root is None:
            raise ValueError("load_masks=True requires masks_root")
        if not self.annotations_root.is_dir():
            raise FileNotFoundError(f"Annotations directory not found: {self.annotations_root}")
        self._sequence_ids = tuple(sorted(p.stem for p in self.annotations_root.glob("*.json")))

    @classmethod
    def from_config(cls, config: Mapping[str, Any], **kwargs: Any) -> RenderedSequenceDataset:
        """Build from a dataset config (see ``configs/dataset/default.yaml``)."""
        options: dict[str, Any] = {
            "frame_name_format": config.get("frame_name_format", DEFAULT_FRAME_NAME_FORMAT),
            "masks_root": config.get("masks_root"),
            "mask_name_format": config.get("mask_name_format", DEFAULT_FRAME_NAME_FORMAT),
        }
        options.update(kwargs)
        return cls(config["frames_root"], config["annotations_root"], **options)

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        return self._sequence_ids

    def load_annotation(self, index: int) -> SequenceAnnotation:
        sequence_id = self._sequence_ids[index]
        annotation = load_annotation(
            self.annotations_root / f"{sequence_id}.json", validate=self.validate
        )
        if annotation.sequence_id != sequence_id:
            raise ValueError(
                f"Annotation file {sequence_id}.json declares sequence_id "
                f"{annotation.sequence_id!r}"
            )
        return annotation

    def load_observation(self, index: int, annotation: SequenceAnnotation) -> Observation:
        sequence_id = self._sequence_ids[index]
        frame_dir = self.frames_root / sequence_id
        frames = []
        for frame in annotation.frames:
            path = frame_dir / self.frame_name_format.format(index=frame.frame_index)
            image = self.frame_loader(path)
            if image.shape != (annotation.image_height, annotation.image_width, 3):
                raise ValueError(
                    f"{path}: shape {image.shape} does not match annotation size "
                    f"{annotation.image_height}x{annotation.image_width}x3"
                )
            frames.append(image)
        timestamps = np.array([f.timestamp for f in annotation.frames], dtype=np.float64)
        return Observation(sequence_id, np.stack(frames), timestamps)

    def load_masks_for(self, index: int, annotation: SequenceAnnotation) -> np.ndarray:
        """Load ground-truth instance masks (T, H, W) for one sequence.

        With ``validate``, also checks consistency with the annotation: values
        are background or declared indices, and objects annotated as hidden
        (fully occluded / out of frame) have no visible pixels.
        """
        if self.masks_root is None:
            raise ValueError("Dataset has no masks_root")
        if not annotation.has_masks:
            raise ValueError(f"Sequence {annotation.sequence_id!r} declares no mask_indices")
        mask_dir = self.masks_root / self._sequence_ids[index]
        masks = []
        for frame in annotation.frames:
            path = mask_dir / self.mask_name_format.format(index=frame.frame_index)
            mask = self.mask_loader(path)
            if mask.shape != (annotation.image_height, annotation.image_width):
                raise ValueError(f"{path}: mask shape {mask.shape} does not match annotation size")
            masks.append(mask)
        stacked = np.stack(masks).astype(np.uint16)
        if self.validate:
            _check_masks(stacked, annotation)
        return stacked

    def __getitem__(self, index: int) -> Sample:
        annotation = self.load_annotation(index)
        observation = self.load_observation(index, annotation)
        masks = self.load_masks_for(index, annotation) if self.load_masks else None
        return Sample(observation, annotation, masks)


def _check_masks(masks: np.ndarray, annotation: SequenceAnnotation) -> None:
    allowed = np.array([0, *annotation.mask_indices.values()], dtype=np.uint16)
    unexpected = np.setdiff1d(np.unique(masks), allowed)
    if unexpected.size:
        raise ValueError(
            f"{annotation.sequence_id}: masks contain undeclared values {unexpected.tolist()}"
        )
    for t, frame in enumerate(annotation.frames):
        for state in frame.objects:
            index = annotation.mask_indices.get(state.object_id)
            if index is not None and not state.is_visible and np.any(masks[t] == index):
                raise ValueError(
                    f"{annotation.sequence_id} frame {t}: object {state.object_id!r} is "
                    f"annotated as {state.occlusion.value} but has visible mask pixels"
                )
