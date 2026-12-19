"""Evaluation orchestration: ground-truth extraction, alignment, metric aggregation.

This is the one place where model outputs meet ground truth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from object_permanence.data.annotations import SequenceAnnotation
from object_permanence.evaluation.metrics import (
    CONTAINER_SCOPES,
    NO_CONTAINER,
    NO_TRACK,
    OCCLUSION_CODES,
    SUBSETS,
    UNITS,
    AlignedSequence,
    ContainerChoice,
    IdentitySwitches,
    Metric,
    MetricResult,
    PositionError,
)
from object_permanence.state_estimation.estimates import SequenceEstimate


def ground_truth_arrays(
    annotation: SequenceAnnotation,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Return ``(object_ids, positions (T, N, 2), occlusion codes (T, N))`` from GT.

    Occlusion codes follow :data:`~object_permanence.evaluation.metrics.OCCLUSION_CODES`.
    """
    object_ids = annotation.object_ids
    t, n = annotation.num_frames, len(object_ids)
    positions = np.empty((t, n, 2), dtype=np.float64)
    occlusion = np.empty((t, n), dtype=np.int8)
    for i, frame in enumerate(annotation.frames):
        for j, object_id in enumerate(object_ids):
            state = frame.object_state(object_id)
            positions[i, j] = state.position_image
            occlusion[i, j] = OCCLUSION_CODES[state.occlusion]
    return object_ids, positions, occlusion


def containment_arrays(
    annotation: SequenceAnnotation,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Return ``(container positions (T, C, 2), container index (T, N))`` from GT.

    ``(None, None)`` if the sequence has no containment annotations, so
    "unknown" is never mistaken for "in no container".
    """
    if not annotation.has_containment:
        return None, None
    column = {container_id: c for c, container_id in enumerate(annotation.container_ids)}
    t, n = annotation.num_frames, len(annotation.object_ids)
    positions = np.empty((t, len(column), 2), dtype=np.float64)
    index = np.full((t, n), NO_CONTAINER, dtype=np.int64)
    for i, frame in enumerate(annotation.frames):
        for container in frame.containers:
            positions[i, column[container.container_id]] = container.position_image
        for j, object_id in enumerate(annotation.object_ids):
            held_by = frame.object_state(object_id).container_id
            if held_by is not None:
                index[i, j] = column[held_by]
    return positions, index


def align_with_mapping(
    estimate: SequenceEstimate,
    annotation: SequenceAnnotation,
    track_to_object: Mapping[int, str],
) -> AlignedSequence:
    """Align predictions to GT using a fixed track-id -> object-id mapping.

    Suitable when identities are established once (e.g. from the first frames)
    and must then be maintained. Per-frame association (Hungarian matching,
    re-identification) is a separate, not-yet-implemented strategy.
    """
    if estimate.sequence_id != annotation.sequence_id:
        raise ValueError("estimate and annotation refer to different sequences")
    object_ids, gt_positions, gt_occlusion = ground_truth_arrays(annotation)
    column = {object_id: j for j, object_id in enumerate(object_ids)}
    unknown = set(track_to_object.values()) - set(column)
    if unknown:
        raise ValueError(f"mapping refers to unknown object ids: {sorted(unknown)}")
    if len(set(track_to_object.values())) != len(track_to_object):
        raise ValueError("mapping assigns several tracks to the same object")

    container_positions, container_index = containment_arrays(annotation)
    t, n = gt_occlusion.shape
    pred_positions = np.full((t, n, 2), np.nan)
    pred_valid = np.zeros((t, n), dtype=bool)
    pred_track_ids = np.full((t, n), NO_TRACK, dtype=np.int64)
    pred_confidence = np.full((t, n), np.nan)
    seen_frames: set[int] = set()
    for frame in estimate.frames:
        if not 0 <= frame.frame_index < t:
            raise ValueError(f"estimate frame_index {frame.frame_index} out of range")
        if frame.frame_index in seen_frames:
            raise ValueError(f"estimate contains frame_index {frame.frame_index} twice")
        seen_frames.add(frame.frame_index)
        for obj in frame.objects:
            if obj.track_id not in track_to_object:
                continue
            j = column[track_to_object[obj.track_id]]
            pred_positions[frame.frame_index, j] = obj.position
            pred_valid[frame.frame_index, j] = True
            pred_track_ids[frame.frame_index, j] = obj.track_id
            pred_confidence[frame.frame_index, j] = obj.confidence

    return AlignedSequence(
        sequence_id=annotation.sequence_id,
        image_width=annotation.image_width,
        image_height=annotation.image_height,
        gt_positions=gt_positions,
        gt_occlusion=gt_occlusion,
        pred_positions=pred_positions,
        pred_valid=pred_valid,
        pred_track_ids=pred_track_ids,
        pred_confidence=pred_confidence,
        gt_container_positions=container_positions,
        gt_container_index=container_index,
    )


class Evaluator:
    """Feeds aligned sequences to a set of metrics and collects their results."""

    def __init__(self, metrics: Sequence[Metric]) -> None:
        names = [m.name for m in metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate metric names: {names}")
        self.metrics = list(metrics)

    def reset(self) -> None:
        for metric in self.metrics:
            metric.reset()

    def update(self, sequence: AlignedSequence) -> None:
        for metric in self.metrics:
            metric.update(sequence)

    def compute(self) -> dict[str, MetricResult]:
        return {m.name: m.compute() for m in self.metrics}


def default_metrics(missing_penalty: float | None = None) -> list[Metric]:
    """The project's standard metric set.

    Position error (the primary metric) in both units for every occlusion
    subset, container choice derived from position, and identity switches.
    ``missing_penalty`` is passed to every :class:`PositionError` (``None`` = no
    penalty; see that class). It does not affect container choice.
    """
    metrics: list[Metric] = [
        PositionError(subset, unit, missing_penalty) for unit in UNITS for subset in SUBSETS
    ]
    metrics.extend(ContainerChoice(scope) for scope in CONTAINER_SCOPES)
    metrics.append(IdentitySwitches())
    return metrics


def format_results(results: Mapping[str, MetricResult]) -> str:
    """Human-readable report; coverage is always shown when a metric has it."""
    lines = []
    for name, result in results.items():
        line = f"{name:<40} {result.value:>10.4f}  n={result.count}"
        if result.coverage is not None:
            coverage = "n/a" if math.isnan(result.coverage) else f"{result.coverage:.1%}"
            line += f"  coverage={coverage}"
        penalty = result.details.get("missing_penalty")
        if penalty is not None:
            line += f"  missing_penalty={penalty}"
        chance = result.details.get("chance_level")
        if chance is not None and not math.isnan(chance):
            line += f"  chance={chance:.3f}"
        lines.append(line)
    return "\n".join(lines)
