"""Evaluation metrics over predictions aligned to ground-truth objects.

Metrics consume an :class:`AlignedSequence`: arrays of shape (T, N) / (T, N, 2)
where column ``n`` is ground-truth object ``n`` and holds whichever prediction
was associated with it in each frame. How predictions are associated with
ground truth is decided by the evaluator, not by the metrics.

Metrics follow an accumulate-then-compute pattern so they can aggregate over
many sequences: ``reset()``, ``update(seq)`` per sequence, then ``compute()``.

Position-error definitions (used everywhere in the project):

* Distances are computed in **pixels**: the normalized offsets are scaled by
  image width and height *before* taking the Euclidean norm, so x and y errors
  have the same physical meaning on non-square images.
* The **diagonal-normalized** error is the pixel error divided by the image
  diagonal ``sqrt(W² + H²)``. It is resolution-independent and in [0, 1] for
  in-image points.
* **Coverage** = predicted entries / expected entries in the evaluated subset.
  Every position-error result carries it. Missing predictions are never
  dropped silently: by default they are excluded from the mean and reported
  through coverage; optionally a configurable penalty (in diagonal units) is
  charged for each one.

Implemented: position error (pixel / diagonal, per occlusion subset), identity
switches. Planned (not yet implemented): tracking accuracy, re-identification
accuracy, confidence calibration, generalization breakdowns.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import numpy as np

from object_permanence.data.annotations import OcclusionStatus

NO_TRACK = -1
"""Value in ``pred_track_ids`` meaning "no prediction associated"."""

OCCLUSION_CODES: dict[OcclusionStatus, int] = {
    OcclusionStatus.VISIBLE: 0,
    OcclusionStatus.PARTIALLY_OCCLUDED: 1,
    OcclusionStatus.FULLY_OCCLUDED: 2,
    OcclusionStatus.OUT_OF_FRAME: 3,
}
"""Integer encoding of :class:`OcclusionStatus` used in ``gt_occlusion`` arrays."""

Subset = Literal[
    "all", "visible", "partially_occluded", "fully_occluded", "out_of_frame", "hidden"
]
"""Frame subsets by ground-truth occlusion status.

``visible``, ``partially_occluded``, ``fully_occluded`` and ``out_of_frame``
match :class:`OcclusionStatus` exactly. ``hidden`` = no visible pixels
(``fully_occluded`` + ``out_of_frame``), the core object-permanence case.
"""
SUBSETS: tuple[str, ...] = get_args(Subset)

Unit = Literal["pixel", "diagonal"]
UNITS: tuple[str, ...] = get_args(Unit)


@dataclass(frozen=True)
class AlignedSequence:
    """Predictions aligned to ground-truth objects for one sequence.

    Shapes: T frames, N ground-truth objects. Positions are normalized image
    coordinates (see ``docs/dataset_format.md``).

    Attributes:
        image_width, image_height: Image size in pixels (for pixel distances).
        gt_positions: (T, N, 2) ground-truth positions.
        gt_occlusion: (T, N) integer occlusion codes (:data:`OCCLUSION_CODES`).
        pred_positions: (T, N, 2) predicted positions (NaN where none).
        pred_valid: (T, N) bool, whether a prediction is associated.
        pred_track_ids: (T, N) int, associated track id or ``NO_TRACK``.
        pred_confidence: (T, N) float in [0, 1] (NaN where none).
    """

    sequence_id: str
    image_width: int
    image_height: int
    gt_positions: np.ndarray
    gt_occlusion: np.ndarray
    pred_positions: np.ndarray
    pred_valid: np.ndarray
    pred_track_ids: np.ndarray
    pred_confidence: np.ndarray

    def __post_init__(self) -> None:
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image size must be positive")
        if self.gt_occlusion.ndim != 2:
            raise ValueError("gt_occlusion must have shape (T, N)")
        t, n = self.gt_occlusion.shape
        expected = {
            "gt_positions": (t, n, 2),
            "pred_positions": (t, n, 2),
            "pred_valid": (t, n),
            "pred_track_ids": (t, n),
            "pred_confidence": (t, n),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"{name} has shape {actual}, expected {shape}")
        if not np.isin(self.gt_occlusion, list(OCCLUSION_CODES.values())).all():
            raise ValueError("gt_occlusion contains unknown occlusion codes")
        if self.pred_valid.dtype != bool:
            raise ValueError("pred_valid must be a boolean array")
        if not np.isfinite(self.pred_positions[self.pred_valid]).all():
            raise ValueError("pred_positions must be finite where pred_valid is True")

    @property
    def num_frames(self) -> int:
        return int(self.gt_occlusion.shape[0])

    @property
    def num_objects(self) -> int:
        return int(self.gt_occlusion.shape[1])

    @property
    def image_diagonal(self) -> float:
        return math.hypot(self.image_width, self.image_height)

    @property
    def gt_visible(self) -> np.ndarray:
        """(T, N) bool: at least part of the object is visible."""
        return np.isin(
            self.gt_occlusion,
            [OCCLUSION_CODES[s] for s in OcclusionStatus if s.is_visible],
        )

    def subset_mask(self, subset: Subset) -> np.ndarray:
        """(T, N) bool mask of ground-truth entries belonging to ``subset``."""
        if subset == "all":
            return np.ones(self.gt_occlusion.shape, dtype=bool)
        if subset == "hidden":
            return ~self.gt_visible
        if subset not in SUBSETS:
            raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}")
        return self.gt_occlusion == OCCLUSION_CODES[OcclusionStatus(subset)]

    def pixel_errors(self) -> np.ndarray:
        """(T, N) Euclidean error in pixels; NaN where there is no prediction."""
        scale = np.array([self.image_width, self.image_height], dtype=np.float64)
        diff_px = (self.pred_positions - self.gt_positions) * scale
        errors = np.hypot(diff_px[..., 0], diff_px[..., 1])
        return np.where(self.pred_valid, errors, np.nan)

    def diagonal_errors(self) -> np.ndarray:
        """(T, N) pixel error divided by the image diagonal; NaN where missing."""
        return self.pixel_errors() / self.image_diagonal


@dataclass(frozen=True)
class MetricResult:
    """Outcome of a metric. ``value`` is NaN when there was nothing to measure.

    ``coverage`` is set by every metric whose value depends on which
    predictions exist (always for position error); ``None`` otherwise.
    """

    name: str
    value: float
    count: int
    coverage: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


class Metric(ABC):
    """Base class for accumulating metrics."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def update(self, sequence: AlignedSequence) -> None: ...

    @abstractmethod
    def compute(self) -> MetricResult: ...


class PositionError(Metric):
    """Mean position error over one occlusion subset, in pixels or diagonals.

    Args:
        subset: Ground-truth frames to evaluate (see :data:`Subset`).
        unit: ``"pixel"`` or ``"diagonal"`` (pixel error / image diagonal).
        missing_penalty: ``None`` (default): missing predictions are excluded
            from the mean and reported via coverage. A float ``p >= 0``: each
            missing prediction counts as an error of ``p`` image diagonals
            (``p * diagonal`` pixels in pixel units). No default value is
            assumed; choose and report it explicitly.

    The result always has ``coverage`` and ``details`` with ``num_expected``,
    ``num_predicted``, ``num_missing``, ``mean_predicted_only``,
    ``missing_penalty`` and ``unit``.
    """

    def __init__(
        self,
        subset: Subset = "all",
        unit: Unit = "diagonal",
        missing_penalty: float | None = None,
    ) -> None:
        if subset not in SUBSETS:
            raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}")
        if unit not in UNITS:
            raise ValueError(f"Unknown unit {unit!r}; expected one of {UNITS}")
        if missing_penalty is not None and not (
            math.isfinite(missing_penalty) and missing_penalty >= 0
        ):
            raise ValueError("missing_penalty must be None or a finite value >= 0")
        self.subset: Subset = subset
        self.unit: Unit = unit
        self.missing_penalty = missing_penalty
        self.reset()

    @property
    def name(self) -> str:
        return f"position_error_{self.unit}/{self.subset}"

    def reset(self) -> None:
        self._sum_predicted = 0.0
        self._sum_penalty = 0.0
        self._num_predicted = 0
        self._num_expected = 0

    def update(self, sequence: AlignedSequence) -> None:
        in_subset = sequence.subset_mask(self.subset)
        predicted = in_subset & sequence.pred_valid
        num_missing = int(in_subset.sum() - predicted.sum())
        errors = sequence.pixel_errors() if self.unit == "pixel" else sequence.diagonal_errors()

        self._sum_predicted += float(errors[predicted].sum())
        self._num_predicted += int(predicted.sum())
        self._num_expected += int(in_subset.sum())
        if self.missing_penalty is not None:
            scale = sequence.image_diagonal if self.unit == "pixel" else 1.0
            self._sum_penalty += self.missing_penalty * scale * num_missing

    def compute(self) -> MetricResult:
        nan = float("nan")
        mean_predicted = (
            self._sum_predicted / self._num_predicted if self._num_predicted else nan
        )
        coverage = self._num_predicted / self._num_expected if self._num_expected else nan
        if self.missing_penalty is None:
            value, count = mean_predicted, self._num_predicted
        else:
            value = (
                (self._sum_predicted + self._sum_penalty) / self._num_expected
                if self._num_expected
                else nan
            )
            count = self._num_expected
        return MetricResult(
            name=self.name,
            value=value,
            count=count,
            coverage=coverage,
            details={
                "unit": self.unit,
                "subset": self.subset,
                "num_expected": self._num_expected,
                "num_predicted": self._num_predicted,
                "num_missing": self._num_expected - self._num_predicted,
                "mean_predicted_only": mean_predicted,
                "missing_penalty": self.missing_penalty,
            },
        )


class IdentitySwitches(Metric):
    """Number of times the track associated with a GT object changes.

    Frames without an associated track are skipped, so losing and later
    recovering the *same* track id is not a switch; recovering a different
    one is.

    Because skipped frames cannot produce switches, a model that predicts
    rarely (or never) gets few switches for free. The result therefore carries
    ``coverage``: the fraction of ground-truth (frame, object) entries that had
    an associated track. Zero switches at low coverage is not a good result.
    """

    name = "identity_switches"  # type: ignore[assignment]

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._switches = 0
        self._objects = 0
        self._num_expected = 0
        self._num_tracked = 0

    def update(self, sequence: AlignedSequence) -> None:
        for n in range(sequence.num_objects):
            ids = sequence.pred_track_ids[:, n]
            ids = ids[ids != NO_TRACK]
            self._switches += int(np.count_nonzero(ids[1:] != ids[:-1]))
        self._objects += sequence.num_objects
        self._num_expected += sequence.pred_track_ids.size
        self._num_tracked += int(np.count_nonzero(sequence.pred_track_ids != NO_TRACK))

    def compute(self) -> MetricResult:
        coverage = self._num_tracked / self._num_expected if self._num_expected else float("nan")
        return MetricResult(
            self.name,
            float(self._switches),
            self._objects,
            coverage=coverage,
            details={"num_expected": self._num_expected, "num_tracked": self._num_tracked},
        )
