"""Object tracker: links per-frame segments into persistent tracks.

Input is the list of visible :class:`Segment` objects per frame, nothing else.
The tracker reports what it can infer from what is *visible*; where a hidden
object is believed to be is decided in ``state_estimation``.

Segments are matched to tracks by predicted position (constant velocity),
colour and size. Two kinds of misleading segments are handled explicitly:

* **Merged:** several same-coloured tracks fall into one segment (cups crossing).
  Its centroid belongs to none of them, so each coasts on its own velocity.
* **Wrong size:** a segment much smaller or larger than the track (partly
  covered, or cut in the wrong place) has a biased centroid; the track coasts.

Coasting is limited to ``max_coast_frames``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import cv2
import numpy as np

from object_permanence.memory import ObjectMemory
from object_permanence.perception.segmentation import Segment
from object_permanence.tracking.assignment import assign

Point = tuple[float, float]


@dataclass(frozen=True)
class TrackerConfig:
    """Distances are fractions of the image diagonal. Colour distances are CIELAB
    units with lightness scaled by ``lightness_weight``: shadow (e.g. under a
    half-lifted cup) darkens an object a lot but hardly changes its hue."""

    max_jump: float = 0.06
    max_color_distance: float = 12.0
    lightness_weight: float = 0.25
    size_weight: float = 0.3
    min_size_ratio: float = 0.65
    max_size_ratio: float = 1.4
    min_merge_partner: float = 0.15
    merge_growth: float = 1.15
    max_coast_frames: int = 12
    velocity_smoothing: float = 0.5
    confirm_frames: int = 3

    def __post_init__(self) -> None:
        if not (self.max_jump > 0 and self.max_color_distance > 0 and self.size_weight >= 0):
            raise ValueError("gates must be positive and size_weight non-negative")
        if not 0 <= self.lightness_weight <= 1:
            raise ValueError("lightness_weight must be in [0, 1]")
        if not 0 < self.min_size_ratio <= 1 <= self.max_size_ratio:
            raise ValueError("need 0 < min_size_ratio <= 1 <= max_size_ratio")
        if not (0 < self.min_merge_partner < 1 <= self.merge_growth):
            raise ValueError("need 0 < min_merge_partner < 1 <= merge_growth")
        if not 0 < self.velocity_smoothing <= 1:
            raise ValueError("velocity_smoothing must be in (0, 1]")
        if self.max_coast_frames < 0 or self.confirm_frames < 1:
            raise ValueError("max_coast_frames must be >= 0 and confirm_frames >= 1")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> TrackerConfig:
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown tracker parameters: {sorted(unknown)}")
        return cls(**values)


@dataclass(frozen=True, eq=False)
class TrackState:
    """One track after processing a frame.

    Attributes:
        track_id: Model-internal identity.
        position: Estimated centre, normalized image coordinates.
        velocity: Smoothed motion per frame, normalized image coordinates.
        observed: Whether a segment was associated in this frame.
        segment: That segment (shared by several tracks while merged), or None.
    """

    track_id: int
    position: Point
    velocity: Point
    observed: bool
    segment: Segment | None


@dataclass
class _Motion:
    """Mutable per-track details that ObjectMemory does not hold."""

    velocity: np.ndarray
    area: float
    coasted: int = 0
    hits: int = 1
    segment: Segment | None = None


class ObjectTracker:
    """Tracks the segments of one sequence. Create a new instance per sequence.

    Args:
        config: See :class:`TrackerConfig`.

    The designated target (see :meth:`start`) is treated specially in one way:
    once lost, it may be re-found *anywhere* by colour, because a hidden object
    can be carried away. All other tracks are only matched near where expected.
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.memory = ObjectMemory()
        self.target_id: int | None = None
        self._motion: dict[int, _Motion] = {}
        self._frame: int | None = None
        self._scale = np.ones(2)
        self._appearance: dict[int, np.ndarray] = {}  # per segment_id, current frame

    def start(self, segments: Sequence[Segment], target: Segment | None, frame_index: int) -> None:
        """Create one track per segment of the first frame; ``target`` is one of them."""
        if self._frame is not None:
            raise RuntimeError("tracker already started")
        self._frame = frame_index
        self._prepare(segments)
        for segment in segments:
            track_id = self._create(segment, frame_index)
            self._motion[track_id].hits = self.config.confirm_frames
            if segment is target:
                self.target_id = track_id
        if target is not None and self.target_id is None:
            raise ValueError("target is not one of the segments")

    def step(self, segments: Sequence[Segment], frame_index: int) -> None:
        """Process the next frame."""
        if self._frame is None:
            raise RuntimeError("call start() first")
        if frame_index <= self._frame:
            raise ValueError("frames must be processed in increasing order")
        self._frame = frame_index
        self._prepare(segments)

        ids = list(self.memory.track_ids)
        predicted = {i: np.array(self.memory.get(i).position) + self._motion[i].velocity for i in ids}
        cost = np.array([[self._cost(i, predicted[i], s) for s in segments] for i in ids])
        pairs = assign(cost.reshape(len(ids), len(segments)))
        matched = {ids[row]: segments[column] for row, column in pairs}
        claimed = {id(s) for s in matched.values()}
        free = [s for s in segments if id(s) not in claimed]
        self._refind_target(matched, free)

        ids = [i for i in ids if i in self.memory]
        merged = self._find_merged(ids, matched, free, predicted)
        for i in ids:
            if i in merged:
                self._coast(i, merged[i], predicted[i], frame_index)
            elif i in matched:
                self._observe(i, matched[i], predicted[i], frame_index)
            else:
                self._lose(i, frame_index)
        for segment in free:
            self._create(segment, frame_index)

    def tracks(self) -> dict[int, TrackState]:
        """Current state of every confirmed track."""
        states = {}
        for slot in self.memory:
            motion = self._motion[slot.track_id]
            if motion.hits >= self.config.confirm_frames:
                states[slot.track_id] = TrackState(
                    slot.track_id,
                    slot.position,
                    (float(motion.velocity[0]), float(motion.velocity[1])),
                    slot.is_observed,
                    motion.segment,
                )
        return states

    # -- association --------------------------------------------------- #
    def _prepare(self, segments: Sequence[Segment]) -> None:
        """Per-frame quantities: segment colours, and the factor from normalized
        offsets to fractions of the image diagonal."""
        self._appearance = {s.segment_id: self._weighted_lab(s) for s in segments}
        if segments:
            h, w = segments[0].mask.shape
            self._scale = np.array([w, h]) / math.hypot(w, h)

    def _distance(self, a: np.ndarray | Point, b: np.ndarray | Point) -> float:
        return float(np.linalg.norm((np.asarray(a) - np.asarray(b)) * self._scale))

    def _weighted_lab(self, segment: Segment) -> np.ndarray:
        if segment.features is None:
            raise ValueError("tracking needs segments with colour; pass frame= when building them")
        rgb = np.asarray(segment.features, dtype=np.float32).reshape(1, 1, 3)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0]
        return lab * np.array([self.config.lightness_weight, 1.0, 1.0])

    def _color_distance(self, track_id: int, segment: Segment) -> float:
        embedding = self.memory.get(track_id).embedding
        return float(np.linalg.norm(embedding - self._appearance[segment.segment_id]))

    def _cost(self, track_id: int, predicted: np.ndarray, segment: Segment) -> float:
        cfg = self.config
        distance = self._distance(predicted, segment.centroid) / cfg.max_jump
        color = self._color_distance(track_id, segment) / cfg.max_color_distance
        if distance > 1 or color > 1:
            return math.inf
        size = abs(math.log(segment.area / self._motion[track_id].area))
        return distance + color + cfg.size_weight * size

    def _refind_target(self, matched: dict[int, Segment], free: list[Segment]) -> None:
        target = self.target_id
        if target is None or target in matched or self.memory.get(target).is_observed:
            return
        # Also consider tracks born after the target was lost: one of them may be the
        # target itself, if it was not recognised when it first reappeared.
        lost_at = self.memory.get(target).last_observed_frame
        newer = {i: s for i, s in matched.items() if self.memory.get(i).created_frame > lost_at}
        similar = [
            (distance, segment.segment_id, owner, segment)
            for owner, segment in [*((None, s) for s in free), *newer.items()]
            if (distance := self._color_distance(target, segment)) <= self.config.max_color_distance
        ]
        if not similar:
            return
        _, _, owner, segment = min(similar, key=lambda item: item[:2])
        if owner is not None:
            del matched[owner]
            self._forget(owner)
        matched[target] = segment
        free[:] = [s for s in free if s is not segment]

    def _find_merged(
        self,
        ids: list[int],
        matched: dict[int, Segment],
        free: list[Segment],
        predicted: dict[int, np.ndarray],
    ) -> dict[int, Segment]:
        """Tracks that must coast because their segment is shared: {track: segment}.

        A track without a segment, predicted to be inside a same-coloured one, is
        taken to be merged into it. That segment may belong to another track, or to
        none, if its centroid is far from all of them; it is then removed from
        ``free`` so that the blob does not become a new track.
        """
        cfg = self.config
        merged: dict[int, Segment] = {}
        owner_of = {id(segment): owner for owner, segment in matched.items()}
        for lost in ids:
            motion = self._motion[lost]
            if lost in matched or lost == self.target_id or motion.hits < cfg.confirm_frames:
                continue
            if motion.coasted >= cfg.max_coast_frames:
                continue
            point = (float(predicted[lost][0]), float(predicted[lost][1]))
            for segment in [*matched.values(), *free]:
                if (
                    not segment.contains(point)
                    or self._color_distance(lost, segment) > cfg.max_color_distance
                    # A tiny track (e.g. a shadow speck) inside a cup is no merge.
                    or motion.area < cfg.min_merge_partner * segment.area
                ):
                    continue
                merged[lost] = segment
                owner = owner_of.get(id(segment))
                # The owner's own centroid stays valid unless the segment grew.
                if (
                    owner is not None
                    and segment.area > cfg.merge_growth * self._motion[owner].area
                    and self._motion[owner].coasted < cfg.max_coast_frames
                ):
                    merged[owner] = segment
                break
        shared = {id(segment) for segment in merged.values()}
        free[:] = [s for s in free if id(s) not in shared]
        return merged

    # -- updates ------------------------------------------------------- #
    def _create(self, segment: Segment, frame_index: int) -> int:
        track_id = self.memory.create(frame_index, segment.centroid, embedding=self._appearance[segment.segment_id])
        self._motion[track_id] = _Motion(np.zeros(2), segment.area, segment=segment)
        return track_id

    def _coast(self, i: int, segment: Segment, predicted: np.ndarray, frame_index: int) -> None:
        self._motion[i].coasted += 1
        self._motion[i].segment = segment
        self.memory.observe(i, frame_index, (float(predicted[0]), float(predicted[1])))

    def _observe(self, i: int, segment: Segment, predicted: np.ndarray, frame_index: int) -> None:
        cfg, motion, slot = self.config, self._motion[i], self.memory.get(i)
        motion.hits += 1
        ratio = segment.area / motion.area
        refound = not slot.is_observed
        if not refound and not cfg.min_size_ratio <= ratio <= cfg.max_size_ratio:
            if motion.coasted < cfg.max_coast_frames:
                self._coast(i, segment, predicted, frame_index)
                return
            motion.area = segment.area  # it really did change size
        if refound:
            motion.velocity = np.zeros(2)
        elif motion.coasted == 0:
            step = np.array(segment.centroid) - np.array(slot.position)
            motion.velocity += cfg.velocity_smoothing * (step - motion.velocity)
        if cfg.min_size_ratio <= ratio <= cfg.max_size_ratio:
            motion.area += 0.5 * (segment.area - motion.area)
        motion.coasted = 0
        motion.segment = segment
        self.memory.observe(i, frame_index, segment.centroid)

    def _lose(self, i: int, frame_index: int) -> None:
        motion = self._motion[i]
        if motion.hits < self.config.confirm_frames:  # a speck that did not last
            self._forget(i)
            return
        motion.velocity = np.zeros(2)
        motion.segment = None
        self.memory.mark_unobserved(i, frame_index)

    def _forget(self, i: int) -> None:
        self.memory.remove(i)
        del self._motion[i]

