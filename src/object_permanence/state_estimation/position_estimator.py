"""Hand-written baselines for where the target is while it cannot be seen.

All share the same tracker and the same way of re-finding the target, so they
differ only in their assumption about hidden objects:

* :class:`LastSeen`: the object stays where it was last seen.
* :class:`FollowOccluder`: the object moves with whatever covered it.
* :class:`KeepRolling`: the object keeps the velocity it had before it was covered.

Nothing here is learned. These are reference points that a learned memory has
to beat. Confidence values are constants, not calibrated probabilities.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from object_permanence.data.query import TargetQuery
from object_permanence.perception.segmentation import Segment, select_segment_at
from object_permanence.state_estimation.estimates import (
    FrameEstimate,
    ObjectEstimate,
    SequenceEstimate,
)
from object_permanence.tracking import ObjectTracker, TrackerConfig, TrackState

Point = tuple[float, float]
TARGET_TRACK_ID = 0
"""Track id under which the target is reported in the estimate."""


class HiddenPositionRule(ABC):
    """Belief about the target's position while it is hidden (stateful, per sequence)."""

    @abstractmethod
    def seen(self, target: TrackState) -> None:
        """The target is visible in this frame: forget any assumption about where it hid."""

    @abstractmethod
    def hidden(self, last_seen: Point, others: Mapping[int, TrackState]) -> Point:
        """Position for this frame, given where it was last seen and the other tracks."""


class LastSeen(HiddenPositionRule):
    """The object has not moved since it was last seen."""

    def seen(self, target: TrackState) -> None:
        pass

    def hidden(self, last_seen: Point, others: Mapping[int, TrackState]) -> Point:
        return last_seen


class FollowOccluder(HiddenPositionRule):
    """The object moves with the track that covered it.

    The first track whose visible region covers the last-seen point becomes the
    occluder and stays it until the object is seen again, whatever passes in
    front later. While the occluder is still arriving (e.g. a cup being lowered),
    the object is assumed to stay put. Once the occluder has come to rest, the
    offset between the two is fixed and the object moves along with it. An
    occluder that never rests (something passing by) is therefore not followed.

    Args:
        rest_speed: Below this speed (image diagonals per frame) an occluder is at rest.
        margin: How far outside the occluder's visible region (image diagonals)
            the last-seen point may be, to tolerate imperfect segment outlines.
    """

    def __init__(self, rest_speed: float = 0.0015, margin: float = 0.015) -> None:
        self.rest_speed = rest_speed
        self.margin = margin
        self.occluder_id: int | None = None
        self._offset: np.ndarray | None = None

    def seen(self, target: TrackState) -> None:
        self.occluder_id = None
        self._offset = None

    def hidden(self, last_seen: Point, others: Mapping[int, TrackState]) -> Point:
        if self.occluder_id is None:
            self.occluder_id = self._find_occluder(last_seen, others)
        occluder = others.get(self.occluder_id) if self.occluder_id is not None else None
        if occluder is None:
            return last_seen
        if self._offset is None:
            if occluder.segment is None or self._speed(occluder) > self.rest_speed:
                return last_seen
            self._offset = np.array(last_seen) - np.array(occluder.position)
        position = np.array(occluder.position) + self._offset
        return float(position[0]), float(position[1])

    def _find_occluder(self, point: Point, others: Mapping[int, TrackState]) -> int | None:
        candidates = [
            (_distance_to_mask(track.segment, point), track_id)
            for track_id, track in others.items()
            if track.segment is not None
        ]
        distance, track_id = min(candidates, default=(math.inf, None))
        return track_id if distance <= self.margin else None

    @staticmethod
    def _speed(track: TrackState) -> float:
        assert track.segment is not None
        h, w = track.segment.mask.shape
        return math.hypot(track.velocity[0] * w, track.velocity[1] * h) / math.hypot(w, h)


class KeepRolling(HiddenPositionRule):
    """The object keeps moving in a straight line at the speed it had when last in full view.

    The velocity is the slope of a line through the recent positions. Frames where
    the object's visible area suddenly drops are left out: it is being covered, and the
    error of its position there would be multiplied by the time spent hidden. The
    estimate stops at the image border. Image velocity is used as is, so perspective (an
    object slowing down in the image as it moves away) is not modelled.

    Args:
        window: Number of full-view frames the velocity is measured over.
        min_visible: A frame counts as full view if the visible area is at least this
            fraction of the median over the current window.
        min_speed: Below this speed (image diagonals per frame) the object is at rest,
            so that measurement noise does not make it drift.
    """

    def __init__(self, window: int = 10, min_visible: float = 0.9, min_speed: float = 0.001) -> None:
        if window < 2 or not 0 < min_visible <= 1 or min_speed < 0:
            raise ValueError("need window >= 2, 0 < min_visible <= 1 and min_speed >= 0")
        self.min_visible = min_visible
        self.min_speed = min_speed
        self._history: deque[tuple[int, Point, float]] = deque(maxlen=window)  # frame, position, area
        self._frame = 0
        self._hidden_for = 0
        self._reappeared = False
        self._image_size: tuple[int, int] | None = None  # height, width

    def seen(self, target: TrackState) -> None:
        self._frame += 1
        self._reappeared |= self._hidden_for > 0
        self._hidden_for = 0
        if target.segment is None:
            return
        self._image_size = target.segment.mask.shape
        area = target.segment.area
        if not self._history or area >= self.min_visible * np.median([a for _, _, a in self._history]):
            if self._reappeared:  # in full view again, maybe on another course: measure anew
                self._history.clear()
                self._reappeared = False
            self._history.append((self._frame, target.position, area))

    def hidden(self, last_seen: Point, others: Mapping[int, TrackState]) -> Point:
        self._frame += 1
        self._hidden_for += 1
        x, y = np.clip(np.array(last_seen) + self._hidden_for * self._velocity(), 0.0, 1.0)
        return float(x), float(y)

    def _velocity(self) -> np.ndarray:
        """Normalized image coordinates per frame; zero if at rest or unknown."""
        if len(self._history) < 2 or self._image_size is None:
            return np.zeros(2)
        t = np.array([frame for frame, _, _ in self._history], dtype=float)
        positions = np.array([position for _, position, _ in self._history])
        t -= t.mean()
        velocity = t @ positions / (t @ t)
        h, w = self._image_size
        speed = math.hypot(velocity[0] * w, velocity[1] * h) / math.hypot(w, h)
        return velocity if speed >= self.min_speed else np.zeros(2)


def _distance_to_mask(segment: Segment, point: Point) -> float:
    """Distance from a normalized point to the segment's nearest pixel, in image diagonals."""
    if segment.contains(point):
        return 0.0
    h, w = segment.mask.shape
    rows, cols = np.nonzero(segment.mask)
    return float(np.hypot(cols + 0.5 - point[0] * w, rows + 0.5 - point[1] * h).min() / math.hypot(w, h))


def estimate_sequence(
    sequence_id: str,
    segments_per_frame: Iterable[Sequence[Segment]],
    query: TargetQuery,
    rule: HiddenPositionRule,
    tracker_config: TrackerConfig | None = None,
    max_query_distance: float = 0.05,
) -> SequenceEstimate:
    """Track the queried object through one sequence, frame by frame.

    Uses only past and current frames. Always reports a position, so coverage is
    100% by construction. If no segment is found at the query point, the query
    position itself is reported throughout.
    """
    tracker = ObjectTracker(tracker_config)
    position = query.position
    frames = []
    for t, segments in enumerate(segments_per_frame):
        segments = list(segments)
        if t == 0:
            target = select_segment_at(segments, query.position, max_query_distance)
            tracker.start(segments, target, t)
        else:
            tracker.step(segments, t)
        tracks = tracker.tracks()
        target_track = tracks.pop(tracker.target_id) if tracker.target_id is not None else None
        visible = target_track is not None and target_track.observed
        if target_track is not None:
            if visible:
                rule.seen(target_track)
                position = target_track.position
            else:
                position = rule.hidden(target_track.position, tracks)
        estimate = ObjectEstimate(
            TARGET_TRACK_ID, position, 1.0 if visible else 0.0, 1.0 if visible else 0.5
        )
        frames.append(FrameEstimate(t, (estimate,)))
    return SequenceEstimate(sequence_id, tuple(frames))
