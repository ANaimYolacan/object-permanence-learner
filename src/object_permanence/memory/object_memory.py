"""Explicit object memory: one slot per tracked object, kept across occlusion.

The structure is architecture-agnostic. ``embedding`` can be any appearance
descriptor (NumPy array, torch tensor, ...); the memory never inspects it.

Key invariant for object permanence: a slot is **not** removed just because its
object is unobserved. Slots are only removed explicitly, or by :meth:`prune`
when a ``max_unseen_frames`` limit was configured. Track ids are never reused.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

Position = tuple[float, float]


@dataclass(frozen=True)
class MemorySlot:
    """Snapshot of what the system believes about one object.

    Attributes:
        track_id: Model-internal identity (not a ground-truth object id).
        position: Current estimate in normalized image coordinates.
        confidence: Confidence in the current estimate, in [0, 1].
        is_observed: Whether the object was directly observed in the last update.
        created_frame: Frame at which the slot was created.
        last_update_frame: Frame of the most recent update (observed or not).
        last_observed_frame: Frame at which the object was last directly seen.
        embedding: Optional appearance descriptor used for re-identification.
    """

    track_id: int
    position: Position
    confidence: float
    is_observed: bool
    created_frame: int
    last_update_frame: int
    last_observed_frame: int
    embedding: Any = None

    def frames_unobserved(self, frame_index: int) -> int:
        """Number of frames since the object was last directly observed."""
        return frame_index - self.last_observed_frame


def _check_confidence(confidence: float) -> float:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be in [0, 1], got {confidence}")
    return float(confidence)


class ObjectMemory:
    """Container of :class:`MemorySlot` objects keyed by track id.

    Args:
        max_slots: Optional capacity. ``create`` raises when full; eviction
            policy belongs to a memory manager, not to this data structure.
        max_unseen_frames: If set, :meth:`prune` removes slots not observed for
            more than this many frames. ``None`` (default) never forgets.
    """

    def __init__(self, max_slots: int | None = None, max_unseen_frames: int | None = None):
        if max_slots is not None and max_slots <= 0:
            raise ValueError("max_slots must be positive")
        if max_unseen_frames is not None and max_unseen_frames < 0:
            raise ValueError("max_unseen_frames must be non-negative")
        self.max_slots = max_slots
        self.max_unseen_frames = max_unseen_frames
        self._slots: dict[int, MemorySlot] = {}
        self._next_id = 0

    # -- queries ------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self._slots)

    def __contains__(self, track_id: object) -> bool:
        return track_id in self._slots

    def __iter__(self) -> Iterator[MemorySlot]:
        return iter(sorted(self._slots.values(), key=lambda s: s.track_id))

    def get(self, track_id: int) -> MemorySlot:
        try:
            return self._slots[track_id]
        except KeyError:
            raise KeyError(f"Unknown track_id {track_id}") from None

    @property
    def track_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._slots))

    def observed(self) -> list[MemorySlot]:
        return [s for s in self if s.is_observed]

    def unobserved(self) -> list[MemorySlot]:
        return [s for s in self if not s.is_observed]

    # -- updates ------------------------------------------------------- #
    def create(
        self,
        frame_index: int,
        position: Position,
        confidence: float = 1.0,
        embedding: Any = None,
    ) -> int:
        """Create a slot for a newly observed object and return its track id."""
        if self.max_slots is not None and len(self._slots) >= self.max_slots:
            raise RuntimeError(f"ObjectMemory is full ({self.max_slots} slots)")
        track_id = self._next_id
        self._next_id += 1
        self._slots[track_id] = MemorySlot(
            track_id=track_id,
            position=(float(position[0]), float(position[1])),
            confidence=_check_confidence(confidence),
            is_observed=True,
            created_frame=frame_index,
            last_update_frame=frame_index,
            last_observed_frame=frame_index,
            embedding=embedding,
        )
        return track_id

    def observe(
        self,
        track_id: int,
        frame_index: int,
        position: Position,
        confidence: float = 1.0,
        embedding: Any = None,
    ) -> MemorySlot:
        """Record a direct observation. ``embedding=None`` keeps the old one."""
        slot = self._checked_slot(track_id, frame_index)
        updated = replace(
            slot,
            position=(float(position[0]), float(position[1])),
            confidence=_check_confidence(confidence),
            is_observed=True,
            last_update_frame=frame_index,
            last_observed_frame=frame_index,
            embedding=slot.embedding if embedding is None else embedding,
        )
        self._slots[track_id] = updated
        return updated

    def mark_unobserved(
        self,
        track_id: int,
        frame_index: int,
        position: Position | None = None,
        confidence: float | None = None,
    ) -> MemorySlot:
        """Advance a slot whose object was not seen in this frame.

        The identity is kept. A caller may supply an inferred ``position``
        (e.g. following the container believed to hide the object) and a
        reduced ``confidence``; otherwise the previous values are kept.
        """
        slot = self._checked_slot(track_id, frame_index)
        updated = replace(
            slot,
            position=slot.position if position is None else (float(position[0]), float(position[1])),
            confidence=slot.confidence if confidence is None else _check_confidence(confidence),
            is_observed=False,
            last_update_frame=frame_index,
        )
        self._slots[track_id] = updated
        return updated

    def remove(self, track_id: int) -> MemorySlot:
        """Explicitly delete a slot (its id is never reissued)."""
        slot = self.get(track_id)
        del self._slots[track_id]
        return slot

    def prune(self, frame_index: int) -> list[int]:
        """Remove slots unobserved for longer than ``max_unseen_frames``."""
        if self.max_unseen_frames is None:
            return []
        stale = [
            s.track_id
            for s in self._slots.values()
            if s.frames_unobserved(frame_index) > self.max_unseen_frames
        ]
        for track_id in stale:
            del self._slots[track_id]
        return sorted(stale)

    def reset(self) -> None:
        """Clear all slots (e.g. at a sequence boundary). Ids restart at 0."""
        self._slots.clear()
        self._next_id = 0

    def snapshot(self) -> tuple[MemorySlot, ...]:
        """Immutable copy of the current state, ordered by track id."""
        return tuple(self)

    def _checked_slot(self, track_id: int, frame_index: int) -> MemorySlot:
        slot = self.get(track_id)
        if frame_index < slot.last_update_frame:
            raise ValueError(
                f"Track {track_id}: frame {frame_index} is before last update "
                f"{slot.last_update_frame}"
            )
        return slot
