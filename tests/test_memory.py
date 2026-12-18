from __future__ import annotations

import numpy as np
import pytest

from object_permanence.memory import ObjectMemory


def test_identity_survives_occlusion():
    memory = ObjectMemory()
    tid = memory.create(frame_index=0, position=(0.3, 0.6), embedding=np.ones(4))
    for frame in range(1, 50):
        memory.mark_unobserved(tid, frame, position=(0.3 + 0.001 * frame, 0.6), confidence=0.5)
    slot = memory.get(tid)
    assert tid in memory and len(memory) == 1
    assert not slot.is_observed
    assert slot.frames_unobserved(49) == 49
    assert slot.position == pytest.approx((0.349, 0.6))
    np.testing.assert_array_equal(slot.embedding, np.ones(4))
    assert memory.prune(1000) == []  # default: never forget


def test_reobservation_updates_state_and_keeps_embedding():
    memory = ObjectMemory()
    tid = memory.create(0, (0.1, 0.1), embedding="emb")
    memory.mark_unobserved(tid, 1)
    slot = memory.observe(tid, 2, (0.2, 0.2), confidence=0.9)
    assert slot.is_observed and slot.last_observed_frame == 2
    assert slot.embedding == "emb"
    assert slot.created_frame == 0


def test_track_ids_are_never_reused():
    memory = ObjectMemory()
    a = memory.create(0, (0, 0))
    memory.remove(a)
    b = memory.create(1, (0, 0))
    assert b != a


def test_prune_respects_max_unseen_frames():
    memory = ObjectMemory(max_unseen_frames=5)
    keep = memory.create(0, (0, 0))
    drop = memory.create(0, (1, 1))
    memory.observe(keep, 8, (0, 0))
    memory.mark_unobserved(drop, 8)
    assert memory.prune(8) == [drop]
    assert memory.track_ids == (keep,)


def test_capacity_and_validation():
    memory = ObjectMemory(max_slots=1)
    tid = memory.create(0, (0, 0))
    with pytest.raises(RuntimeError):
        memory.create(0, (1, 1))
    with pytest.raises(ValueError):
        memory.observe(tid, 1, (0, 0), confidence=1.5)
    with pytest.raises(KeyError):
        memory.get(42)


def test_updates_cannot_go_back_in_time():
    memory = ObjectMemory()
    tid = memory.create(5, (0, 0))
    with pytest.raises(ValueError, match="before last update"):
        memory.observe(tid, 4, (0, 0))


def test_snapshot_is_immutable_copy():
    memory = ObjectMemory()
    tid = memory.create(0, (0.5, 0.5))
    snap = memory.snapshot()
    memory.observe(tid, 1, (0.9, 0.9))
    assert snap[0].position == (0.5, 0.5)
    assert [s.track_id for s in memory.observed()] == [tid]
    memory.reset()
    assert len(memory) == 0 and memory.create(0, (0, 0)) == 0
