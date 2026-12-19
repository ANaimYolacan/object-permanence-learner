from __future__ import annotations

import dataclasses
import json

import pytest

from object_permanence.data.annotations import (
    AnnotationError,
    EntityInfo,
    ObjectState,
    OcclusionStatus,
    ScreenState,
    SequenceAnnotation,
    load_annotation,
    save_annotation,
)


def _replace_object(annotation: SequenceAnnotation, frame: int, **changes) -> SequenceAnnotation:
    frames = list(annotation.frames)
    f = frames[frame]
    frames[frame] = dataclasses.replace(f, objects=(dataclasses.replace(f.objects[0], **changes),))
    return dataclasses.replace(annotation, frames=tuple(frames))


def test_fixture_is_valid(annotation):
    annotation.validate()
    assert annotation.num_frames == 4
    assert annotation.object_ids == ("ball",)
    assert annotation.container_ids == ("cup_a", "cup_b")


def test_json_round_trip(annotation, tmp_path):
    path = tmp_path / "seq.json"
    save_annotation(annotation, path)
    assert json.loads(path.read_text())["schema_version"] == annotation.schema_version
    assert load_annotation(path) == annotation


def test_occlusion_status_properties():
    assert OcclusionStatus.VISIBLE.is_visible
    assert OcclusionStatus.PARTIALLY_OCCLUDED.is_visible
    assert OcclusionStatus.PARTIALLY_OCCLUDED.is_occluded
    assert not OcclusionStatus.FULLY_OCCLUDED.is_visible
    assert not OcclusionStatus.OUT_OF_FRAME.is_visible
    assert not OcclusionStatus.OUT_OF_FRAME.is_occluded


def test_hidden_object_keeps_ground_truth_position(annotation):
    state = annotation.frames[3].object_state("ball")
    assert not state.is_visible
    assert state.occluder_id == "cup_a"
    assert state.position_image == annotation.frames[3].containers[0].position_image[:1] + (0.6,)


@pytest.mark.parametrize(
    "frame, changes, message",
    [
        (0, {"position_image": (1.5, 0.5)}, r"outside \[0, 1\]"),
        (2, {"occluder_id": None}, "needs an occluder_id"),
        (2, {"occluder_id": "nonexistent"}, "invalid occluder_id"),
        (2, {"occluder_id": "ball"}, "invalid occluder_id"),
        (0, {"occluder_id": "cup_a"}, "occluder_id set"),
        (2, {"visible_fraction": 0.5}, "visible_fraction 0"),
        (0, {"position_world": (float("nan"), 0.0, 0.0)}, "finite"),
    ],
)
def test_validation_rejects_inconsistent_object_state(annotation, frame, changes, message):
    with pytest.raises(AnnotationError, match=message):
        _replace_object(annotation, frame, **changes).validate()


def test_out_of_frame_position_may_leave_image(annotation):
    _replace_object(
        annotation, 0, position_image=(1.4, 0.5), occlusion=OcclusionStatus.OUT_OF_FRAME,
        visible_fraction=0.0,
    ).validate()


def test_validation_rejects_bad_frame_sequence(annotation):
    swapped = dataclasses.replace(annotation, frames=annotation.frames[::-1])
    with pytest.raises(AnnotationError, match="frame_index"):
        swapped.validate()


def test_every_object_must_be_annotated_in_every_frame(annotation):
    frames = list(annotation.frames)
    frames[1] = dataclasses.replace(frames[1], objects=())
    with pytest.raises(AnnotationError, match="object ids"):
        dataclasses.replace(annotation, frames=tuple(frames)).validate()


def test_duplicate_entity_ids_rejected(annotation):
    bad = dataclasses.replace(annotation, containers=annotation.objects + annotation.containers[1:])
    with pytest.raises(AnnotationError, match="unique"):
        bad.validate()


def test_non_unit_quaternion_rejected(annotation):
    frames = list(annotation.frames)
    c = frames[0].containers[0]
    frames[0] = dataclasses.replace(
        frames[0],
        containers=(dataclasses.replace(c, orientation_world=(2.0, 0, 0, 0)),) + frames[0].containers[1:],
    )
    with pytest.raises(AnnotationError, match="unit quaternion"):
        dataclasses.replace(annotation, frames=tuple(frames)).validate()


def test_incompatible_schema_version_rejected(annotation):
    with pytest.raises(AnnotationError, match="schema_version"):
        dataclasses.replace(annotation, schema_version="99.0.0").validate()


@pytest.mark.parametrize(
    "mask_indices, message",
    [
        ({"ball": 1, "ghost": 2}, "unknown entities"),
        ({"ball": 1, "cup_a": 1}, "unique"),
        ({"ball": 0}, "0 is background"),
    ],
)
def test_mask_indices_validation(annotation, mask_indices, message):
    with pytest.raises(AnnotationError, match=message):
        dataclasses.replace(annotation, mask_indices=mask_indices).validate()


def test_v0_1_files_without_masks_still_load(annotation):
    data = annotation.to_dict()
    data["schema_version"] = "0.1.0"
    del data["mask_indices"]
    loaded = SequenceAnnotation.from_dict(data)
    loaded.validate()
    assert not loaded.has_masks


def test_malformed_dict_raises_annotation_error(annotation):
    data = annotation.to_dict()
    del data["frames"][0]["objects"][0]["occlusion"]
    with pytest.raises(AnnotationError, match="Malformed"):
        SequenceAnnotation.from_dict(data)


def test_object_state_is_immutable():
    state = ObjectState("x", (0.5, 0.5), (0, 0, 0), OcclusionStatus.VISIBLE)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.object_id = "y"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# Containment (0.3.0)
# --------------------------------------------------------------------------- #
def _with_ball_container(annotation, frame_index, container_id):
    frames = list(annotation.frames)
    frame = frames[frame_index]
    ball = dataclasses.replace(frame.objects[0], container_id=container_id)
    frames[frame_index] = dataclasses.replace(frame, objects=(ball,))
    return dataclasses.replace(annotation, frames=tuple(frames))


def test_containment_survives_round_trip(annotation):
    loaded = SequenceAnnotation.from_dict(annotation.to_dict())
    assert loaded == annotation and loaded.has_containment
    assert [f.objects[0].container_id for f in loaded.frames] == [None, None, "cup_a", "cup_a"]


def test_container_may_differ_from_visual_occluder(annotation):
    # cup_a blocks the view while the ball sits in cup_b: legal and meaningful.
    _with_ball_container(annotation, 2, "cup_b").validate()


@pytest.mark.parametrize("bad_id", ["ghost", "ball"])
def test_container_id_must_be_a_container(annotation, bad_id):
    with pytest.raises(AnnotationError, match="not a declared container"):
        _with_ball_container(annotation, 2, bad_id).validate()


def test_container_id_requires_has_containment(annotation):
    with pytest.raises(AnnotationError, match="has_containment is false"):
        dataclasses.replace(annotation, has_containment=False).validate()


def test_v0_2_files_load_with_containment_unknown(annotation):
    data = annotation.to_dict()
    data["schema_version"] = "0.2.0"
    del data["has_containment"]
    for frame in data["frames"]:
        del frame["objects"][0]["container_id"]
    loaded = SequenceAnnotation.from_dict(data)
    loaded.validate()
    assert not loaded.has_containment


# --------------------------------------------------------------------------- #
# Screens (0.4.0)
# --------------------------------------------------------------------------- #
def _with_screen(annotation):
    """The fixture with a static screen that hides the ball instead of cup_a."""
    state = ScreenState("screen", (0.3, 0.6), (0.0, -0.1, 0.1), (1.0, 0.0, 0.0, 0.0))
    frames = tuple(
        dataclasses.replace(
            frame,
            screens=(state,),
            objects=tuple(
                dataclasses.replace(o, occluder_id="screen", container_id=None)
                if o.occluder_id
                else o
                for o in frame.objects
            ),
        )
        for frame in annotation.frames
    )
    return dataclasses.replace(
        annotation,
        screens=(EntityInfo("screen", "board"),),
        frames=frames,
        mask_indices={**annotation.mask_indices, "screen": 4},
    )


def test_screen_round_trip_and_is_not_a_container(annotation):
    with_screen = _with_screen(annotation)
    with_screen.validate()
    assert SequenceAnnotation.from_dict(with_screen.to_dict()) == with_screen
    assert with_screen.screen_ids == ("screen",)
    assert "screen" not in with_screen.container_ids
    assert [e.entity_id for e in with_screen.entities] == ["ball", "cup_a", "cup_b", "screen"]


def test_screen_cannot_hold_an_object(annotation):
    with pytest.raises(AnnotationError, match="not a declared container"):
        _with_ball_container(_with_screen(annotation), 2, "screen").validate()


def test_screen_must_be_annotated_in_every_frame(annotation):
    with_screen = _with_screen(annotation)
    frames = (dataclasses.replace(with_screen.frames[0], screens=()), *with_screen.frames[1:])
    with pytest.raises(AnnotationError, match="screen ids"):
        dataclasses.replace(with_screen, frames=frames).validate()


def test_screen_id_must_be_unique_and_pose_valid(annotation):
    with_screen = _with_screen(annotation)
    with pytest.raises(AnnotationError, match="unique"):
        dataclasses.replace(with_screen, screens=(EntityInfo("cup_a", "board"),)).validate()
    bad = dataclasses.replace(with_screen.frames[0].screens[0], orientation_world=(2.0, 0, 0, 0))
    frames = (dataclasses.replace(with_screen.frames[0], screens=(bad,)), *with_screen.frames[1:])
    with pytest.raises(AnnotationError, match="unit quaternion"):
        dataclasses.replace(with_screen, frames=frames).validate()


def test_v0_3_files_load_without_screens(annotation):
    data = annotation.to_dict()
    data["schema_version"] = "0.3.0"
    del data["screens"]
    for frame in data["frames"]:
        del frame["screens"]
    loaded = SequenceAnnotation.from_dict(data)
    loaded.validate()
    assert loaded.screens == () and loaded.frames == annotation.frames
