"""Host-side simulation code: occlusion classification, annotation building,
the PNG writer and Blender job construction. None of these need Blender."""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from object_permanence.data.annotations import OcclusionStatus
from object_permanence.utils.config import load_config
from simulation.blender.backend import BlenderBackend, find_blender
from simulation.blender.png_io import write_gray_png
from simulation.ground_truth import GenerationError, build_annotation, classify_visibility
from simulation.scenarios import ShellGameScenario


@pytest.mark.parametrize(
    "visible, amodal, expected",
    [
        (50, 50, OcclusionStatus.VISIBLE),
        (20, 50, OcclusionStatus.PARTIALLY_OCCLUDED),
        (1, 50, OcclusionStatus.PARTIALLY_OCCLUDED),
        (0, 50, OcclusionStatus.FULLY_OCCLUDED),
        (0, 0, OcclusionStatus.OUT_OF_FRAME),
    ],
)
def test_classify_visibility(visible, amodal, expected):
    assert classify_visibility(visible, amodal) is expected


@pytest.mark.parametrize("visible, amodal", [(51, 50), (-1, 5), (1, 0)])
def test_classify_rejects_inconsistent_counts(visible, amodal):
    with pytest.raises(GenerationError):
        classify_visibility(visible, amodal)


@pytest.fixture
def config():
    return load_config("configs/simulation/default.yaml")


@pytest.fixture
def spec(config):
    return ShellGameScenario(config).sample_spec("seq_test", 7)


def _entities(spec):
    entities = ShellGameScenario.entities(spec)
    for label, e in enumerate(entities, start=1):
        e["label"] = label
    return entities


def _raw(spec, entities, ball_counts):
    """Fake renderer output: ball pixel counts per frame, cups covering it."""
    frames = []
    for visible, amodal, occluder in ball_counts:
        frame = {}
        for e in entities:
            frame[e["id"]] = {
                "world": [0.0, 0.0, 0.05],
                "image": [0.5, 0.5],
                "depth": 1.0,
                "quat": [1.0, 0.0, 0.0, 0.0],
                "visible_px": visible if e["kind"] == "object" else 100,
                "amodal_px": amodal if e["kind"] == "object" else None,
                "occluder_label": occluder if e["kind"] == "object" else 0,
            }
        frames.append(frame)
    return {"frames": frames}


def test_build_annotation_from_raw(spec):
    entities = _entities(spec)
    cup_label = entities[1]["label"]
    counts = [(40, 40, 0), (10, 40, cup_label), (0, 40, cup_label)]
    counts += [(40, 40, 0)] * (spec.num_frames - len(counts))
    annotation = build_annotation(spec, entities, _raw(spec, entities, counts), {"extra": 1})
    statuses = [f.objects[0].occlusion for f in annotation.frames[:3]]
    assert statuses == [
        OcclusionStatus.VISIBLE,
        OcclusionStatus.PARTIALLY_OCCLUDED,
        OcclusionStatus.FULLY_OCCLUDED,
    ]
    assert annotation.frames[1].objects[0].occluder_id == entities[1]["id"]
    assert annotation.frames[1].objects[0].visible_fraction == pytest.approx(0.25)
    assert annotation.mask_indices == {e["id"]: e["label"] for e in entities}
    assert annotation.metadata["extra"] == 1 and annotation.metadata["seed"] == spec.seed
    assert annotation.frames[1].timestamp == pytest.approx(1 / spec.fps)


def test_occluded_without_known_occluder_is_an_error(spec):
    entities = _entities(spec)
    counts = [(0, 40, 0)] * spec.num_frames  # hidden, but nothing known covers it
    with pytest.raises(GenerationError, match="no known entity covers it"):
        build_annotation(spec, entities, _raw(spec, entities, counts))


def test_frame_count_mismatch_is_an_error(spec):
    entities = _entities(spec)
    with pytest.raises(GenerationError, match="frames"):
        build_annotation(spec, entities, _raw(spec, entities, [(40, 40, 0)]))


def test_png_writer_round_trips_through_opencv(tmp_path):
    labels = np.array([[0, 1, 2], [3, 4, 255]], dtype=np.uint8)
    path = tmp_path / "mask.png"
    write_gray_png(path, [row.tobytes() for row in labels], labels.shape[1])
    loaded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, labels)


def test_build_job_is_complete_and_labels_entities(spec, tmp_path):
    backend = BlenderBackend("blender-not-needed", samples=4)
    job = backend.build_job(spec, tmp_path / "f", tmp_path / "m", tmp_path / "raw.json")
    assert [e["label"] for e in job["entities"]] == list(range(1, spec.num_containers + 2))
    assert set(job["trajectories"]) == {e["id"] for e in job["entities"]}
    assert all(len(v) == spec.num_frames for v in job["trajectories"].values())
    assert job["render"] == {"samples": 4}


def test_find_blender_reports_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("BLENDER_EXECUTABLE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GenerationError, match="not found"):
        find_blender(None)


@pytest.mark.blender
@pytest.mark.skipif(not os.environ.get("BLENDER_EXECUTABLE"), reason="set BLENDER_EXECUTABLE to run")
def test_blender_end_to_end_tiny_render(config, tmp_path):
    """Renders a tiny sequence with real Blender (~10-20 s)."""
    tiny = {
        **config,
        "sequence": {**config["sequence"], "image_width": 48, "image_height": 48},
        "scene": {**config["scene"], "num_swaps": [1, 1], "swap_frames": [6, 6],
                  "gap_frames": [2, 2], "hold_frames": [3, 3], "lower_frames": [4, 4]},
        "render": {"samples": 2},
    }
    spec = ShellGameScenario(tiny).sample_spec("seq_tiny", 11)
    annotation = BlenderBackend.from_config(tiny).generate(spec, tmp_path / "frames", tmp_path / "masks")
    statuses = {f.objects[0].occlusion for f in annotation.frames}
    assert OcclusionStatus.VISIBLE in statuses and OcclusionStatus.FULLY_OCCLUDED in statuses
    assert annotation.frames[0].objects[0].occlusion is OcclusionStatus.VISIBLE
    assert annotation.frames[-1].objects[0].occlusion is OcclusionStatus.VISIBLE
    assert len(list((tmp_path / "frames").glob("*.png"))) == spec.num_frames
    assert len(list((tmp_path / "masks").glob("*.png"))) == spec.num_frames
