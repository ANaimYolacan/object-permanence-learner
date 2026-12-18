from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from object_permanence.data import (
    Observation,
    RenderedSequenceDataset,
    entity_mask,
    save_annotation,
)
from tests.conftest import make_annotation, make_masks


def _npy_loader(path: Path) -> np.ndarray:
    return np.load(path.with_suffix(".npy"))


@pytest.fixture
def dataset_dirs(tmp_path):
    frames_root = tmp_path / "raw"
    annotations_root = tmp_path / "annotations"
    for seq in ("seq_000001", "seq_000000"):
        ann = make_annotation(seq)
        save_annotation(ann, annotations_root / f"{seq}.json")
        seq_dir = frames_root / seq
        seq_dir.mkdir(parents=True)
        for frame in ann.frames:
            image = np.full((ann.image_height, ann.image_width, 3), frame.frame_index, np.uint8)
            np.save(seq_dir / f"{frame.frame_index:06d}.npy", image)
        mask_dir = tmp_path / "masks" / seq
        mask_dir.mkdir(parents=True)
        for t, mask in enumerate(make_masks(ann)):
            np.save(mask_dir / f"{t:06d}.npy", mask)
    return frames_root, annotations_root


def _dataset(dirs) -> RenderedSequenceDataset:
    return RenderedSequenceDataset(*dirs, frame_loader=_npy_loader)


def test_discovers_sequences_sorted(dataset_dirs):
    ds = _dataset(dataset_dirs)
    assert len(ds) == 2
    assert ds.sequence_ids == ("seq_000000", "seq_000001")


def test_sample_separates_observation_and_ground_truth(dataset_dirs):
    sample = _dataset(dataset_dirs)[0]
    obs = sample.observation
    assert isinstance(obs, Observation)
    assert obs.frames.shape == (4, 6, 8, 3) and obs.frames.dtype == np.uint8
    assert obs.frames[3, 0, 0, 0] == 3  # frames loaded in index order
    np.testing.assert_allclose(obs.timestamps, [0, 1 / 30, 2 / 30, 3 / 30])
    assert sample.annotation.sequence_id == obs.sequence_id == "seq_000000"


def test_observation_carries_no_ground_truth_fields():
    # Guard against accidentally widening the model input.
    fields = {f.name for f in dataclasses.fields(Observation)}
    assert fields == {"sequence_id", "frames", "timestamps"}


def test_from_config_resolves_paths(dataset_dirs):
    frames_root, annotations_root = dataset_dirs
    config = {"frames_root": str(frames_root), "annotations_root": str(annotations_root)}
    ds = RenderedSequenceDataset.from_config(config, frame_loader=_npy_loader)
    assert ds.annotations_root == annotations_root.resolve()


def test_frame_size_mismatch_detected(dataset_dirs):
    ds = RenderedSequenceDataset(
        *dataset_dirs, frame_loader=lambda p: np.zeros((2, 2, 3), np.uint8)
    )
    with pytest.raises(ValueError, match="does not match"):
        ds[0]


def test_annotation_id_must_match_filename(dataset_dirs):
    _, annotations_root = dataset_dirs
    save_annotation(make_annotation("other_id"), annotations_root / "seq_000002.json")
    ds = _dataset(dataset_dirs)
    with pytest.raises(ValueError, match="declares sequence_id"):
        ds.load_annotation(2)


def test_missing_annotation_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        RenderedSequenceDataset(tmp_path / "raw", tmp_path / "missing")


def test_observation_shape_checks():
    with pytest.raises(ValueError):
        Observation("s", np.zeros((2, 4, 4), np.uint8), np.zeros(2))
    with pytest.raises(ValueError):
        Observation("s", np.zeros((2, 4, 4, 3), np.uint8), np.zeros(3))


def _masked_dataset(dirs, **kwargs) -> RenderedSequenceDataset:
    frames_root, annotations_root = dirs
    return RenderedSequenceDataset(
        frames_root,
        annotations_root,
        frame_loader=_npy_loader,
        masks_root=frames_root.parent / "masks",
        mask_loader=_npy_loader,
        load_masks=True,
        **kwargs,
    )


def test_masks_load_as_ground_truth_not_observation(dataset_dirs):
    sample = _masked_dataset(dataset_dirs)[0]
    assert sample.masks is not None and sample.masks.shape == (4, 6, 8)
    assert sample.masks.dtype == np.uint16
    ball = entity_mask(sample.masks, sample.annotation, "ball")
    assert ball.reshape(4, -1).any(axis=1).tolist() == [True, True, False, False]


def test_masks_not_loaded_by_default(dataset_dirs):
    assert _dataset(dataset_dirs)[0].masks is None


def test_hidden_object_with_mask_pixels_is_rejected(dataset_dirs):
    frames_root, _ = dataset_dirs
    bad = np.load(frames_root.parent / "masks" / "seq_000000" / "000003.npy")
    bad[0, 0] = 1  # ball pixels while annotated fully_occluded
    np.save(frames_root.parent / "masks" / "seq_000000" / "000003.npy", bad)
    with pytest.raises(ValueError, match="has visible mask pixels"):
        _masked_dataset(dataset_dirs)[0]


def test_undeclared_mask_value_is_rejected(dataset_dirs):
    frames_root, _ = dataset_dirs
    path = frames_root.parent / "masks" / "seq_000000" / "000000.npy"
    bad = np.load(path)
    bad[0, 0] = 9
    np.save(path, bad)
    with pytest.raises(ValueError, match="undeclared values"):
        _masked_dataset(dataset_dirs)[0]


def test_load_masks_requires_root(dataset_dirs):
    with pytest.raises(ValueError, match="masks_root"):
        RenderedSequenceDataset(*dataset_dirs, load_masks=True)
