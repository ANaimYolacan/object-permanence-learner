from __future__ import annotations

import pytest

from object_permanence.utils.config import (
    ConfigError,
    deep_merge,
    get_project_root,
    load_config,
    parse_overrides,
    resolve_path,
    save_config,
)


@pytest.mark.parametrize(
    "path", ["configs/simulation/default.yaml", "configs/dataset/default.yaml", "configs/model/baseline.yaml"]
)
def test_default_configs_load(path):
    config = load_config(path)
    assert isinstance(config, dict) and config


def test_project_root_contains_markers():
    root = get_project_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "configs").is_dir()


def test_resolve_path_is_root_relative(tmp_path):
    assert resolve_path("data/raw") == get_project_root() / "data" / "raw"
    assert resolve_path(tmp_path) == tmp_path


def test_overrides_are_typed_and_merged():
    overrides = parse_overrides(["seed=3", "sequence.fps=29.97", "scene.num_objects=2"])
    config = load_config("configs/simulation/default.yaml", overrides)
    assert config["seed"] == 3
    assert config["sequence"]["fps"] == pytest.approx(29.97)
    assert config["sequence"]["image_width"] == 256  # untouched sibling kept
    assert config["scene"]["num_objects"] == 2


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}


def test_bad_inputs_raise(tmp_path):
    with pytest.raises(ConfigError):
        parse_overrides(["no_equals_sign"])
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_save_and_reload(tmp_path):
    path = save_config({"x": 1, "y": {"z": [1, 2]}}, tmp_path / "out" / "cfg.yaml")
    assert load_config(path) == {"x": 1, "y": {"z": [1, 2]}}
