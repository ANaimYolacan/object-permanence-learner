"""Structural guards for the layering rules in CLAUDE.md / docs/architecture.md."""

from __future__ import annotations

import ast
import importlib
import pkgutil
from pathlib import Path

import pytest

import object_permanence
from object_permanence.utils.config import get_project_root
from simulation.interface import SceneSpec

ROOT = get_project_root()


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_all_package_modules_import():
    for module in pkgutil.walk_packages(object_permanence.__path__, "object_permanence."):
        importlib.import_module(module.name)


@pytest.mark.parametrize("path", sorted((ROOT / "src").rglob("*.py")), ids=lambda p: p.name)
def test_ml_package_does_not_depend_on_simulation_or_blender(path):
    forbidden = {"simulation", "bpy", "bmesh", "mathutils"}
    assert not (_imported_modules(path) & forbidden)


def test_annotation_schema_is_stdlib_only():
    # Required so Blender's bundled Python can import it when exporting.
    path = ROOT / "src" / "object_permanence" / "data" / "annotations.py"
    assert _imported_modules(path) <= {"__future__", "json", "math", "os", "collections",
                                        "dataclasses", "enum", "pathlib", "typing"}


@pytest.mark.parametrize(
    "path",
    [p for p in sorted((ROOT / "simulation").rglob("*.py")) if "blender" not in p.parts],
    ids=lambda p: p.name,
)
def test_bpy_only_used_inside_blender_backend(path):
    assert "bpy" not in _imported_modules(path)


def test_scene_spec_round_trip_and_validation():
    spec = SceneSpec("seq_000000", 1, 90, 30.0, 256, 256, 1, 3, {"swaps": [[10, 0, 1]]})
    assert SceneSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(ValueError):
        SceneSpec("seq", 1, 0, 30.0, 256, 256, 1, 3)
