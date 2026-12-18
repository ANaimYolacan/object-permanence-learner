"""Configuration loading and project-relative path resolution.

Configs are plain YAML mappings. Relative paths inside configs are resolved
against the project root (never the current working directory), so scripts
behave the same no matter where they are launched from.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT_ENV = "OPL_PROJECT_ROOT"
"""Environment variable that overrides project-root discovery."""

_ROOT_MARKERS = ("pyproject.toml", "configs")


class ConfigError(ValueError):
    """Raised when a configuration file or override is malformed."""


def _is_project_root(path: Path) -> bool:
    return all((path / marker).exists() for marker in _ROOT_MARKERS)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root.

    Order: ``$OPL_PROJECT_ROOT``, then the first ancestor of ``start`` (default:
    this file) containing both ``pyproject.toml`` and ``configs/``, then the
    same search from the current working directory.
    """
    env = os.environ.get(PROJECT_ROOT_ENV)
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise ConfigError(f"{PROJECT_ROOT_ENV}={env!r} is not a directory")
        return root

    candidates = [Path(start) if start else Path(__file__), Path.cwd()]
    for candidate in candidates:
        for path in [candidate.resolve(), *candidate.resolve().parents]:
            if _is_project_root(path):
                return path
    raise ConfigError(
        "Could not locate the project root; set "
        f"{PROJECT_ROOT_ENV} to the repository directory."
    )


@lru_cache(maxsize=1)
def get_project_root() -> Path:
    """Cached project root (see :func:`find_project_root`)."""
    return find_project_root()


def resolve_path(path: str | os.PathLike[str], root: Path | None = None) -> Path:
    """Resolve ``path`` against the project root unless it is already absolute."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return ((root or get_project_root()) / p).resolve()


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged into ``base``.

    Nested mappings are merged; any other value in ``override`` replaces the
    corresponding value in ``base``. Inputs are not modified.
    """
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_overrides(items: Sequence[str]) -> dict[str, Any]:
    """Parse CLI-style ``dotted.key=value`` overrides into a nested dict.

    Values are parsed as YAML scalars, so ``seed=3`` gives an int and
    ``sequence.fps=29.97`` a float.
    """
    result: dict[str, Any] = {}
    for item in items:
        key, sep, raw_value = item.partition("=")
        if not sep or not key.strip():
            raise ConfigError(f"Override must look like 'a.b=value', got {item!r}")
        parts = key.strip().split(".")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"Conflicting overrides for {key!r}")
        node[parts[-1]] = yaml.safe_load(raw_value)
    return result


def load_config(
    path: str | os.PathLike[str],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML config (project-relative or absolute) and apply overrides."""
    resolved = resolve_path(path)
    if not resolved.is_file():
        raise ConfigError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {resolved} must be a mapping")
    return deep_merge(data, overrides) if overrides else data


def save_config(config: Mapping[str, Any], path: str | os.PathLike[str]) -> Path:
    """Write a config snapshot (e.g. next to experiment outputs)."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(config), f, sort_keys=False)
    return resolved
