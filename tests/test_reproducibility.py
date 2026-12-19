from __future__ import annotations

import random

import numpy as np
import torch

from object_permanence.utils.reproducibility import (
    derive_seed,
    environment_info,
    make_rng,
    seed_everything,
)


def _draw() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_seed_everything_is_repeatable():
    seed_everything(123)
    first = _draw()
    seed_everything(123)
    assert _draw() == first
    seed_everything(124)
    assert _draw() != first


def test_derive_seed_is_stable_and_distinct():
    assert derive_seed(0, "sequence", 1) == derive_seed(0, "sequence", 1)
    assert derive_seed(0, "sequence", 1) != derive_seed(0, "sequence", 2)
    assert derive_seed(0, "sequence", 1) != derive_seed(1, "sequence", 1)
    # Pinned value: changing derive_seed would silently change every dataset.
    assert derive_seed(0, "sequence", 0) == 243047608
    assert 0 <= derive_seed(7, "x") < 2**32


def test_make_rng_independent_of_global_state():
    a = make_rng(5).random(3)
    np.random.seed(99)
    np.testing.assert_array_equal(make_rng(5).random(3), a)


def test_environment_info_has_versions():
    info = environment_info()
    assert {"python", "numpy", "torch"} <= info.keys()


def test_environment_info_is_yaml_serializable():
    # Regression: torch.__version__ is a str subclass that yaml.safe_dump rejects.
    import yaml

    yaml.safe_dump(environment_info())
