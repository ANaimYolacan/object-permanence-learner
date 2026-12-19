"""Seeding and run-provenance helpers."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import sys
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and (if installed) PyTorch.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, also request deterministic PyTorch kernels.
            This is process-global, can slow training, and makes PyTorch raise
            on operations that have no deterministic implementation.

    Note: ``PYTHONHASHSEED`` is set for child processes only; it cannot change
    hash randomization of the already-running interpreter.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:  # torch is optional for simulation-only workflows
        return
    torch.manual_seed(seed)  # also seeds all CUDA devices
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def derive_seed(base_seed: int, *keys: object) -> int:
    """Derive a stable 32-bit seed from a base seed and identifying keys.

    Stable across processes and platforms (unlike ``hash()``), e.g.
    ``derive_seed(cfg_seed, "sequence", 17)`` gives sequence 17 its own seed
    independent of how many sequences are generated or in which order.
    """
    payload = "|".join([str(base_seed), *map(repr, keys)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def make_rng(seed: int) -> np.random.Generator:
    """Create an explicit NumPy generator (prefer this over global state)."""
    return np.random.default_rng(seed)


def environment_info() -> dict[str, Any]:
    """Collect library/platform versions to store alongside experiment outputs."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": str(np.__version__),
    }
    try:
        import torch

        info["torch"] = str(torch.__version__)  # TorchVersion is a str subclass
        info["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        info["torch"] = None
    return info
