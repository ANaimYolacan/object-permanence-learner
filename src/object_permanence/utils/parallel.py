"""Run independent CPU work (e.g. one sequence each) in several processes."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def default_workers() -> int:
    """Half the logical cores: leaves the machine usable and avoids hyper-thread contention."""
    return max(1, (os.cpu_count() or 2) // 2)


def map_parallel(
    function: Callable[[T], R], items: Iterable[T], workers: int | None = None
) -> Iterator[R]:
    """Like ``map``, in up to ``workers`` processes. Results keep the input order.

    ``function`` must be picklable (module level, or a ``partial`` of one).
    ``workers=1`` runs in this process, which is easier to debug.
    """
    items = list(items)
    workers = min(default_workers() if workers is None else workers, max(1, len(items)))
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if workers == 1:
        yield from map(function, items)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(function, items)
