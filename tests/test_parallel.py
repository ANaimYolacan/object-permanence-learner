"""map_parallel: same results and order as a plain map."""

from __future__ import annotations

import math

import pytest

from object_permanence.utils.parallel import map_parallel


@pytest.mark.parametrize("workers", [1, 2, None])
def test_keeps_order(workers):
    assert list(map_parallel(math.factorial, range(8), workers)) == [math.factorial(i) for i in range(8)]


def test_empty_input_and_invalid_workers():
    assert list(map_parallel(math.factorial, [])) == []
    with pytest.raises(ValueError):
        list(map_parallel(math.factorial, [1, 2], 0))


def test_errors_are_raised():
    with pytest.raises(ValueError):
        list(map_parallel(math.factorial, [1, -1], 2))
