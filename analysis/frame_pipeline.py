"""Bounded CPU work over an ordered stream of decoded frames or batches."""

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar


T = TypeVar("T")
R = TypeVar("R")
DEFAULT_WORKERS = 2


def ordered_map(fn: Callable[[T], R], items: Iterable[T], *, workers: int = DEFAULT_WORKERS) -> Iterator[R]:
    """Read on the caller thread and retire results in input order.

    Keep temporal state and mutable codec buffers on the reader. Each input
    must remain valid until its result is consumed. Use one worker for a
    synchronous reference or when the model owns its own thread pool.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield from map(fn, items)
        return
    pending = deque()
    with ThreadPoolExecutor(workers) as pool:
        try:
            for item in items:
                pending.append(pool.submit(fn, item))
                if len(pending) >= 2 * workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()
