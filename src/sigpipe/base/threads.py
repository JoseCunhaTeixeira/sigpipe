"""Tasks run a few at once in threads (the modal shots, which share their caches; SPECFEM2D's runs,
each its own process), their progress told and a stop heard (sigpipe.base.stopping)."""

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

from sigpipe.base.stopping import check

# What a caller is told as tasks end: those done and the total.
type ProgressCallback = Callable[[int, int], None]


def threaded[T, R](
    task: Callable[[T], R],
    items: Sequence[T],
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[R]:
    """`task` of each of `items`, in their order, `workers` at once: `on_progress(done, total)`
    first and as each ends; `stop`, once set, lets no task begin, and Stopped is raised once
    those running end (a task that checks `stop` ends sooner). Where tasks fail, the first's
    error, once all ended."""
    total = len(items)
    if on_progress is not None:
        on_progress(0, total)
    if not items:
        return []

    def unless_stopped(item: T) -> R:
        check(stop)
        return task(item)

    with ThreadPoolExecutor(max(1, min(workers, total))) as pool:
        futures = [pool.submit(unless_stopped, item) for item in items]
        done = 0
        for future in as_completed(futures):
            if future.exception() is None:
                done += 1
                if on_progress is not None:
                    on_progress(done, total)
    check(stop)
    return [future.result() for future in futures]
