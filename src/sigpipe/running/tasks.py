"""How an algorithm runs its tasks: a stop requested between them (a Stop button, or a caller's
own), and tasks run a few at once in threads (SPECFEM2D's runs, each its own process), their
progress told.

The caller holds a threading.Event and sets it; the work checks it between its steps and raises
Stopped. How a profile's run undoes what it had begun is the profile runner's. A step of a pipeline
takes the workers, tells the progress and hears the stop its caller set around it (`running`),
as it takes its cache (caching.using): nothing else carries them to a step."""

import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar

# How often a loop waiting on its tasks looks at the stop, in seconds.
POLL_INTERVAL_S = 0.2

# What a caller is told as tasks end: those done and the total.
type ProgressCallback = Callable[[int, int], None]


# What the steps run within `running` take: how many tasks at once, whom they tell their
# progress, the stop they hear; by default one, no one, none.
WORKERS: ContextVar[int] = ContextVar("WORKERS", default=1)
PROGRESS: ContextVar[ProgressCallback | None] = ContextVar("PROGRESS", default=None)
STOP: ContextVar[threading.Event | None] = ContextVar("STOP", default=None)


@contextmanager
def running(
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> Generator[None]:
    """The steps run within the block take `workers` tasks at once, tell `on_progress(done,
    total)` and hear `stop` (each where it runs tasks: SPECFEM2D's shots)."""
    workers_token, progress_token, stop_token = (
        WORKERS.set(workers),
        PROGRESS.set(on_progress),
        STOP.set(stop),
    )
    try:
        yield
    finally:
        STOP.reset(stop_token)
        PROGRESS.reset(progress_token)
        WORKERS.reset(workers_token)


class Stopped(BaseException):
    """The work stopped on request. `kept`: what the stopped call kept (a loop's finished
    outcomes, a run's manifest), or None when it kept nothing.

    A BaseException, as KeyboardInterrupt is: an `except Exception` around a task, which turns a
    failure into an outcome, must not swallow it."""

    def __init__(self, kept: object = None) -> None:
        super().__init__("Stopped on request.")
        self.kept = kept


def check(stop: threading.Event | None) -> None:
    """Raise Stopped when `stop` is set: between steps of work done in this process."""
    if stop is not None and stop.is_set():
        raise Stopped()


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
