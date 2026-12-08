"""The petrophysical inversion of a line: each window in a worker process, a window that fails
kept to itself (the line's products: products.py). Stoppable: see stopping.py."""

import logging
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

from sigpipe.algorithms.tasks import Stopped
from sigpipe.dataio.petro_model.window import invert_window_petro
from sigpipe.dataio.run.history import STAGE_FILES
from sigpipe.objects.petro_model import PetroModel
from sigpipe.pipelines.line.manifest import PetroOutcome
from sigpipe.pipelines.line.runner import start_worker
from sigpipe.pipelines.line.stopping import commit, finished, staging, undo
from sigpipe.workers import one_thread_each

logger = logging.getLogger(__name__)

# Called with (windows done, windows to invert, the outcome of the one just done).
type OnWindow = Callable[[int, int, PetroOutcome], None]


def invert_line_petro(
    run_folder: Path,
    units: Sequence[str],
    model_name: str,
    workers: int,
    on_window: OnWindow | None = None,
    stop: threading.Event | None = None,
) -> tuple[PetroOutcome, ...]:
    """Each window folder of `units` inverted with the bundled Silex model `model_name`, in up to
    `workers` processes, in the order given. A window's files are replaced only once its
    inversion succeeded: one that fails keeps those it had.

    `stop`, once set, stops them at once: the windows not finished keep what they had, and
    Stopped is raised with the outcomes of those that finished."""
    outcomes: dict[str, PetroOutcome] = {}
    one_thread_each()  # the workers are the cores the line takes (TensorFlow's pools among them)
    with ProcessPoolExecutor(
        max_workers=max(1, min(workers, len(units))),
        initializer=start_worker,
        initargs=(run_folder,),
    ) as executor:
        futures: dict[Future[tuple[PetroModel, float]], str] = {
            executor.submit(
                _invert_timed, run_folder / unit, model_name, staging(run_folder / unit)
            ): unit
            for unit in units
        }
        try:
            for future in finished(executor, futures, stop):
                unit = futures.pop(future)
                try:
                    model, duration = future.result()
                    # Its new results replace all its old ones, set aside.
                    aside = commit(
                        run_folder / unit,
                        replacing=STAGE_FILES["petro_inversion"],
                        aside="petro_inversion",
                    )
                    outcome = PetroOutcome(unit=unit, model=model, duration=duration, aside=aside)
                except Exception as error:
                    undo(run_folder / unit, created=False)
                    outcome = PetroOutcome(
                        unit=unit,
                        model=None,
                        error_type=type(error).__name__,
                        message=str(error),
                        traceback="".join(traceback.format_exception(error)),
                    )
                outcomes[unit] = outcome
                if on_window is not None:
                    on_window(len(outcomes), len(units), outcome)
        except Stopped:
            for unit in futures.values():
                undo(run_folder / unit, created=False)
            raise Stopped(tuple(outcomes[unit] for unit in units if unit in outcomes)) from None
    return tuple(outcomes[unit] for unit in units)


def _invert_timed(folder: Path, model_name: str, output_folder: Path) -> tuple[PetroModel, float]:
    """Runs in a worker: one window's inversion into `output_folder`, and its duration in
    seconds."""
    start = time.perf_counter()
    model = invert_window_petro(folder, model_name, output_folder)
    return model, time.perf_counter() - start
