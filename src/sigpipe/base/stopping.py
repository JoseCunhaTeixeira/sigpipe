"""A stop requested (a Stop button, or a caller's own): the caller holds a threading.Event and
sets it; the work checks it between its steps and raises Stopped. How a run undoes what it had
begun is sigpipe.runs.stopping's."""

import threading

# How often a loop waiting on its tasks looks at the stop, in seconds.
POLL_INTERVAL = 0.2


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
