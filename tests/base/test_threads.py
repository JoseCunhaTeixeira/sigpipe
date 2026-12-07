"""Tasks run a few at once in threads (base.threads.threaded): their results in their items' order,
their progress told, a stop heard, and a failure raised once every task ended."""

import threading
import time

import pytest

from sigpipe.base.stopping import Stopped
from sigpipe.base.threads import threaded


def test_the_results_come_in_the_items_order_whatever_ends_first() -> None:
    def task(item: int) -> int:
        time.sleep(0.02 * (3 - item))  # the first item ends last
        return 10 * item

    assert threaded(task, [0, 1, 2], workers=3) == [0, 10, 20]


def test_the_progress_is_told_first_and_as_each_task_ends() -> None:
    told: list[tuple[int, int]] = []

    threaded(lambda item: item, [1, 2, 3], 2, on_progress=lambda done, total: told.append((done, total)))  # fmt: skip

    assert told == [(0, 3), (1, 3), (2, 3), (3, 3)]


def test_no_items_are_no_results_their_progress_told_once() -> None:
    told: list[tuple[int, int]] = []

    assert threaded(lambda item: item, [], 4, on_progress=lambda done, total: told.append((done, total))) == []  # fmt: skip
    assert told == [(0, 0)]


def test_a_stop_lets_no_task_begin_and_is_raised_once_those_running_end() -> None:
    stop = threading.Event()
    begun: list[int] = []

    def task(item: int) -> int:
        begun.append(item)
        stop.set()  # the first task asks to stop
        return item

    with pytest.raises(Stopped):
        threaded(task, list(range(10)), workers=1, stop=stop)
    assert begun == [0]


def test_a_failing_task_raises_its_error_once_every_task_ended() -> None:
    ended: list[int] = []

    def task(item: int) -> int:
        if item == 1:
            raise ValueError("item 1 failed")
        time.sleep(0.01)
        ended.append(item)
        return item

    with pytest.raises(ValueError, match="item 1 failed"):
        threaded(task, [0, 1, 2, 3], workers=2)
    assert sorted(ended) == [0, 2, 3]
