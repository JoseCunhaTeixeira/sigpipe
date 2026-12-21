"""A check of what a line is given or builds (Check): what it checks, what it found, its verdict
and the shots it names; and a line's (LineCheck): its checks, and how long its making takes."""

from typing import Literal

from sigpipe.objects.forward.modeling import MakingTime
from sigpipe.objects.model import Model

# What a check found: it holds, it only warns (the line is made all the same: a long making, free
# edges), or it fails (the line would come out wrong, or not be made).
type Verdict = Literal["holds", "warns", "fails"]


class Check(Model):
    """A check of a drawing's grid, of a line's meshes or of its making: what it checks (`name`),
    what it found, whether that holds, warns or fails (`verdict`), and the shots it warns or fails
    in (`shot_indices`, from 0; none where the line's settings alone say it)."""

    name: str
    found: str
    verdict: Verdict
    shot_indices: tuple[int, ...]


class LineCheck(Model):
    """A line's Check: its checks in order, and how long its making takes on the cores given
    (`making_time`; None where not timed)."""

    checks: tuple[Check, ...]
    making_time: MakingTime | None
