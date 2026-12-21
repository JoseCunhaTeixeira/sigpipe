"""A check of what a profile is given or builds (Check): what it checks, what it found and in more
detail, its verdict and the shots it names; and a profile's (ProfileCheck): its checks, and how
long its modeling takes."""

from typing import Literal

from sigpipe.objects.forward.modeling import ModelingTime
from sigpipe.objects.model import Model

# What a check found: it holds, it only warns (the profile is modeled all the same: a long modeling,
# free edges), or it fails (the profile would come out wrong, or not be modeled).
type Verdict = Literal["holds", "warns", "fails"]


class Check(Model):
    """A check of a drawing's grid, of a profile's meshes or of its modeling: what it checks
    (`name`), what it found, then in more detail (`details`: how a modeling's runs share the cores;
    None where what it found says all), whether that holds, warns or fails (`verdict`), and the
    shots it warns or fails in (`shot_indices`, from 0; none where the profile's settings alone
    say it)."""

    name: str
    found: str
    details: str | None = None
    verdict: Verdict
    shot_indices: tuple[int, ...]


class ProfileCheck(Model):
    """A profile's Check: its checks in order, and how long its modeling takes on the cores given
    (`modeling_time`; None where not timed)."""

    checks: tuple[Check, ...]
    modeling_time: ModelingTime | None
