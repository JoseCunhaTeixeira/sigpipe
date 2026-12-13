"""A pipeline: steps run in order, each on what the one before it gave, written and read as YAML,
each step tagged by its name:

    steps:
    - step: DetrendLinear
    - step: FilterIIR
      min_frequency_hz: 5.0
      max_frequency_hz: 40.0

A pipeline holds sigpipe's steps (SigpipeStep); a program's own steps join them in its own
pipelines, `Pipeline[SigpipeStep | Mine]`, each a Step whose `step` field is a literal of its name.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Generic, Self, TypeVar, get_args, override

from pydantic import Field

from sigpipe.objects.model import Model, load_yaml, save_yaml
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.beams import BeamformCross
from sigpipe.pipelines.steps.dispersion import (
    DispersionFTAN,
    DispersionPhaseShift,
    PickBox,
    PickLasso,
    PickModes,
    StackImagesLinear,
    StackImagesRidgeEntropy,
    StackImagesRoot,
)
from sigpipe.pipelines.steps.files import Plot, Save
from sigpipe.pipelines.steps.forward import (
    BadTraces,
    Bursts,
    FullWaveShots,
    ModeCurve,
    WhiteNoise,
)
from sigpipe.pipelines.steps.grounds import ElasticColumn
from sigpipe.pipelines.steps.inversion import InversionMCMC, InversionSilex
from sigpipe.pipelines.steps.records import (
    ApodizeHanning,
    ArrivalResidualPhase,
    CorrelateActiveShot,
    CorrelateCross,
    DetrendConstant,
    DetrendLinear,
    FilterIIR,
    Flip,
    Mute,
    NormalizeOnebit,
    Pad,
    PickArrivals,
    SelectionFK,
    Shift,
    SliceSegments,
    StackLinear,
    StackPhaseWeighted,
    StackRoot,
    WhitenOnebit,
    WhitenOnebitApodized,
    WhitenSavgol,
    WhitenSTFTOnebit,
    WhitenSTFTSavgol,
)

# sigpipe's steps, told apart in a pipeline's file by their names.
SigpipeStep = (
    ApodizeHanning
    | ArrivalResidualPhase
    | CorrelateActiveShot
    | CorrelateCross
    | DetrendConstant
    | DetrendLinear
    | FilterIIR
    | Flip
    | Mute
    | NormalizeOnebit
    | Pad
    | SelectionFK
    | Shift
    | SliceSegments
    | StackLinear
    | StackPhaseWeighted
    | StackRoot
    | WhitenOnebit
    | WhitenOnebitApodized
    | WhitenSavgol
    | WhitenSTFTOnebit
    | WhitenSTFTSavgol
    | BeamformCross
    | DispersionFTAN
    | DispersionPhaseShift
    | StackImagesLinear
    | StackImagesRidgeEntropy
    | StackImagesRoot
    | PickArrivals
    | PickBox
    | PickLasso
    | PickModes
    | ElasticColumn
    | ModeCurve
    | InversionMCMC
    | InversionSilex
    | FullWaveShots
    | WhiteNoise
    | Bursts
    | BadTraces
    | Save
    | Plot
)
# A pipeline's steps, sigpipe's by default. Covariant, as a pipeline is frozen: one holding some
# of sigpipe's steps is one of sigpipe's, one holding a program's own is not (declared: type
# checkers do not see pydantic's frozen config, and PEP 695's syntax declares no variance).
Steps = TypeVar("Steps", bound=Step, covariant=True, default=SigpipeStep)


class Pipeline(Model, Generic[Steps]):
    """Steps run in order, each on what the one before it gave: sigpipe's (`Steps`, by default),
    or a program's own beside them. Its file is YAML, a person's to write: a step's name and its
    settings each."""

    steps: tuple[Annotated[Steps, Field(discriminator="step")], ...]

    def run(self, items: Sequence[Any] = (), folder: Path | None = None) -> list[Any]:
        """What the steps make of `items`, one after the other, each writing into `folder` (Save,
        Plot, the f-k selection's scores; None: nothing written, a step that writes refused).
        ValueError, before a step runs, for an object it does not take (its TAKES), naming the
        step and where the object came from, and for a file another step wrote in this run (its
        `writes`), naming that step: each file is written once."""
        current: list[Any] = list(items)
        given = "given to it"
        written: dict[str, str] = {}  # each file's name, by the step that wrote it
        for number, step in enumerate(self.steps, start=1):
            this = f"step {number}, {type(step).__name__}"
            wrong = next((one for one in current if not isinstance(one, step.TAKES)), None)
            if wrong is not None:
                raise ValueError(
                    f"{this} takes {_kind_name(step.TAKES)}, but got {type(wrong).__name__} "
                    f"{given}."
                )
            for name in step.writes(current) if folder is not None else ():
                if name in written:
                    raise ValueError(
                        f"{this} would write {name} again. {written[name]} already wrote it."
                    )
                written[name] = this
            current = step.run(current, folder)
            given = f"from {this}"
        return current

    def first[S: Step](self, kind: type[S]) -> S | None:
        """Its first step of `kind`; None without one."""
        return next((step for step in self.steps if isinstance(step, kind)), None)

    def without(self, *kinds: type[Step]) -> Self:
        """This pipeline without its steps of `kinds`."""
        return self.replace(steps=tuple(step for step in self.steps if not isinstance(step, kinds)))

    @override
    def save(self, path: Path) -> None:
        """This pipeline written to `path` as YAML: each step's name and all its settings."""
        save_yaml(self, path)

    @override
    @classmethod
    def load(cls, path: Path) -> Self:
        """The pipeline written in `path` (load_yaml: a misspelled step's or setting's likely
        name among its problems)."""
        return load_yaml(path, cls, "pipeline")


def _kind_name(kind: Any) -> str:  # noqa: ANN401
    """A step's TAKES as a person reads it: a class's name, a union's names joined by "or"."""
    return " or ".join(one.__name__ for one in get_args(kind)) or kind.__name__
