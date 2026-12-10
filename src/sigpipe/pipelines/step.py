"""A step of a pipeline: one function's settings, applied to the objects that reach it.

Its fields are its function's parameters, with their defaults, their bounds and their units (in
their descriptions); its `step` field, a literal of its name, tags it in a pipeline's file. Its
name is its function's in CamelCase (`filter_iir`: `FilterIIR`). A value the data give is left to
None and computed when the step runs, on the object it gets.

A step whose function runs tasks (SPECFEM2D's shots) takes how many at once, tells its progress
and hears a stop as its caller set them around it (sigpipe.running.tasks.running), as it takes its
cache (sigpipe.running.caching.using): no field, no argument of `run` carries them, and a step of
one's own does the same (WORKERS, PROGRESS and STOP's values, given to its function)."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Self, override

from pydantic import model_validator

from sigpipe.objects.model import Model


class Step(Model, ABC):
    """One function's settings. `run` is what a pipeline calls: the objects reaching the step,
    and what it makes of them; `folder`, where the pipeline writes (None: in memory). `TAKES`, the
    kind of object it works on (a class, or a union of them; object: any), which a pipeline
    checks every object reaching the step against: an EachStep's In, as its class declares it.
    Each max_<x> given must be above its min_<x>."""

    TAKES: ClassVar[Any] = object

    @abstractmethod
    def run(self, items: Sequence[Any], folder: Path | None = None) -> list[Any]:
        """What the step makes of `items`."""

    def writes(self, items: Sequence[Any]) -> list[str]:  # noqa: ARG002
        """The names of the files it writes into a pipeline's folder, run on `items`: none but a
        writer's (Save, Plot, the f-k selection), each named once in a pipeline's run."""
        return []

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        fields = type(self).model_fields
        for low in fields:
            high = f"max_{low.removeprefix('min_')}"
            if not low.startswith("min_") or high not in fields:
                continue
            low_value, high_value = getattr(self, low), getattr(self, high)
            numbers = isinstance(low_value, int | float) and isinstance(high_value, int | float)
            if numbers and high_value <= low_value:
                raise ValueError(
                    f"{high} ({high_value:g}) must be greater than {low} ({low_value:g})"
                )
        return self


class EachStep[In, Out](Step, ABC):
    """A step whose function takes one object at a time. Called on an object, it is its
    function (`DetrendLinear()(stream)`); in a pipeline, it is called on each."""

    @classmethod
    @override
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        # What it takes: its In, as its class declares it (EachStep[Stream, Stream]: Stream).
        metadata = cls.__pydantic_generic_metadata__
        if metadata["origin"] is EachStep:
            cls.TAKES = metadata["args"][0]

    @abstractmethod
    def __call__(self, item: In) -> Out:
        """Its function on `item`."""

    @override
    def run(self, items: Sequence[In], folder: Path | None = None) -> list[Out]:
        return [self(item) for item in items]
