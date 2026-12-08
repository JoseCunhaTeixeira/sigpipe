"""No default says what the data are (the spec's Defaults, the plan's Decision 10): sigpipe's
public functions, methods and objects' fields that name the data's kind, place, time or unit, a
soil's grains, the ground's Vp/Vs ratio or the modes worked on take them from whoever calls or
makes them. A default only tunes a computation, is a universal constant, or is None for "not
known"; a one-valued Literal is its class's tag (a line processing's mode, a soil's kind). The
one default the user chose: the inversion's Vp/Vs ratio, a setting, 1.77 unless chosen."""

import dataclasses
import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel

import sigpipe

# The names whoever calls or makes says; a count of modes is named so (mode_count).
SAID_BY_THE_CALLER = frozenset(
    {
        "wave_type",
        "velocity_type",
        "mode",
        "modes",
        "source",
        "position",
        "position_m",
        "shot_s",
        "shot_time_s",
        "shot_times_s",
        "t0",
        "compressional_to_shear_ratio",
        "coordination_number",
        "coordination_numbers",
        "non_slipping_fraction",
        "unit",
    }
)

# The defaults the user chose: the inversion's settings' Vp/Vs ratio, the one its forward model is
# checked at; the forward models still take theirs from their callers.
CHOSEN = (".compressional_to_shear_ratio = 1.77",)


def _tag(annotation: Any) -> bool:  # noqa: ANN401
    """A one-valued Literal: the class it types says the value."""
    return get_origin(annotation) is Literal and len(get_args(annotation)) == 1


def _fields(cls: type) -> Iterator[tuple[str, Any]]:
    """`cls`'s fields said by the caller holding a default: their names and defaults."""
    if issubclass(cls, BaseModel):
        for name, field in cls.model_fields.items():
            if (
                name in SAID_BY_THE_CALLER
                and not field.is_required()
                and not _tag(field.annotation)
            ):
                default = field.get_default(call_default_factory=True)
                if default is not None:
                    yield name, default
    elif dataclasses.is_dataclass(cls):
        for field in dataclasses.fields(cls):
            if field.name in SAID_BY_THE_CALLER:
                if field.default is not dataclasses.MISSING and field.default is not None:
                    yield field.name, field.default
                elif field.default_factory is not dataclasses.MISSING:
                    yield field.name, field.default_factory()


def _parameters(function: Any) -> Iterator[tuple[str, Any]]:  # noqa: ANN401
    """`function`'s parameters said by the caller holding a default: their names and defaults."""
    for parameter in inspect.signature(function).parameters.values():
        if (
            parameter.name in SAID_BY_THE_CALLER
            and parameter.default is not inspect.Parameter.empty
            and parameter.default is not None
        ):
            yield parameter.name, parameter.default


def _found() -> list[str]:
    """Every default on a name said by the caller, where it is."""
    found: set[str] = set()
    for info in pkgutil.walk_packages(sigpipe.__path__, "sigpipe."):
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if name.startswith("_") or getattr(value, "__module__", None) != module.__name__:
                continue
            where = f"{module.__name__}.{name}"
            if inspect.isfunction(value):
                found |= {f"{where}({said}={default!r})" for said, default in _parameters(value)}
            elif inspect.isclass(value):
                found |= {f"{where}.{said} = {default!r}" for said, default in _fields(value)}
                for method_name, method in vars(value).items():
                    if not method_name.startswith("_") and inspect.isfunction(method):
                        found |= {
                            f"{where}.{method_name}({said}={default!r})"
                            for said, default in _parameters(method)
                        }
    return sorted(one for one in found if not one.endswith(CHOSEN))


def test_no_default_says_what_the_data_are() -> None:
    found = _found()
    assert not found, "Said by whoever calls or makes them, without a default:\n" + "\n".join(found)
