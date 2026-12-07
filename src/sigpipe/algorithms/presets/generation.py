"""Pydantic models generated from sigpipe's functions (their parameters: base/methods.py),
completed by the stage definitions."""

import inspect
import operator
from collections.abc import Callable, Iterable
from functools import reduce
from typing import Annotated, Any, Literal

from pydantic import Field, create_model, model_validator

from sigpipe.algorithms.presets.stages import Parameter, Stage
from sigpipe.base.methods import method_parameters
from sigpipe.objects.model import Model


def stage_type(name: str, stage: Stage) -> tuple[Any, Model]:
    """The field type of a preset stage and its default value.

    A stage with a choice of methods is a union of one model per method, told apart by `method`;
    a stage whose method the pipeline fixes is a single model with no `method` field.
    """
    models = {
        method: _method_model(name, method, function, stage)
        for method, function in stage.functions.items()
    }
    if not stage.selectable:
        (model,) = models.values()
        return model, model()

    if stage.none:
        none = create_model(f"{_title(name)}None", __base__=Model, method=(Literal["none"], "none"))
        models = {"none": _register(none), **models}
    union = Annotated[reduce(operator.or_, models.values()), Field(discriminator="method")]
    return union, models[stage.default]()


def _method_model(
    stage_name: str, method: str, function: Callable[..., object], stage: Stage
) -> type[Model]:
    parameters = method_parameters(function, stage.fixed)
    names = [parameter.name for parameter in parameters]
    known = stage.parameters.get(method, {})
    if unknown := sorted(set(known) - set(names)):
        raise TypeError(
            f"sigpipe's {stage_name} method '{method}' has no parameter {', '.join(unknown)}: "
            "update sigpipe/algorithms/presets/presets.yaml"
        )

    fields: dict[str, Any] = {}
    if stage.selectable:
        fields["method"] = (Literal[method], method)
    for parameter in parameters:
        fields[parameter.name] = _field(
            parameter.annotation, parameter.default, known.get(parameter.name)
        )

    title = _title(stage_name) + (_title(method) if stage.selectable else "Parameters")
    return _register(
        create_model(title, __base__=Model, __validators__=_order_checks(names), **fields)
    )


def _field(annotation: Any, sigpipe_default: Any, parameter: Parameter | None) -> tuple[Any, Any]:  # noqa: ANN401
    parameter = parameter or Parameter(unit="")  # one presets.yaml does not describe
    if parameter.derived or parameter.null_means:
        annotation, default = annotation | None, None
    elif parameter.default is not None:
        default = parameter.default
    elif sigpipe_default is not inspect.Parameter.empty:
        default = sigpipe_default
    else:
        default = ...  # required: neither sigpipe nor the stage gives a default
    # The description says what a value is, for whoever sets it: its unit, and why it may be
    # null.
    null = "from the profile" if parameter.derived else parameter.null_means
    notes = [parameter.unit, f"null: {null}" if null else ""]
    return annotation, Field(
        default,
        ge=parameter.ge,
        gt=parameter.gt,
        le=parameter.le,
        description="; ".join(note for note in notes if note) or None,
    )


def _order_checks(names: Iterable[str]) -> dict[str, Any]:
    """A check that each max_<x> is above its min_<x>, for the pairs a method has."""
    present = set(names)
    pairs = [
        (name, f"max_{name.removeprefix('min_')}")
        for name in sorted(present)
        if name.startswith("min_") and f"max_{name.removeprefix('min_')}" in present
    ]
    if not pairs:
        return {}

    def check_order(model: Model) -> Model:
        for low, high in pairs:
            low_value, high_value = getattr(model, low), getattr(model, high)
            if low_value is not None and high_value is not None and high_value <= low_value:
                raise ValueError(
                    f"{high} ({high_value:g}) must be greater than {low} ({low_value:g})"
                )
        return model

    return {"check_order": model_validator(mode="after")(check_order)}


def _register[M: type[Model]](model: M) -> M:
    """Make a generated model a name of this module, as a written class would be.

    pickle finds classes by module and name, and run workers receive their preset pickled.
    """
    if globals().setdefault(model.__name__, model) is not model:
        raise TypeError(f"two generated models are named {model.__name__}")
    return model


def _title(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))
