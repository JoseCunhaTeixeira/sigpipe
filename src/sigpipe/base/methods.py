"""What a method of a registry takes from its caller's settings: its parameters, read from its
signature, and a model that checks them."""

import functools
import inspect
import typing
from collections.abc import Callable
from typing import Any

from pydantic import ConfigDict, ValidationError, create_model

from sigpipe.objects.explaining import explain_errors
from sigpipe.objects.model import Model

# Parameters that carry no value to describe: the data (or self), and **params.
_SKIPPED_KINDS = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}


class _Open(Model):
    """The parameters of a method that takes any keyword (**params) besides its own."""

    model_config = ConfigDict(extra="allow")


def method_parameters(
    function: Callable[..., object], given: frozenset[str] = frozenset()
) -> list[inspect.Parameter]:
    """The parameters `function` takes from its caller's settings: every one but its first (the
    data) and those its caller gives itself (`given`), each with its annotation resolved."""
    hints = typing.get_type_hints(function)
    return [
        parameter.replace(annotation=hints.get(parameter.name, Any))
        for parameter in list(inspect.signature(function).parameters.values())[1:]
        if parameter.kind not in _SKIPPED_KINDS and parameter.name not in given
    ]


def takes_any_keyword(function: Callable[..., object]) -> bool:
    """Whether `function` takes keywords beyond its own parameters (**params)."""
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in inspect.signature(function).parameters.values()
    )


@functools.cache
def parameters_model(
    function: Callable[..., object], given: frozenset[str] = frozenset()
) -> type[Model]:
    """A model of `function`'s parameters (method_parameters): a value of the wrong type, a
    required one missing or an unknown name is refused, as the function itself would."""
    fields: dict[str, Any] = {
        parameter.name: (
            parameter.annotation,
            ... if parameter.default is inspect.Parameter.empty else parameter.default,
        )
        for parameter in method_parameters(function, given)
    }
    base = _Open if takes_any_keyword(function) else Model
    return create_model(f"{function.__name__}_parameters", __base__=base, **fields)


def refused_parameters(
    function: Callable[..., object], params: dict[str, Any], given: frozenset[str] = frozenset()
) -> list[str]:
    """What is wrong with `params` as `function`'s parameters, one line per problem (none: they
    fit). They are checked, not converted: they reach the function as given."""
    model = parameters_model(function, given)
    try:
        model.model_validate(params)
    except ValidationError as error:
        return explain_errors(error, model)
    return []
