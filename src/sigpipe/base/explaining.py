"""Validation errors rewritten for whoever wrote the values: one line per problem, saying what to
write instead. A field with a choice of kinds (a union of models tagged by one of their keys: a
method, a mode, a kind) is explained by its tag's key, its tag left out of the path."""

import difflib
import json
import typing
from typing import Any, Literal

from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo
from pydantic_core import ErrorDetails

_BOUNDS = {
    "greater_than": (">", "gt"),
    "greater_than_equal": (">=", "ge"),
    "less_than": ("<", "lt"),
    "less_than_equal": ("<=", "le"),
}
_TYPES = {
    "int_parsing": "an integer",
    "int_from_float": "an integer",
    "int_type": "an integer",
    "float_parsing": "a number",
    "float_type": "a number",
    "bool_parsing": "true or false",
    "bool_type": "true or false",
    "string_type": "a string",
    "list_type": "a list",
    "tuple_type": "a list",
}
_NOT_AN_OBJECT = {"model_type", "model_attributes_type", "dict_type"}


def explain_errors(error: ValidationError, model: type[BaseModel], prefix: str = "") -> list[str]:
    """`error`, raised while validating values as a `model`: one line per problem, each path
    starting with `prefix`."""
    return [explain_error(details, model, prefix) for details in error.errors()]


def explain_error(details: ErrorDetails, root: type[BaseModel], prefix: str = "") -> str:
    """One problem of a validation as `root`, its path starting with `prefix`."""
    relative, parent = locate(root, details["loc"])
    path = ".".join(part for part in (prefix, relative) if part)
    key = relative.rpartition(".")[2]
    # An item of a list (`vs_layers[0]`) is described by its list's field.
    field = parent.model_fields.get(key.partition("[")[0]) if parent is not None else None
    context: dict[str, Any] = details.get("ctx", {})
    kind = details["type"]
    got = _show(details["input"])
    said = f"{path}: " if path else ""

    if kind == "extra_forbidden":
        allowed = keys(parent) if parent is not None else []
        if not allowed and parent is not None:
            tags = [
                (name, one.default)
                for name, one in parent.model_fields.items()
                if _is_tag(one.annotation)
            ]
            taker = f"{tags[0][0]} '{tags[0][1]}'" if tags else "it"
            return f"{said}unknown parameter; {taker} takes no parameters."
        return (
            f"{said}unknown parameter. Allowed: {', '.join(allowed)}.{did_you_mean(key, allowed)}"
        )
    tag_key, choices = _choices(field)
    if kind == "union_tag_not_found":
        tag_key = tag_key or str(context.get("discriminator", "")).strip("'")
        return f'{said}missing "{tag_key}".{_contents(field)}'
    if kind == "union_tag_invalid" and choices:
        tag = str(context["tag"])
        return (
            f"{path}.{tag_key}: unknown {tag_key} '{tag}'. Allowed: {', '.join(choices)}."
            f"{did_you_mean(tag, list(choices))}"
        )
    if kind in _BOUNDS:
        sign, bound = _BOUNDS[kind]
        return f"{said}must be {sign} {context[bound]:g} (got {got})."
    if kind in _TYPES:
        return f"{said}must be {_TYPES[kind]} (got {got})."
    if kind in _NOT_AN_OBJECT:
        return f"{said}must be an object (got {got}).{_contents(field)}"
    if kind == "missing":
        return f"{said}required."
    if kind == "value_error":
        message = details["msg"].removeprefix("Value error, ")
        return f"{said}{message}" + ("" if message.endswith((".", "?")) else ".")
    return f"{said}{details['msg']}."


def keys(model: type[BaseModel]) -> list[str]:
    """The keys a writer may set in `model`: its fields but its tags (a field of one literal
    value, as a method's name in a union of methods, which is listed as a method)."""
    return [name for name, field in model.model_fields.items() if not _is_tag(field.annotation)]


def locate(root: type[BaseModel], loc: tuple[int | str, ...]) -> tuple[str, type[BaseModel] | None]:
    """The path as its writer wrote it, and the model its last key belongs to.

    pydantic's locations include the tag of a field with a choice of kinds (`filtering.iir.fmaxx`,
    the method iir); the writer never wrote that part, so it is left out of the path. An item of
    a list is written `vs_layers[0]`.
    """
    names: list[str] = []
    owner: type[BaseModel] | None = root
    parent: type[BaseModel] | None = root
    items: type[BaseModel] | None = None  # after a list of models: the model of its items
    index = 0
    while index < len(loc):
        part = loc[index]
        index += 1
        if isinstance(part, int) and names:
            names[-1] += f"[{part}]"
            owner, items = items, None
            continue
        key = str(part)
        names.append(key)
        parent = owner
        field = owner.model_fields.get(key) if owner is not None else None
        _, choices = _choices(field)
        items = _items(field.annotation) if field is not None else None
        if index < len(loc) and loc[index] in choices:
            owner = choices[str(loc[index])]
            index += 1
        elif field is not None and _is_model(field.annotation):
            owner = field.annotation
        else:
            owner = None
    return ".".join(names), parent


def did_you_mean(word: str, options: list[str]) -> str:
    matches = difflib.get_close_matches(word, options, n=1, cutoff=0.6)
    return f" Did you mean {matches[0]}?" if matches else ""


def _choices(field: FieldInfo | None) -> tuple[str, dict[str, type[BaseModel]]]:
    """A field with a choice of kinds: its tag's key (its discriminator; `method` for a union of
    methods without one) and its models by tag; ("", {}) for any other field."""
    if field is None:
        return "", {}
    key = field.discriminator if isinstance(field.discriminator, str) else "method"
    choices = {
        member.model_fields[key].default: member
        for member in typing.get_args(field.annotation)
        if _is_model(member) and key in member.model_fields
    }
    return (key, choices) if choices else ("", {})


def _items(annotation: Any) -> type[BaseModel] | None:  # noqa: ANN401
    """The model of the items of a list or tuple of models; None for anything else."""
    if typing.get_origin(annotation) not in (list, tuple):
        return None
    members = {member for member in typing.get_args(annotation) if member is not Ellipsis}
    if len(members) != 1:
        return None
    (member,) = members
    return member if _is_model(member) else None


def _contents(field: Any) -> str:  # noqa: ANN401
    """What an object at `field` holds: its kinds (its methods, say), or its parameters (of each
    item, for a list)."""
    if field is None:
        return ""
    key, choices = _choices(field)
    if choices:
        return f" {key.capitalize()}s: {', '.join(choices)}."
    model = field.annotation if _is_model(field.annotation) else _items(field.annotation)
    if model is not None:
        return f" Parameters: {', '.join(keys(model))}."
    return ""


def _show(value: Any) -> str:  # noqa: ANN401
    text = json.dumps(value, default=repr) if isinstance(value, dict | list) else repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _is_model(annotation: Any) -> bool:  # noqa: ANN401
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _is_tag(annotation: Any) -> bool:  # noqa: ANN401
    return typing.get_origin(annotation) is Literal and len(typing.get_args(annotation)) == 1
