"""Validation errors rewritten for whoever wrote the values: one line per problem, saying what to
write instead. A field with a choice of kinds (a union of models tagged by one of their keys: a
method, a mode, a kind, a pipeline's step), or a list of such choices, is explained by its tag's
key, its tag left out of the path; a value off a field's choices (a literal's, an enum's) with
them."""

import difflib
import json
import types
import typing
from enum import Enum
from typing import Annotated, Any, Literal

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
    # An item of a list (`layers[0]`) is described by its list's field: its kinds, the items'.
    field = parent.model_fields.get(key.partition("[")[0]) if parent is not None else None
    item = key.endswith("]")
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
    tag_key, choices = _item_choices(field) if item else _choices(field)
    if kind == "union_tag_not_found":
        tag_key = tag_key or str(context.get("discriminator", "")).strip("'")
        return f'{said}missing "{tag_key}".{_contents(field)}'
    if kind == "union_tag_invalid" and choices:
        tag = str(context["tag"])
        return (
            f"{path}.{tag_key}: unknown {tag_key} '{tag}'. Allowed: {', '.join(choices)}."
            f"{did_you_mean(tag, list(choices))}"
        )
    if kind in ("literal_error", "enum") and (allowed := _allowed(field, item)):
        return (
            f"{said}must be one of {', '.join(allowed)} (got {got})."
            f"{did_you_mean(str(details['input']), allowed)}"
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

    pydantic's locations include the tag of a field with a choice of kinds
    (`steps.0.FilterIIR.max_frequency_hzz`, the step FilterIIR); the writer never wrote that part,
    so it is left out of the path. An item of a list is written `steps[0]`.
    """
    names: list[str] = []
    owner: type[BaseModel] | None = root
    parent: type[BaseModel] | None = root
    items: type[BaseModel] | None = None  # after a list of models: the model of its items
    kinds: dict[str, type[BaseModel]] = {}  # after a list of choices: its items' kinds by tag
    index = 0
    while index < len(loc):
        part = loc[index]
        index += 1
        if isinstance(part, int) and names:
            names[-1] += f"[{part}]"
            owner, items = items, None
            if index < len(loc) and loc[index] in kinds:
                owner = kinds[str(loc[index])]
                index += 1
            continue
        key = str(part)
        names.append(key)
        parent = owner
        field = owner.model_fields.get(key) if owner is not None else None
        _, choices = _choices(field)
        _, kinds = _item_choices(field)
        items = _items(field.annotation) if field is not None else None
        if index < len(loc) and loc[index] in choices:
            owner = choices[str(loc[index])]
            index += 1
        else:
            owner = _model(field.annotation) if field is not None else None
    return ".".join(names), parent


def did_you_mean(word: str, options: list[str]) -> str:
    matches = difflib.get_close_matches(word, options, n=1, cutoff=0.6)
    return f" Did you mean {matches[0]}?" if matches else ""


def _choices(field: FieldInfo | None) -> tuple[str, dict[str, type[BaseModel]]]:
    """A field with a choice of kinds: its tag's key (its discriminator; `method` for a union of
    methods without one) and its models by tag; ("", {}) for any other field."""
    if field is None:
        return "", {}
    return _tagged(field.annotation, field.discriminator)


def _item_choices(field: FieldInfo | None) -> tuple[str, dict[str, type[BaseModel]]]:
    """A list or tuple of choices of kinds (a pipeline's steps): its items' tag's key and their
    models by tag; ("", {}) for any other field."""
    if field is None or typing.get_origin(field.annotation) not in (list, tuple):
        return "", {}
    members = [one for one in typing.get_args(field.annotation) if one is not Ellipsis]
    if len(members) != 1 or typing.get_origin(members[0]) is not Annotated:
        return "", {}
    union, *metadata = typing.get_args(members[0])
    if isinstance(union, typing.TypeVar):  # an unparametrized generic's: its default
        union = union.__default__
    discriminators = [one.discriminator for one in metadata if isinstance(one, FieldInfo)]
    return _tagged(union, discriminators[0] if discriminators else None)


def _tagged(annotation: Any, discriminator: object) -> tuple[str, dict[str, type[BaseModel]]]:  # noqa: ANN401
    """A union's tag key and models by tag, as _choices says."""
    key = discriminator if isinstance(discriminator, str) else "method"
    choices = {
        member.model_fields[key].default: member
        for member in typing.get_args(annotation)
        if _is_model(member) and key in member.model_fields
    }
    return (key, choices) if choices else ("", {})


def _allowed(field: FieldInfo | None, item: bool) -> list[str]:
    """The values `field` allows (its items', for a list or tuple of one kind) where they are a
    literal's or an enum's; none for any other field."""
    annotation = field.annotation if field is not None else None
    if item:
        members = {one for one in typing.get_args(annotation) if one is not Ellipsis}
        annotation = members.pop() if len(members) == 1 else None
    return _values(annotation)


def _values(annotation: Any) -> list[str]:  # noqa: ANN401
    """The values of a literal or an enum, of an alias of one or of a union with one (None
    aside)."""
    if isinstance(annotation, typing.TypeAliasType):
        return _values(annotation.__value__)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return [str(member.value) for member in annotation]
    origin = typing.get_origin(annotation)
    if origin is Literal:
        return [str(value) for value in typing.get_args(annotation)]
    if origin in (typing.Union, types.UnionType):
        return [value for member in typing.get_args(annotation) for value in _values(member)]
    return []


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
    if not choices:
        key, choices = _item_choices(field)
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


def _model(annotation: Any) -> type[BaseModel] | None:  # noqa: ANN401
    """The model `annotation` is, or the one it may be where it may also be None; None for any
    other annotation."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        members = [one for one in typing.get_args(annotation) if one is not types.NoneType]
        annotation = members[0] if len(members) == 1 else None
    return annotation if _is_model(annotation) else None


def _is_tag(annotation: Any) -> bool:  # noqa: ANN401
    return typing.get_origin(annotation) is Literal and len(typing.get_args(annotation)) == 1
