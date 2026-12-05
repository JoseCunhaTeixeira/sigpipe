from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from pydantic import Field, ValidationError, ValidationInfo, field_validator

from sigpipe.base.methods import parameters_model
from sigpipe.base.model import Model
from sigpipe.base.pipeline import Pipeline


class Transformer[InputT, OutputT](Model, ABC):
    """One step of a pipeline: a model of its settings, checked when it is built; `transform`
    runs it on a sequence of data."""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def transform(self, data: Sequence[InputT]) -> Sequence[OutputT]:
        pass

    def __rshift__(self, other: Transformer[Any, Any] | Pipeline) -> Pipeline:
        return Pipeline([self]) >> other

    @staticmethod
    def validate_sequence(data: object, *expected_types: type) -> None:
        """Raise unless `data` is a non-empty Sequence containing only the given types."""
        if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
            raise TypeError(f"Expected Sequence, got {type(data).__name__}")

        if len(data) == 0:
            raise ValueError("Empty input sequence")

        if expected_types and not all(isinstance(item, expected_types) for item in data):
            names = " or ".join(t.__name__ for t in expected_types)
            raise TypeError(f"All elements must be {names}")

    @staticmethod
    def validate_homogeneous_sequence(data: object) -> None:
        """Raise unless `data` is a non-empty Sequence whose elements all share the same type."""
        if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
            raise TypeError(f"Expected Sequence, got {type(data).__name__}")

        if len(data) == 0:
            raise ValueError("Empty input sequence")

        if not all(isinstance(x, type(data[0])) for x in data):
            raise TypeError("All elements must have the same type")


class MethodTransformer[InputT, OutputT](Transformer[InputT, OutputT]):
    """A transformer that runs one method of a registry with its parameters, e.g.
    `Filter(method="iir", params={"fmin": 5.0, "fmax": 50.0})`. Both are checked when it is
    built, the parameters against the method's signature (a transformer taking several kinds of
    data has a registry for each: they fit the method of either), and reach the method as given.
    "none" passes the data on."""

    METHODS: ClassVar[tuple[Mapping[str, Callable[..., Any]], ...]]
    # The parameters the transformer gives the method itself, beside the data.
    GIVEN: ClassVar[frozenset[str]] = frozenset()

    method: str
    params: dict[str, Any] = Field(default_factory=dict, validate_default=True)

    @field_validator("method")
    @classmethod
    def _known(cls, method: str) -> str:
        known = sorted({name for methods in cls.METHODS for name in methods})
        if method != "none" and method not in known:
            raise ValueError(f"unknown method '{method}' (methods: none, {', '.join(known)})")
        return method

    @field_validator("params")
    @classmethod
    def _fit(cls, params: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
        method = info.data.get("method")
        if method is None:  # refused itself
            return params
        refused: ValidationError | None = None
        for function in (methods[method] for methods in cls.METHODS if method in methods):
            try:
                parameters_model(function, cls.GIVEN).model_validate(params)
            except ValidationError as error:
                refused = error
            else:
                return params
        if refused is not None:
            # Raised here, pydantic places its problems under `params`.
            raise refused
        return params

    def function(
        self, methods: Mapping[str, Callable[..., Any]] | None = None
    ) -> Callable[..., Any]:
        """The method's function in `methods`, the transformer's registry for the data at hand
        (its only one by default)."""
        registry = self.METHODS[0] if methods is None else methods
        if self.method not in registry:
            raise ValueError(
                f"{self.name} has no method '{self.method}' for this data "
                f"(methods: {', '.join(registry)})"
            )
        return registry[self.method]
