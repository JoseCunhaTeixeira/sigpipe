"""A transformer, one step of processing, and a pipeline, transformers run one after the
other."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, ClassVar

from pydantic import Field, SerializeAsAny, ValidationInfo, field_validator

from sigpipe.base.methods import refused_parameters
from sigpipe.objects.model import Model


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
        return Pipeline(steps=[self]) >> other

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
    `Filter(method="iir", params={"min_frequency": 5.0, "max_frequency": 50.0})`. Both are
    checked when it is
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
        problems: list[str] = []
        for methods in cls.METHODS:
            if method in methods:
                problems = refused_parameters(methods[method], params, cls.GIVEN)
                if not problems:
                    return params
        if problems:
            raise ValueError(" ".join(problems))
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


class Pipeline(Model):
    """Transformers run one after the other, each on what the one before gave; composed with
    `>>`. A model like its steps: written out, a pipeline is its config (transformers/config.py).
    """

    # pydantic checks a parametrized Transformer[Any, Any] as a class of its own, which no step is.
    steps: list[SerializeAsAny[Transformer]]  # pyright: ignore[reportMissingTypeArgument]

    def __rshift__(self, other: Transformer[Any, Any] | Pipeline) -> Pipeline:
        added = other.steps if isinstance(other, Pipeline) else [other]
        return Pipeline(steps=[*self.steps, *added])

    def __repr__(self) -> str:
        return " >> ".join(step.name for step in self.steps)

    def run(
        self,
        data: Any = None,  # noqa: ANN401
        save_log: bool = False,
        show_log: bool = True,
    ) -> Any:  # noqa: ANN401

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        log_path = Path("logs") / f"{timestamp}.log"
        if save_log:
            log_path.parent.mkdir(exist_ok=True)
        logger = self._create_logger(log_path, save_log)

        if show_log:
            logger.info("=" * 80)
            logger.info("Pipeline started")
            logger.info("Pipeline: %s", self)

        total_start = perf_counter()

        for i, step in enumerate(self.steps):
            if show_log:
                logger.info(
                    "[%d/%d] Running %s",
                    i + 1,
                    len(self.steps),
                    step.name,
                )

            start = perf_counter()

            try:
                data = step.transform(data)

                duration = perf_counter() - start

                if show_log:
                    logger.info(
                        "%s completed in %.2f s",
                        step.name,
                        duration,
                    )

            except Exception:
                if show_log:
                    logger.exception(
                        "%s failed",
                        step.name,
                    )
                raise

        total_duration = perf_counter() - total_start

        if show_log:
            logger.info(
                "Pipeline completed in %.2f s",
                total_duration,
            )

            logger.info("=" * 80)

        return data

    @staticmethod
    def _create_logger(log_path: Path, save_log: bool = True) -> logging.Logger:

        logger = logging.getLogger("pipeline")

        logger.handlers.clear()

        logger.setLevel(logging.INFO)

        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(console_handler)

        if save_log:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger
