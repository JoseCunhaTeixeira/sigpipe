"""A preset's values as the transformers running its stages take them."""

from typing import Any

from sigpipe.algorithms.presets.models import ActivePreset, PassivePreset
from sigpipe.algorithms.presets.stages import ALL_STAGES


def stage_kwargs(preset: ActivePreset | PassivePreset, stage: str) -> dict[str, Any]:
    """The values of `stage` of `preset`: its method, where it offers a choice, and its
    parameters.

    Values derived from the profile must have been filled in by resolve_preset: a None left over
    would otherwise reach sigpipe as a missing argument, deep inside a run. The others may be
    None, sigpipe's own "none" (a bound left out).
    """
    kwargs: dict[str, Any] = getattr(preset, stage).model_dump()
    definition = ALL_STAGES[stage]
    method = kwargs.get("method") or next(iter(definition.functions))
    derived = {
        name
        for name, parameter in definition.parameters.get(method, {}).items()
        if parameter.derived
    }
    if missing := [name for name, value in kwargs.items() if value is None and name in derived]:
        raise ValueError(
            f"{stage}.{missing[0]} is not set: resolve the preset against its profile "
            "(sigpipe.algorithms.presets.resolve_preset) before building pipelines."
        )
    return kwargs


def transformer_kwargs(
    preset: ActivePreset | PassivePreset, stage: str, **fixed: object
) -> dict[str, Any]:
    """The keyword arguments of the transformer running `stage` of `preset`: its method, where
    the stage offers a choice, and its parameters (stage_kwargs), with `fixed`, those the
    pipeline sets itself."""
    values = stage_kwargs(preset, stage)
    method = values.pop("method", None)
    kwargs: dict[str, Any] = {"params": values | fixed}
    return kwargs if method is None else kwargs | {"method": method}
