"""Overrides of a preset explained to their sender: objects/explaining.py's lines, and what only a
preset says (a stage of another preset, its mode set by its name)."""

from collections.abc import Mapping

from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails

from sigpipe.objects.explaining import did_you_mean, explain_error, keys


def explain(error: ValidationError, name: str, presets: Mapping[str, type[BaseModel]]) -> str:
    """`error`, raised while validating overrides for preset `name`, as its sender reads it."""
    lines = [
        _preset_line(details, name, presets) or explain_error(details, presets[name])
        for details in error.errors()
    ]
    return f"Invalid overrides for preset '{name}':\n" + "\n".join(f"- {line}" for line in lines)


def _preset_line(
    details: ErrorDetails, name: str, presets: Mapping[str, type[BaseModel]]
) -> str | None:
    """What only a preset says of a key at its top: a stage of other presets, or of none, or its
    mode, set by its name. None for anything else."""
    if len(details["loc"]) != 1:
        return None
    key = str(details["loc"][0])
    preset = presets[name]
    if details["type"] == "literal_error" and key == "mode":
        mode = preset.model_fields["mode"].default
        return f"mode: set by the preset name ('{mode}'); leave it out."
    if details["type"] != "extra_forbidden":
        return None
    stages = keys(preset)
    if owners := [other for other, model in presets.items() if key in model.model_fields]:
        return (
            f"{key}: not a stage of preset '{name}', only of {', '.join(owners)}. "
            f"Stages: {', '.join(stages)}."
        )
    return f"{key}: unknown stage. Allowed: {', '.join(stages)}.{did_you_mean(key, stages)}"
