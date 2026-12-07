"""Processing presets: the one schema of the processing settings, for the active, passive and
passive-active modes.

The preset models are generated from sigpipe's functions and restricted to what the pipelines
use (stages.py). A preset is picked by name and a few of its values overridden (make_preset);
the preset is then fitted to a profile, which fills the
values derived from the data (resolve_preset).
"""

from .making import PRESETS, apply_overrides, make_preset
from .models import (
    ActivePreset,
    PassiveActivePreset,
    PassivePreset,
    Preset,
    PresetBase,
    PresetError,
)
from .resolving import IIR_MAX_FREQUENCY_NYQUIST_FRACTION, method_defaults, resolve_preset
from .schemas import override_schema, schema_size, without_titles
from .stages import ALL_STAGES, STAGES
from .values import stage_kwargs, transformer_kwargs

__all__ = [
    "ALL_STAGES",
    "IIR_MAX_FREQUENCY_NYQUIST_FRACTION",
    "PRESETS",
    "STAGES",
    "ActivePreset",
    "PassiveActivePreset",
    "PassivePreset",
    "Preset",
    "PresetBase",
    "PresetError",
    "apply_overrides",
    "make_preset",
    "method_defaults",
    "override_schema",
    "resolve_preset",
    "schema_size",
    "stage_kwargs",
    "transformer_kwargs",
    "without_titles",
]
