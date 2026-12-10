"""A window's chains as its chains figure draws them (`Chains`): each series' trace and marginal
per chain, saved as JSON beside its inversion (`save`, `load`); made by
sigpipe.algorithms.inversion.dispersion.seismic.chains.

The series' names, in full with their units, each its quantity then where it is: Vs at a depth
(depth_series), a layer's Vs and thickness (layer_shear_velocity_series, layer_thickness_series;
the layers from 1, the top), the number of layers (LAYER_COUNT) and the noise factor
(NOISE_FACTOR)."""

from sigpipe.objects.model import Model

DEPTH_SERIES_PREFIX = "shear_velocity_m_per_s_at_"
LAYER_SHEAR_VELOCITY_PREFIX = "shear_velocity_m_per_s_of_layer_"
LAYER_THICKNESS_PREFIX = "thickness_m_of_layer_"
LAYER_COUNT = "layer_count"
NOISE_FACTOR = "noise_factor"


def depth_series(depth_m: float) -> str:
    """The series of Vs at `depth_m` (m): "shear_velocity_m_per_s_at_2.5_m"."""
    return f"{DEPTH_SERIES_PREFIX}{depth_m:g}_m"


def depth_of(name: str) -> float:
    """The depth (m) of a series of Vs at a depth (depth_series'): 2.5 for
    "shear_velocity_m_per_s_at_2.5_m"."""
    return float(name.removeprefix(DEPTH_SERIES_PREFIX).removesuffix("_m"))


def layer_shear_velocity_series(place: int) -> str:
    """The series of layer `place`'s Vs (from 1, the top): "shear_velocity_m_per_s_of_layer_1"."""
    return f"{LAYER_SHEAR_VELOCITY_PREFIX}{place}"


def layer_thickness_series(place: int) -> str:
    """The series of layer `place`'s thickness (from 1, the top): "thickness_m_of_layer_1"."""
    return f"{LAYER_THICKNESS_PREFIX}{place}"


class ChainTraces(Model):
    """A series' samples along each chain, every `sample_step`-th kept: a row of `values` a
    chain."""

    parameter: str
    sample_step: int
    values: tuple[tuple[float, ...], ...]


class Marginal(Model):
    """A series' samples per chain in bins of equal width between its prior's bounds
    (`min_value` and `max_value`): a row of `counts` a chain."""

    parameter: str
    min_value: float
    max_value: float
    counts: tuple[tuple[int, ...], ...]


class Chains(Model):
    """A window's chains as its chains figure draws them: each series' trace and marginal per
    chain, in series_order."""

    traces: tuple[ChainTraces, ...]
    marginals: tuple[Marginal, ...]
