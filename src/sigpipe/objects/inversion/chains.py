"""A window's chains as its chains figure draws them (`Chains`): each series' trace and marginal
per chain, saved as JSON beside its inversion (`save`, `load`); made by
sigpipe.algorithms.inversion.dispersion.seismic.chains."""

from sigpipe.objects.model import Model


def depth_of(name: str) -> float:
    """The depth of a series of Vs at a depth (watched_series'): "vs@2.5m" is 2.5."""
    return float(name.removeprefix("vs@").removesuffix("m"))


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
