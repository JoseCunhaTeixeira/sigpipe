"""What an inversion's chains sampled, as its chains and marginals figures draw them: each series
(Vs at the depths watched, the layers' own values, the number of layers, the noise factor), its
prior's bounds, and the chains made of them (`Chains`, sigpipe.objects.inversion.chains)."""

from collections.abc import Iterable, Sequence

import numpy as np

from sigpipe.algorithms.inversion.dispersion.seismic.curves import NOISE_BOUNDS
from sigpipe.algorithms.inversion.dispersion.seismic.posterior import sampled_values
from sigpipe.objects.inversion.chains import Chains, ChainTraces, Marginal, depth_of
from sigpipe.objects.inversion.inversion import AnyPrior, FixedLayers, FreeLayers, InversionResult

MAX_TRACE_SAMPLE_COUNT = 400  # the most samples of a chain its trace keeps
MARGINAL_BIN_COUNT = 40  # a marginal's bins between its prior's bounds


def chain_series(result: InversionResult, watched: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """What `result`'s chains sampled, one value per kept model (chain after chain), in
    series_order: Vs at the depths watched (`watched`: "vs@2.5m", ...: measuring's), the layers'
    own values when given (a value fixed left out), the number of layers, the noise factor."""
    kept_models, prior = result.kept_models, result.prior
    series: dict[str, np.ndarray] = {}
    if watched:
        shear_velocities_m_per_s = kept_models.at(np.array([depth_of(name) for name in watched]))
        series = {name: shear_velocities_m_per_s[:, j] for j, name in enumerate(watched)}
    fixed = prior.fixed_values()
    series |= {
        name: values
        for name, values in sampled_values(kept_models, prior).items()
        if name not in fixed
    }
    return dict(sorted(series.items(), key=lambda item: series_order(item[0])))


def series_order(name: str) -> tuple[int, float]:
    """Vs at depths from the top, the layers' Vs then thicknesses from the top, the number of
    layers, the noise factor."""
    if name.startswith("vs@"):
        return 0, depth_of(name)
    if name.startswith("vs"):
        return 1, float(name.removeprefix("vs") or 0)
    if name.startswith("thick"):
        return 2, float(name.removeprefix("thick") or 0)
    return (3, 0.0) if name == "layers" else (4, 0.0)


def series_priors(prior: AnyPrior, names: Iterable[str]) -> dict[str, tuple[float, float]]:
    """Each series' prior bounds, by name: a layer's own; Vs at a depth, the widest any layer
    allows; the number of layers, 1 to the most allowed; the noise factor's. A value fixed has
    none."""
    own: dict[str, tuple[float, float]] = {}
    if isinstance(prior, FixedLayers):
        shear_velocity_range_m_per_s = (
            min(layer.min_shear_velocity_m_per_s for layer in prior.layers),
            max(layer.max_shear_velocity_m_per_s for layer in prior.layers),
        )
        layers = (float(len(prior.layers)), float(len(prior.layers)))
        own = {
            f"vs{place}": (layer.min_shear_velocity_m_per_s, layer.max_shear_velocity_m_per_s)
            for place, layer in enumerate(prior.layers, 1)
        } | {
            f"thick{place}": layer.thickness_bounds_m
            for place, layer in enumerate(prior.layers[:-1], 1)
        }
    else:
        shear_velocity_range_m_per_s = (
            prior.min_shear_velocity_m_per_s or 0.0,
            prior.max_shear_velocity_m_per_s or 0.0,
        )
        layers = (1.0, float(prior.max_layer_count))
    fixed = prior.fixed_values()
    found: dict[str, tuple[float, float]] = {}
    for name in names:
        if name.startswith("vs@"):
            found[name] = shear_velocity_range_m_per_s
        elif name == "layers":
            found[name] = layers
        elif name == "noise":
            found[name] = NOISE_BOUNDS
        elif name in own and name not in fixed:
            found[name] = own[name]
    return found


def marginals(result: InversionResult) -> dict[str, np.ndarray]:
    """What the marginals figure shows of `result`, one value per kept model, by series name
    (series_order's): each sampled value of the fixed layering; the number of layers and the Vs
    at three depths, from the shallowest interface allowed to the deepest, when the data chose
    the layers; the noise factor. A value the same in every model has no density: left out."""
    prior = result.prior
    samples = sampled_values(result.kept_models, prior)
    shown: dict[str, np.ndarray] = {}
    for name, values in samples.items():
        if (name.startswith("vs") and name[2:].isdigit()) or (
            name.startswith("thick") and name[5:].isdigit()
        ):
            shown[name] = values
    if "layers" in samples and isinstance(prior, FreeLayers):
        shown["layers"] = samples["layers"]
        top_depth_m, bottom_depth_m = prior.min_depth_m, prior.max_depth_m
        if top_depth_m and bottom_depth_m:
            depths_m = np.round(np.geomspace(top_depth_m, bottom_depth_m, 3), 1)
            shear_velocities_m_per_s = result.kept_models.at(depths_m)
            shown |= {
                f"vs@{depth_m:g}m": shear_velocities_m_per_s[:, i]
                for i, depth_m in enumerate(depths_m)
            }
    if "noise" in samples:
        shown["noise"] = samples["noise"]
    return {name: values for name, values in shown.items() if np.ptp(values) > 0}


def inversion_chains(result: InversionResult, watched: Sequence[str]) -> Chains:
    """The chains of `result`, an inversion, as its chains figure draws them (chain_series, Vs at
    the depths `watched` included): each chain's trace of each series, every sample_step-th sample
    (at most MAX_TRACE_SAMPLE_COUNT, to 3 decimals), and its marginal of each series whose prior
    spans."""
    series = chain_series(result, watched)
    per_chain = {name: result.kept_models.per_chain(values) for name, values in series.items()}
    traces: list[ChainTraces] = []
    for name, chains in per_chain.items():
        step = max(1, -(-chains.shape[1] // MAX_TRACE_SAMPLE_COUNT))
        kept = tuple(tuple(round(float(value), 3) for value in chain[::step]) for chain in chains)
        traces.append(ChainTraces(parameter=name, sample_step=step, values=kept))
    histograms = tuple(
        Marginal(
            parameter=name,
            min_value=low,
            max_value=high,
            counts=tuple(
                tuple(
                    int(count)
                    for count in np.histogram(chain, bins=MARGINAL_BIN_COUNT, range=(low, high))[0]
                )
                for chain in per_chain[name]
            ),
        )
        for name, (low, high) in series_priors(result.prior, series).items()
        if high > low
    )
    return Chains(traces=tuple(traces), marginals=histograms)
