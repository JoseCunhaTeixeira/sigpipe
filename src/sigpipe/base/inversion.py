import numpy as np
from pydantic import Field

from sigpipe.objects.inversion import AnyPrior, Sampling
from sigpipe.objects.model import Array, Model
from sigpipe.objects.velocity_model import VelocityModel

from ._repr import array_repr


class LayeredSamples(Model):
    """The kept models, chain after chain (as many from each), as layers: a row per model, its
    interfaces' depths then its layers' Vs top down, padded with NaN beyond its layers. The one
    form of both layerings' samples, fixed or chosen by the data."""

    depths: Array  # (models, most layers - 1) m
    vs: Array  # (models, most layers) m/s, the half-space the last value of a row
    n_chains: int

    @property
    def layers(self) -> np.ndarray:
        """Each model's layers, the half-space included."""
        return np.sum(~np.isnan(self.vs), axis=1)

    def model(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """One model's interfaces' depths and layers' Vs."""
        vs = self.vs[index]
        depths = self.depths[index]
        return depths[~np.isnan(depths)], vs[~np.isnan(vs)]

    def at(self, depths: np.ndarray) -> np.ndarray:
        """Every model's Vs at `depths` (models x depths); a depth on an interface belongs to the
        layer below."""
        depths = np.asarray(depths)
        # The interfaces at or above each depth; the padding (NaN) never is.
        interfaces = np.nan_to_num(self.depths, nan=np.inf)
        above = np.sum(interfaces[:, None, :] <= depths[None, :, None], axis=2)
        return np.take_along_axis(self.vs, above, axis=1)

    def per_chain(self, values: np.ndarray) -> np.ndarray:
        """`values` (one per model, or models x anything) split by chain: chains x models x ..."""
        per = values.shape[0] // self.n_chains
        return values[: per * self.n_chains].reshape(self.n_chains, per, *values.shape[1:])


class InversionResult(Model):
    best: VelocityModel
    smooth_best: VelocityModel
    median: VelocityModel
    smooth_median: VelocityModel
    ensemble: VelocityModel
    n_layers: int
    """The median model's layers, the half-space included."""
    samples: dict[str, Array]
    """Each kept model's named values, for diagnostics such as marginal plots: the fixed
    layering's own (vs1, ..., thick1, ...), the layers' count ("layers") and the noise factor
    ("noise")."""
    misfits: Array
    """Per-sample RMS misfit (m/s), same ordering/length as the arrays in `samples`."""
    predicted_velocities: tuple[Array, ...]
    """Each inverted curve's velocities (m/s) as the kept models predict them, in the curves'
    order: a row per kept model (NaN where its mode does not exist), a column per frequency of
    the curve, in its order; for diagnostics such as the fit's percentile band."""
    log: str
    """How the chains ran, in words."""
    profiles: LayeredSamples | None = None
    """Every kept model as layers, chain after chain."""
    steps: dict[str, float] = Field(default_factory=dict)
    """Each sampled parameter's typical move (vs1, ..., thick1, ...), in the fixed layering; each
    move's step after the burn-in (vs, interface, noise, shift, stretch, in the logarithm of the
    values moved) when the data chose the layers."""
    tuning: tuple[tuple[float, float], ...] = ()
    """Each trial run's step factor and acceptance rate (%): runs saved by older versions."""
    acceptance: tuple[float, ...] = ()
    """Each chain's acceptance rate over the run (%), the burn-in included."""
    moves: dict[str, float] = Field(default_factory=dict)
    """When the data chose the layers: each move's acceptance rate (%), the chains' median."""
    exchanges: float | None = None
    """When the data chose the layers: the exchanges between tempered copies accepted (%), the
    chains' median."""
    prior: AnyPrior
    """The prior as the chains ran it: the free layering's bounds found from the curves."""
    sampling: Sampling

    def __repr__(self) -> str:
        samples_repr = ", ".join(f"{k!r}: {array_repr(v)}" for k, v in self.samples.items())
        predicted_repr = ", ".join(array_repr(values) for values in self.predicted_velocities)
        return (
            f"InversionResult(best={self.best!r}, smooth_best={self.smooth_best!r}, "
            f"median={self.median!r}, smooth_median={self.smooth_median!r}, "
            f"ensemble={self.ensemble!r}, n_layers={self.n_layers!r}, samples={{{samples_repr}}}, "
            f"misfits={array_repr(self.misfits)}, predicted_velocities=({predicted_repr}), "
            f"log={self.log!r}, "
            f"steps={self.steps!r}, tuning={self.tuning!r}, "
            f"acceptance={self.acceptance!r})"
        )
