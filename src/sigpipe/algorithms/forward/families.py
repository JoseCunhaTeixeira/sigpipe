"""Grounds drawn at random for synthetic lines: layered grounds drawn from their families, and a
line's ground along its length (unchanged, or varying smoothly, with a fault or a channel in it or
not). Every draw comes from the numpy Generator it is given, in the order the old generator drew
them: a seed gives the same grounds."""

import math
from collections.abc import Sequence
from enum import StrEnum
from itertools import pairwise

import numpy as np

from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import (
    Curve,
    LateralChange,
    LineGround,
    Term,
    Variation,
    deeper_layers,
)
from sigpipe.objects.grounds.velocity_model import HALF_SPACE_THICKNESS_M, VelocityModel

# The frequencies (Hz) at which a drawn ground's fundamental mode must exist.
GRID_FREQUENCIES_HZ = np.arange(1.0, 120.5, 0.5)
GRID_FREQUENCIES_HZ.flags.writeable = False  # one array that every module shares
# A line shorter (m) has no room for a change inside it.
MIN_LINE_LENGTH_M = 10.0
# What the families share: a layer's Vp/Vs ratio and density (kg/m³), its thickness (m) where the
# family says nothing, and a gradient's factors from one layer's shear velocity to the next.
_VP_VS = (1.7, 3.5)
_DENSITY_KG_PER_M3 = (1_600.0, 2_200.0)
_LAYER_M = (1.0, 6.0)
_STEP = (1.15, 1.5)
# A channel's lens: the factors its layers' shear and compressional velocities take from the
# ground it cuts into.
_LENS = (0.5, 0.85)
# A varying line: its layers' thickness within 1.5 times or 1/1.5 of the ground's and their
# velocities within 1.25 times or 1/1.25, over wavelengths of 10 to 80 m; each curve the sum of a
# part all the layers share and a part of its own, of TERMS sinusoids each; each layer's density
# its own. The deeper layers (the nearer half of those
# above the half-space, one at least) change by a strength each line draws, uniform from 0 to 1:
# their bounds from those to 3 times in thickness and 1.6 times in velocity, log-linearly, so that
# some lines change gently along their length and others strongly. A
# varying line's deeper layers also thicken or thin from one end to the other (a dipping bedrock),
# by up to TREND times, log-uniform from 1: the velocities stay, so no layer swaps its order.
_THICKNESS_FACTOR = 1.5
_VELOCITY_FACTOR = 1.25
_DEEP_THICKNESS_FACTOR = 3.0
_DEEP_VELOCITY_FACTOR = 1.6
_TREND = 4.0
_WAVELENGTH_M = (10.0, 80.0)
_TERMS = 3
_SHARED = (0.3, 0.7)


class Family(StrEnum):
    """The kinds of ground a line's grounds are drawn from."""

    GRADIENT = "gradient"  # Vs rising layer by layer with depth
    STEPS = "steps"  # a few layers, each much stiffer than the one above
    INVERSION = "inversion"  # a soft layer under a stiffer one
    STIFF_CRUST = "stiff_crust"  # a stiff crust over soft soil
    THIN_LAYERS = "thin_layers"  # thin layers alternately stiffer and softer than their trend
    SHALLOW_BEDROCK = "shallow_bedrock"  # soft soil over bedrock a few metres down
    DEEP_BEDROCK = "deep_bedrock"  # a gradient over bedrock tens of metres down


# The half-space's Vs (m/s) of each family, lowest and highest.
_HALF_SPACE_SHEAR_VELOCITY_M_PER_S = {
    Family.GRADIENT: (400.0, 1_200.0),
    Family.STEPS: (500.0, 1_500.0),
    Family.INVERSION: (400.0, 1_000.0),
    Family.STIFF_CRUST: (400.0, 900.0),
    Family.THIN_LAYERS: (500.0, 500.0),
    Family.SHALLOW_BEDROCK: (800.0, 2_000.0),
    Family.DEEP_BEDROCK: (800.0, 2_000.0),
}

# The layers of each family above its half-space, fewest and most.
_LAYERS = {
    Family.GRADIENT: (4, 7),
    Family.STEPS: (2, 4),
    Family.INVERSION: (3, 3),
    Family.STIFF_CRUST: (2, 2),
    Family.THIN_LAYERS: (6, 10),
    Family.SHALLOW_BEDROCK: (1, 1),
    Family.DEEP_BEDROCK: (4, 7),
}


def draw_ground(
    family: Family, rng: np.random.Generator, layer_count: int | None = None
) -> VelocityModel:
    """A ground of `family`, drawn from `rng` again until its fundamental mode exists at every
    frequency of GRID_FREQUENCIES_HZ. `layer_count`, the half-space counted, fixes how many layers
    it has (within the family's range; None: drawn): a change along a line draws its second ground
    with the first's."""
    fewest, most = _LAYERS[family]
    if layer_count is not None and not fewest + 1 <= layer_count <= most + 1:
        raise ValueError(
            f"A {family.value} ground has {fewest + 1} to {most + 1} layers, got {layer_count}"
        )
    while True:
        upper_layer_count = (
            int(rng.integers(fewest, most + 1)) if layer_count is None else layer_count - 1
        )
        ground = _draw(family, rng, upper_layer_count)
        if _has_mode_0(ground):
            return ground


def _has_mode_0(ground: VelocityModel) -> bool:
    """Whether the fundamental mode of `ground` exists at every frequency of GRID_FREQUENCIES_HZ
    (the root search can miss it), below the half-space's Vs: a root at or above it is no wave
    trapped near the surface."""
    velocities_m_per_s = mode_velocities(
        ground,
        GRID_FREQUENCIES_HZ,
        wave_type="rayleigh",
        velocity_type="phase",
        mode_count=1,
    )[0]
    return bool((velocities_m_per_s < ground.shear_velocities_m_per_s[-1]).all())


def _draw(family: Family, rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """A ground of `family` drawn from `rng`, `upper_layer_count` layers above its half-space
    where the family leaves their number open."""
    match family:
        case Family.GRADIENT:
            return _gradient(rng, upper_layer_count)
        case Family.STEPS:
            return _steps(rng, upper_layer_count)
        case Family.INVERSION:
            return _inversion(rng)
        case Family.STIFF_CRUST:
            return _stiff_crust(rng)
        case Family.THIN_LAYERS:
            return _thin_layers(rng, upper_layer_count)
        case Family.SHALLOW_BEDROCK:
            return _shallow_bedrock(rng)
        case Family.DEEP_BEDROCK:
            return _deep_bedrock(rng, upper_layer_count)


def _gradient(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """`upper_layer_count` layers 1 to 6 m thick, the top's Vs 100 to 250 and each layer's, the
    half-space's too, 1.15 to 1.5 times the one above's; the half-space's 400 to 1200."""
    steps = [_STEP] * (upper_layer_count - 1)
    shear_velocities_m_per_s = _shear_velocities(
        rng, (100.0, 250.0), steps, (400.0, 1_200.0), _STEP
    )
    return _ground(rng.uniform(*_LAYER_M, upper_layer_count), shear_velocities_m_per_s, rng)


def _steps(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """`upper_layer_count` layers 1 to 6 m thick, the top's Vs 100 to 300 and each layer's, the
    half-space's too, 1.5 to 3 times the one above's; the half-space's 500 to 1500."""
    steps = [(1.5, 3.0)] * (upper_layer_count - 1)
    shear_velocities_m_per_s = _shear_velocities(
        rng, (100.0, 300.0), steps, (500.0, 1_500.0), (1.5, 3.0)
    )
    return _ground(rng.uniform(*_LAYER_M, upper_layer_count), shear_velocities_m_per_s, rng)


def _inversion(rng: np.random.Generator) -> VelocityModel:
    """A soft layer (Vs 100 to 250), a stiffer one (1.5 to 2.5 times it), a softer one (0.5 to 0.8
    times the stiff one), each 1 to 6 m thick, over a half-space of 400 to 1000 stiffer than the
    softer one."""
    steps = [(1.5, 2.5), (0.5, 0.8)]
    shear_velocities_m_per_s = _shear_velocities(
        rng, (100.0, 250.0), steps, (400.0, 1_000.0), (_STEP[0], math.inf)
    )
    return _ground(rng.uniform(*_LAYER_M, 3), shear_velocities_m_per_s, rng)


def _stiff_crust(rng: np.random.Generator) -> VelocityModel:
    """A crust 0.5 to 2 m thick (Vs 300 to 600) over soft soil 3 to 8 m thick (100 to 200), over
    a half-space of 400 to 900."""
    shear_velocities_m_per_s = rng.uniform((300.0, 100.0, 400.0), (600.0, 200.0, 900.0))
    return _ground(rng.uniform((0.5, 3.0), (2.0, 8.0)), shear_velocities_m_per_s, rng)


def _thin_layers(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """`upper_layer_count` layers 0.5 to 1.5 m thick, their Vs alternately 10 to 25 % above and
    below a trend rising from 150 at the top to 500 at the half-space, whose Vs it is."""
    count = upper_layer_count
    trend = np.linspace(150.0, 500.0, count + 1)
    swing = rng.uniform(0.10, 0.25, count) * rng.choice((-1.0, 1.0)) * (-1.0) ** np.arange(count)
    shear_velocities_m_per_s = np.append(trend[:count] * (1 + swing), trend[count])
    return _ground(rng.uniform(0.5, 1.5, count), shear_velocities_m_per_s, rng)


def _shallow_bedrock(rng: np.random.Generator) -> VelocityModel:
    """Soft soil (Vs 150 to 300) over bedrock (800 to 2000) 2 to 8 m down."""
    return _ground(rng.uniform(2.0, 8.0, 1), rng.uniform((150.0, 800.0), (300.0, 2_000.0)), rng)


def _deep_bedrock(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """A gradient of `upper_layer_count` layers (the top's Vs 100 to 250, each layer's 1.15 to
    1.5 times the one above's) over bedrock (800 to 2000, at least 1.15 times the last layer's)
    15 to 40 m down, the depth shared among the layers at random."""
    steps = [_STEP] * (upper_layer_count - 1)
    shear_velocities_m_per_s = _shear_velocities(
        rng, (100.0, 250.0), steps, (800.0, 2_000.0), (_STEP[0], math.inf)
    )
    share = rng.uniform(0.5, 1.5, upper_layer_count)
    return _ground(rng.uniform(15.0, 40.0) * share / share.sum(), shear_velocities_m_per_s, rng)


def _shear_velocities(
    rng: np.random.Generator,
    top_m_per_s: tuple[float, float],
    steps: Sequence[tuple[float, float]],
    half_space_m_per_s: tuple[float, float],
    jump: tuple[float, float],
) -> np.ndarray:
    """The shear velocities (m/s) of the layers from the surface down and the half-space's last:
    the top layer's drawn in `top_m_per_s`, each next layer's the one above's times a factor drawn
    in its own range of `steps`, the half-space's in `half_space_m_per_s` and between the bounds
    of `jump` times the last layer's. A column no half-space fits is drawn again."""
    lows, highs = np.array(steps).T
    while True:
        shear_velocities_m_per_s = rng.uniform(*top_m_per_s) * np.cumprod(
            [1.0, *rng.uniform(lows, highs)]
        )
        low = max(half_space_m_per_s[0], jump[0] * shear_velocities_m_per_s[-1])
        high = min(half_space_m_per_s[1], jump[1] * shear_velocities_m_per_s[-1])
        if low < high:
            return np.append(shear_velocities_m_per_s, rng.uniform(low, high))


def _ground(
    thicknesses_m: np.ndarray, shear_velocities_m_per_s: np.ndarray, rng: np.random.Generator
) -> VelocityModel:
    """The ground of layers `thicknesses_m` (m) over a half-space, `shear_velocities_m_per_s` (m/s)
    theirs and the half-space's last: each one's compressional velocity from a Vp/Vs ratio, and its
    density, drawn in their ranges."""
    ratio = rng.uniform(*_VP_VS, shear_velocities_m_per_s.size)
    return VelocityModel(
        thicknesses_m=np.array([*thicknesses_m.tolist(), HALF_SPACE_THICKNESS_M]),
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=ratio * shear_velocities_m_per_s,
        densities_kg_per_m3=rng.uniform(*_DENSITY_KG_PER_M3, shear_velocities_m_per_s.size),
        shear_velocity_stds_m_per_s=np.zeros(shear_velocities_m_per_s.size),
        # At a line's start: draw_line_ground places a second ground.
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    )


def draw_variation(
    layer_count: int, span_m: tuple[float, float], rng: np.random.Generator, *, trend: bool = False
) -> Variation:
    """The variation of a ground of `layer_count` layers (the half-space counted) along `span_m`
    (m), drawn from `rng`: first its strength, uniform from 0 to 1; then each layer's thickness
    within 1.5 times or 1/1.5 and its velocities within 1.25 times or 1/1.25, the deeper layers'
    bounds widened by the strength to up to 3 and 1.6 times (log-linearly), the amplitude of each
    curve a quarter of its bound to all of it, over wavelengths of 10 to 80 m (log-uniform); each
    curve 30 to 70 % a curve the layers share, the rest its own; with a `trend`, last, the deeper
    layers' thickening or thinning from one end to the other, 1 to 4 times (log-uniform)."""
    strength = float(rng.uniform(0.0, 1.0))
    deep = deeper_layers(layer_count)

    def bound(today: float, widest: float, layer: int) -> float:
        if layer not in deep:
            return today
        return math.exp(math.log(today) + strength * (math.log(widest) - math.log(today)))

    def terms() -> tuple[Term, ...]:
        wavelengths_m = np.exp(
            rng.uniform(math.log(_WAVELENGTH_M[0]), math.log(_WAVELENGTH_M[1]), _TERMS)
        )
        phases = rng.uniform(0.0, 2 * math.pi, _TERMS)
        weights = rng.uniform(0.5, 1.0, _TERMS)
        weights /= weights.sum()
        return tuple(zip(wavelengths_m.tolist(), phases.tolist(), weights.tolist(), strict=True))

    def curves(bounds: Sequence[float]) -> tuple[Curve, ...]:
        shared, share = terms(), float(rng.uniform(*_SHARED))
        drawn: list[Curve] = []
        for largest in bounds:
            amplitude = float(rng.uniform(0.25, 1.0)) * math.log(largest)
            mixed = tuple(
                (wavelength_m, phase, share * w) for wavelength_m, phase, w in shared
            ) + tuple((wavelength_m, phase, (1 - share) * w) for wavelength_m, phase, w in terms())
            drawn.append((amplitude, mixed))
        return tuple(drawn)

    thickness_bounds_m = [
        bound(_THICKNESS_FACTOR, _DEEP_THICKNESS_FACTOR, i) for i in range(layer_count - 1)
    ]
    velocity_bounds_m_per_s = [
        bound(_VELOCITY_FACTOR, _DEEP_VELOCITY_FACTOR, i) for i in range(layer_count)
    ]
    drawn = Variation(
        span_m=span_m,
        thickness_curves=curves(thickness_bounds_m),
        velocity_curves=curves(velocity_bounds_m_per_s),
        strength=strength,
    )
    if not trend:
        return drawn
    return drawn.replace(trend=float(rng.uniform(-math.log(_TREND), math.log(_TREND))))


def draw_line_ground(
    family: Family,
    change: LateralChange,
    length_m: float,
    rng: np.random.Generator,
    *,
    path_step_m: float = 1.0,
) -> LineGround:
    """The ground along a line `length_m` (m) long (at least MIN_LINE_LENGTH_M): a `family` ground
    at its start, changing as `change` says. The whole is drawn again until, in the ground at every
    point of the line's lattice (the positions `path_step_m` apart from its start, its end too;
    whole metres by default), the neighbouring layers' shear velocities keep the order of the
    ground varied there, the half-space's lies in its family's range, and the fundamental mode
    exists at every frequency of GRID_FREQUENCIES_HZ. A line whose paths are taken at a step is
    drawn with that step: mode 0 is guaranteed on GRID_FREQUENCIES_HZ at the lattice's points, not
    between them.

    - NONE: it does not (`right` is `left`, change_start_m = change_end_m = 0, no variation).
    - VARYING: a ground varying along the whole line (change_start_m = 0, change_end_m = its
      length), its deeper layers thickening or thinning from one end to the other too (the
      variation's trend).
    - FAULT: varying, the ground changing at change_start_m (= change_end_m), within the line's
      middle 60 % and at least 1 m from its ends, to another ground of the family with as many
      layers.
    - CHANNEL: varying, with a lens from change_start_m to change_end_m, 10 to 30 % of the line long
      within its middle 60 % (at least 1 m from its ends), of the same ground with the shear and
      compressional velocities of the layers above the half-space 0.5 to 0.85 times as much.

    The variation (`draw_variation`) is the line's over 0 to its length, its half-space's factor
    no wider than the family's range leaves room for."""
    if not length_m >= MIN_LINE_LENGTH_M:
        raise ValueError(f"A line must be at least {MIN_LINE_LENGTH_M:g} m long, got {length_m}")
    if not (math.isfinite(path_step_m) and path_step_m > 0):
        raise ValueError(f"path_step_m must be finite and > 0, got {path_step_m}")
    positions_m = [*np.arange(0.0, length_m, path_step_m).tolist(), length_m]
    while True:
        line = _draw_line(family, change, length_m, rng)
        if all(_keeps_its_family(line, family, position) for position in positions_m) and all(
            _has_mode_0(line.column(position)) for position in positions_m
        ):
            return line


def _keeps_its_family(line: LineGround, family: Family, position_m: float) -> bool:
    """Whether the ground under `position_m` of `line` keeps what makes it its family's: the
    neighbouring layers' shear velocities in the order of the ground the change puts there, and the
    half-space's in its family's range."""
    base_shear_velocities_m_per_s = line.base(position_m).shear_velocities_m_per_s
    shear_velocities_m_per_s = line.column(position_m).shear_velocities_m_per_s
    order = all(
        (b < c) == (v < w) and (b > c) == (v > w)
        for (b, c), (v, w) in zip(
            pairwise(base_shear_velocities_m_per_s), pairwise(shear_velocities_m_per_s), strict=True
        )
    )
    low_m_per_s, high_m_per_s = _HALF_SPACE_SHEAR_VELOCITY_M_PER_S[family]
    return order and low_m_per_s <= shear_velocities_m_per_s[-1] <= high_m_per_s


def _draw_line(
    family: Family, change: LateralChange, length_m: float, rng: np.random.Generator
) -> LineGround:
    """The ground along a line `length_m` (m) long, as `draw_line_ground` draws it before it checks
    it."""
    left = draw_ground(family, rng)
    if change is LateralChange.NONE:
        return LineGround(
            change=change, left=left, right=left, change_start_m=0.0, change_end_m=0.0
        )
    if change is LateralChange.CHANNEL:
        width_m = rng.uniform(0.1, 0.3) * length_m
        start = rng.uniform(0.2 * length_m, 0.8 * length_m - width_m)
        lens = _lens(left, rng.uniform(*_LENS))
        line = LineGround(
            change=change, left=left, right=lens, change_start_m=start, change_end_m=start + width_m
        )
    elif change is LateralChange.FAULT:
        right = draw_ground(family, rng, left.layer_count)
        start = rng.uniform(0.2 * length_m, 0.8 * length_m)
        line = LineGround(
            change=change, left=left, right=right, change_start_m=start, change_end_m=start
        )
    else:
        line = LineGround(
            change=change, left=left, right=left, change_start_m=0.0, change_end_m=length_m
        )
    # The half-space's factor within what the family's range leaves the grounds' half-spaces.
    low_m_per_s, high_m_per_s = _HALF_SPACE_SHEAR_VELOCITY_M_PER_S[family]
    room = min(
        min(
            math.log(high_m_per_s / shear_velocity_m_per_s),
            math.log(shear_velocity_m_per_s / low_m_per_s),
        )
        for shear_velocity_m_per_s in (
            float(left.shear_velocities_m_per_s[-1]),
            float(line.right.shear_velocities_m_per_s[-1]),
        )
    )
    variation = draw_variation(
        left.layer_count, (0.0, length_m), rng, trend=change is LateralChange.VARYING
    ).within(max(room, 0.0))
    return line.replace(variation=variation)


def _lens(ground: VelocityModel, factor: float) -> VelocityModel:
    """`ground` with the shear and compressional velocities of its layers above the half-space
    times `factor`: what fills a channel cut into it."""
    return ground.replace(
        shear_velocities_m_per_s=np.append(
            ground.shear_velocities_m_per_s[:-1] * factor, ground.shear_velocities_m_per_s[-1]
        ),
        compressional_velocities_m_per_s=np.append(
            ground.compressional_velocities_m_per_s[:-1] * factor,
            ground.compressional_velocities_m_per_s[-1],
        ),
    )
