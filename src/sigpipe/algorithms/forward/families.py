"""Grounds drawn at random for synthetic lines: layered grounds drawn from their families, and a
line's ground along its length (unchanged, or varying smoothly, with a fault or a channel in it or
not), under a water table or dry. Every draw comes from the numpy Generator it is given, in the
order the old generator drew them: a seed gives the same grounds."""

import math
from collections.abc import Sequence
from enum import StrEnum
from itertools import pairwise

import numpy as np

from sigpipe.algorithms.forward.waveform.modal.paths import GRID, phase_velocities
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.ground import (
    Curve,
    LateralChange,
    LineGround,
    Term,
    Variation,
    deeper_layers,
)
from sigpipe.objects.grounds.velocity_model import HALF_SPACE_THICKNESS, VelocityModel

# A line shorter (m) has no room for a change inside it.
MIN_LINE_LENGTH = 10.0
# What the families share: a layer's Vp/Vs ratio and density (kg/m³), its thickness (m) where the
# family says nothing, and a gradient's factors from one layer's shear velocity to the next.
_VP_VS = (1.7, 3.5)
_DENSITY = (1_600.0, 2_200.0)
_LAYER_M = (1.0, 6.0)
_STEP = (1.15, 1.5)
# A channel's lens: the factors its layers' shear and compressional velocities take from the
# ground it cuts into.
_LENS = (0.5, 0.85)
# A varying line: its layers' thickness within 1.5 times or 1/1.5 of the ground's and their
# velocities within 1.25 times or 1/1.25, over wavelengths of 10 to 80 m; each curve the sum of a
# part all the layers share and a part of its own, of TERMS sinusoids each; the density times the
# velocities' factor to the 1/4 (Gardner's rule). The deeper layers (the nearer half of those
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
_HALF_SPACE_SHEAR_VELOCITY = {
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
    frequency of GRID. `layer_count`, the half-space counted, fixes how many layers it has (within
    the family's range; None: drawn): a change along a line draws its second ground with the
    first's."""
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
    """Whether the fundamental mode of `ground` exists at every frequency of GRID (the root search
    can miss it)."""
    return bool(np.isfinite(phase_velocities(ground, 0, GRID)).all())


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
    shear_velocities = _shear_velocities(rng, (100.0, 250.0), steps, (400.0, 1_200.0), _STEP)
    return _ground(rng.uniform(*_LAYER_M, upper_layer_count), shear_velocities, rng)


def _steps(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """`upper_layer_count` layers 1 to 6 m thick, the top's Vs 100 to 300 and each layer's, the
    half-space's too, 1.5 to 3 times the one above's; the half-space's 500 to 1500."""
    steps = [(1.5, 3.0)] * (upper_layer_count - 1)
    shear_velocities = _shear_velocities(rng, (100.0, 300.0), steps, (500.0, 1_500.0), (1.5, 3.0))
    return _ground(rng.uniform(*_LAYER_M, upper_layer_count), shear_velocities, rng)


def _inversion(rng: np.random.Generator) -> VelocityModel:
    """A soft layer (Vs 100 to 250), a stiffer one (1.5 to 2.5 times it), a softer one (0.5 to 0.8
    times the stiff one), each 1 to 6 m thick, over a half-space of 400 to 1000 stiffer than the
    softer one."""
    steps = [(1.5, 2.5), (0.5, 0.8)]
    shear_velocities = _shear_velocities(
        rng, (100.0, 250.0), steps, (400.0, 1_000.0), (_STEP[0], math.inf)
    )
    return _ground(rng.uniform(*_LAYER_M, 3), shear_velocities, rng)


def _stiff_crust(rng: np.random.Generator) -> VelocityModel:
    """A crust 0.5 to 2 m thick (Vs 300 to 600) over soft soil 3 to 8 m thick (100 to 200), over
    a half-space of 400 to 900."""
    shear_velocities = rng.uniform((300.0, 100.0, 400.0), (600.0, 200.0, 900.0))
    return _ground(rng.uniform((0.5, 3.0), (2.0, 8.0)), shear_velocities, rng)


def _thin_layers(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """`upper_layer_count` layers 0.5 to 1.5 m thick, their Vs alternately 10 to 25 % above and
    below a trend rising from 150 at the top to 500 at the half-space, whose Vs it is."""
    count = upper_layer_count
    trend = np.linspace(150.0, 500.0, count + 1)
    swing = rng.uniform(0.10, 0.25, count) * rng.choice((-1.0, 1.0)) * (-1.0) ** np.arange(count)
    shear_velocities = np.append(trend[:count] * (1 + swing), trend[count])
    return _ground(rng.uniform(0.5, 1.5, count), shear_velocities, rng)


def _shallow_bedrock(rng: np.random.Generator) -> VelocityModel:
    """Soft soil (Vs 150 to 300) over bedrock (800 to 2000) 2 to 8 m down."""
    return _ground(rng.uniform(2.0, 8.0, 1), rng.uniform((150.0, 800.0), (300.0, 2_000.0)), rng)


def _deep_bedrock(rng: np.random.Generator, upper_layer_count: int) -> VelocityModel:
    """A gradient of `upper_layer_count` layers (the top's Vs 100 to 250, each layer's 1.15 to
    1.5 times the one above's) over bedrock (800 to 2000, at least 1.15 times the last layer's)
    15 to 40 m down, the depth shared among the layers at random."""
    steps = [_STEP] * (upper_layer_count - 1)
    shear_velocities = _shear_velocities(
        rng, (100.0, 250.0), steps, (800.0, 2_000.0), (_STEP[0], math.inf)
    )
    share = rng.uniform(0.5, 1.5, upper_layer_count)
    return _ground(rng.uniform(15.0, 40.0) * share / share.sum(), shear_velocities, rng)


def _shear_velocities(
    rng: np.random.Generator,
    top: tuple[float, float],
    steps: Sequence[tuple[float, float]],
    half_space: tuple[float, float],
    jump: tuple[float, float],
) -> np.ndarray:
    """The shear velocities (m/s) of the layers from the surface down and the half-space's
    last: the top
    layer's drawn in `top`, each next layer's the one above's times a factor drawn in its own
    range of `steps`, the half-space's in `half_space` and between the bounds of `jump` times the
    last layer's. A column no half-space fits is drawn again."""
    lows, highs = np.array(steps).T
    while True:
        shear_velocities = rng.uniform(*top) * np.cumprod([1.0, *rng.uniform(lows, highs)])
        low = max(half_space[0], jump[0] * shear_velocities[-1])
        high = min(half_space[1], jump[1] * shear_velocities[-1])
        if low < high:
            return np.append(shear_velocities, rng.uniform(low, high))


def _ground(
    thicknesses: np.ndarray, shear_velocities: np.ndarray, rng: np.random.Generator
) -> VelocityModel:
    """The ground of layers `thicknesses` (m) over a half-space, `shear_velocities` (m/s) theirs
    and the half-space's last: each one's compressional velocity from a Vp/Vs ratio, and its
    density, drawn in their ranges."""
    ratio = rng.uniform(*_VP_VS, shear_velocities.size)
    return VelocityModel(
        thicknesses=np.array([*thicknesses.tolist(), HALF_SPACE_THICKNESS]),
        shear_velocities=shear_velocities,
        compressional_velocities=ratio * shear_velocities,
        densities=rng.uniform(*_DENSITY, shear_velocities.size),
        shear_velocity_stds=np.zeros(shear_velocities.size),
        # At a line's start: draw_line_ground places a second ground.
        position=Coordinate(x=0.0, y=0.0, z=0.0),
    )


def draw_variation(
    layer_count: int, span: tuple[float, float], rng: np.random.Generator, *, trend: bool = False
) -> Variation:
    """The variation of a ground of `layer_count` layers (the half-space counted) along `span`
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
        lengths = np.exp(
            rng.uniform(math.log(_WAVELENGTH_M[0]), math.log(_WAVELENGTH_M[1]), _TERMS)
        )
        phases = rng.uniform(0.0, 2 * math.pi, _TERMS)
        weights = rng.uniform(0.5, 1.0, _TERMS)
        weights /= weights.sum()
        return tuple(zip(lengths.tolist(), phases.tolist(), weights.tolist(), strict=True))

    def curves(bounds: Sequence[float]) -> tuple[Curve, ...]:
        shared, share = terms(), float(rng.uniform(*_SHARED))
        drawn: list[Curve] = []
        for largest in bounds:
            amplitude = float(rng.uniform(0.25, 1.0)) * math.log(largest)
            mixed = tuple((length, phase, share * w) for length, phase, w in shared) + tuple(
                (length, phase, (1 - share) * w) for length, phase, w in terms()
            )
            drawn.append((amplitude, mixed))
        return tuple(drawn)

    thickness_bounds = [
        bound(_THICKNESS_FACTOR, _DEEP_THICKNESS_FACTOR, i) for i in range(layer_count - 1)
    ]
    velocity_bounds = [
        bound(_VELOCITY_FACTOR, _DEEP_VELOCITY_FACTOR, i) for i in range(layer_count)
    ]
    drawn = Variation(
        span=span,
        thickness_curves=curves(thickness_bounds),
        velocity_curves=curves(velocity_bounds),
        strength=strength,
    )
    if not trend:
        return drawn
    return drawn.replace(trend=float(rng.uniform(-math.log(_TREND), math.log(_TREND))))


def draw_line_ground(
    family: Family,
    change: LateralChange,
    length: float,
    rng: np.random.Generator,
    *,
    water_table_depth: float | None = None,
    path_step: float = 1.0,
) -> LineGround:
    """The ground along a line `length` (m) long (at least MIN_LINE_LENGTH): a `family` ground at
    its start, changing as `change` says, with a water table `water_table_depth` (m) down under
    all of it (None: dry). The whole is drawn again until, in the ground at every point of the
    line's lattice (the positions `path_step` apart from its start, its end too; whole metres by
    default), the neighbouring layers' shear velocities keep the order of the ground varied
    there, the half-space's lies in its family's range, and the fundamental mode exists at every
    frequency of GRID, the water table in it. A line whose paths are taken at a step is drawn with
    that step: mode 0 is guaranteed on GRID at the lattice's points, not between them.

    - NONE: it does not (`right` is `left`, change_start = change_end = 0, no variation).
    - VARYING: a ground varying along the whole line (change_start = 0, change_end = its length),
      its deeper layers thickening or thinning from one end to the other too (the variation's
      trend).
    - FAULT: varying, the ground changing at change_start (= change_end), within the line's
      middle 60 % and at least 1 m from its ends, to another ground of the family with as many
      layers.
    - CHANNEL: varying, with a lens from change_start to change_end, 10 to 30 % of the line long
      within its middle 60 % (at least 1 m from its ends), of the same ground with the shear and
      compressional velocities of the layers above the half-space 0.5 to 0.85 times as much.

    The variation (`draw_variation`) is the line's over 0 to its length, its half-space's factor
    no wider than the family's range leaves room for."""
    if not length >= MIN_LINE_LENGTH:
        raise ValueError(f"A line must be at least {MIN_LINE_LENGTH:g} m long, got {length}")
    if water_table_depth is not None and not water_table_depth >= 0:
        raise ValueError(f"The water table's depth must be >= 0, got {water_table_depth}")
    if not (math.isfinite(path_step) and path_step > 0):
        raise ValueError(f"path_step must be finite and > 0, got {path_step}")
    positions = [*np.arange(0.0, length, path_step).tolist(), length]
    while True:
        dry = _draw_line(family, change, length, rng)
        if all(_keeps_its_family(dry, family, position) for position in positions):
            line = dry.replace(water_table_depth=water_table_depth)
            if all(_has_mode_0(line.column(position)) for position in positions):
                return line


def _keeps_its_family(dry: LineGround, family: Family, position: float) -> bool:
    """Whether the ground under `position` of the line `dry` (no water table) keeps what makes it
    its family's: the neighbouring layers' shear velocities in the order of the ground the change
    puts there, and the half-space's in its family's range."""
    base_shear_velocities = dry.base(position).shear_velocities
    shear_velocities = dry.column(position).shear_velocities
    order = all(
        (b < c) == (v < w) and (b > c) == (v > w)
        for (b, c), (v, w) in zip(
            pairwise(base_shear_velocities), pairwise(shear_velocities), strict=True
        )
    )
    low, high = _HALF_SPACE_SHEAR_VELOCITY[family]
    return order and low <= shear_velocities[-1] <= high


def _draw_line(
    family: Family, change: LateralChange, length: float, rng: np.random.Generator
) -> LineGround:
    """The dry ground along a line `length` (m) long, as `draw_line_ground` draws it before it
    checks it."""
    left = draw_ground(family, rng)
    if change is LateralChange.NONE:
        return LineGround(change=change, left=left, right=left, change_start=0.0, change_end=0.0)
    if change is LateralChange.CHANNEL:
        width = rng.uniform(0.1, 0.3) * length
        start = rng.uniform(0.2 * length, 0.8 * length - width)
        lens = _lens(left, rng.uniform(*_LENS))
        line = LineGround(
            change=change, left=left, right=lens, change_start=start, change_end=start + width
        )
    elif change is LateralChange.FAULT:
        right = draw_ground(family, rng, left.layer_count)
        start = rng.uniform(0.2 * length, 0.8 * length)
        line = LineGround(
            change=change, left=left, right=right, change_start=start, change_end=start
        )
    else:
        line = LineGround(change=change, left=left, right=left, change_start=0.0, change_end=length)
    # The half-space's factor within what the family's range leaves the grounds' half-spaces.
    low, high = _HALF_SPACE_SHEAR_VELOCITY[family]
    room = min(
        min(math.log(high / shear_velocity), math.log(shear_velocity / low))
        for shear_velocity in (
            float(left.shear_velocities[-1]),
            float(line.right.shear_velocities[-1]),
        )
    )
    variation = draw_variation(
        left.layer_count, (0.0, length), rng, trend=change is LateralChange.VARYING
    ).within(max(room, 0.0))
    return line.replace(variation=variation)


def _lens(ground: VelocityModel, factor: float) -> VelocityModel:
    """`ground` with the shear and compressional velocities of its layers above the half-space
    times `factor`: what fills a channel cut into it."""
    return ground.replace(
        shear_velocities=np.append(
            ground.shear_velocities[:-1] * factor, ground.shear_velocities[-1]
        ),
        compressional_velocities=np.append(
            ground.compressional_velocities[:-1] * factor, ground.compressional_velocities[-1]
        ),
    )
