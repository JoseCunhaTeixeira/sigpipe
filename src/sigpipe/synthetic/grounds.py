"""The layered grounds of the synthetic lines: the families a ground is drawn from, the water
table, and a line's ground along its length (unchanged, or varying smoothly, with a fault or a
channel in it or not). Every draw comes from the numpy Generator it is given: a seed gives the
same grounds."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise

import numpy as np

from sigpipe.synthetic.modes import GRID, phase_velocities

# The thickness (m) a drawn ground gives its half-space, which the modes ignore: the 1000 m of
# sigpipe's own forward model.
HALF_SPACE_M = 1000.0
# Water's P velocity (m/s): below the water table Vp is at least this, Vs as it is.
WATER_VP = 1500.0
# A line shorter (m) has no room for a change inside it.
MIN_LINE_M = 10.0

# What the families share: a layer's Vp/Vs ratio and density (kg/m³), its thickness (m) where the
# family says nothing, and a gradient's factors from one layer's Vs to the next.
_VP_VS = (1.7, 3.5)
_RHO = (1600.0, 2200.0)
_LAYER_M = (1.0, 6.0)
_STEP = (1.15, 1.5)
# A channel's lens: the factors its layers' Vs and Vp take from the ground it cuts into.
_LENS = (0.5, 0.85)
# A varying line: its layers' thickness within 1.5 times or 1/1.5 of the ground's and their
# velocities within 1.25 times or 1/1.25, over wavelengths of 10 to 80 m; each curve the sum of a
# part all the layers share and a part of its own, of TERMS sinusoids each; the density times the
# velocities' factor to the 1/4 (Gardner's rule). The deeper layers (the nearer half of those
# above the half-space, one at least) change by a strength each line draws, uniform from 0 to 1:
# their bounds from those to 3 times in thickness and 1.6 times in velocity, log-linearly, so that
# the library holds lines changing gently along their length and lines changing strongly. A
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
_GARDNER = 0.25
# Two depths this close (m) are one depth: no layer thinner than it is made.
_SAME_DEPTH_M = 1e-9


@dataclass(frozen=True, slots=True)
class Ground:
    """A layered ground, the top layer first and the half-space last: each layer's thickness (m;
    the half-space's is ignored), Vs and Vp (m/s) and density (kg/m³). Vp is above Vs·√2 (a
    positive Poisson's ratio) in every layer."""

    thickness: tuple[float, ...]
    vs: tuple[float, ...]
    vp: tuple[float, ...]
    rho: tuple[float, ...]

    def __post_init__(self) -> None:
        columns = (
            ("thickness", self.thickness),
            ("vs", self.vs),
            ("vp", self.vp),
            ("rho", self.rho),
        )
        if len({len(values) for _, values in columns}) != 1:
            sizes = ", ".join(f"{name} {len(values)}" for name, values in columns)
            raise ValueError(f"thickness, vs, vp and rho must have the same length, got {sizes}")
        if self.n_layers < 2:
            raise ValueError(
                f"A ground needs at least 2 layers (one over the half-space), got {self.n_layers}"
            )
        for name, values in columns:
            if not all(v > 0 for v in values):
                raise ValueError(f"All {name} must be > 0, got {values}")
        if not all(p > s * math.sqrt(2) for p, s in zip(self.vp, self.vs, strict=True)):
            raise ValueError(
                f"vp must be above vs * sqrt(2) in every layer, got {self.vp} and {self.vs}"
            )

    @property
    def n_layers(self) -> int:
        """The layers, the half-space counted."""
        return len(self.vs)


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
_HALF_SPACE_VS = {
    Family.GRADIENT: (400.0, 1200.0),
    Family.STEPS: (500.0, 1500.0),
    Family.INVERSION: (400.0, 1000.0),
    Family.STIFF_CRUST: (400.0, 900.0),
    Family.THIN_LAYERS: (500.0, 500.0),
    Family.SHALLOW_BEDROCK: (800.0, 2000.0),
    Family.DEEP_BEDROCK: (800.0, 2000.0),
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


def water_table(ground: Ground, depth_m: float) -> Ground:
    """`ground` with its water table `depth_m` down: the layer the table crosses split there, Vp
    at least WATER_VP from there down, Vs and density as they are."""
    _check_depth(depth_m)
    layers: list[tuple[float, float, float, float]] = []  # thickness, Vs, Vp, density
    top = 0.0
    for i, (t, s, p, r) in enumerate(
        zip(ground.thickness, ground.vs, ground.vp, ground.rho, strict=True)
    ):
        is_half_space = i == ground.n_layers - 1
        bottom = math.inf if is_half_space else top + t
        if bottom <= depth_m + _SAME_DEPTH_M:  # the layer is above the table
            layers.append((t, s, p, r))
        elif top >= depth_m - _SAME_DEPTH_M:  # below it
            layers.append((t, s, max(p, WATER_VP), r))
        else:  # the table crosses it: split there (the half-space's lower part keeps its own)
            layers.append((depth_m - top, s, p, r))
            layers.append((t if is_half_space else bottom - depth_m, s, max(p, WATER_VP), r))
        top = bottom
    thickness, vs, vp, rho = zip(*layers, strict=True)
    return Ground(thickness, vs, vp, rho)


def _check_depth(depth_m: float) -> None:
    if not depth_m >= 0:
        raise ValueError(f"The water table's depth must be >= 0, got {depth_m}")


def draw_ground(family: Family, rng: np.random.Generator, n_layers: int | None = None) -> Ground:
    """A ground of `family`, drawn from `rng` again until its fundamental mode exists at every
    frequency of GRID. `n_layers`, the half-space counted, fixes how many layers it has (within
    the family's range; None: drawn): a change along a line draws its second ground with the
    first's."""
    fewest, most = _LAYERS[family]
    if n_layers is not None and not fewest + 1 <= n_layers <= most + 1:
        raise ValueError(
            f"A {family.value} ground has {fewest + 1} to {most + 1} layers, got {n_layers}"
        )
    while True:
        n = int(rng.integers(fewest, most + 1)) if n_layers is None else n_layers - 1
        ground = _draw(family, rng, n)
        if _has_m0(ground):
            return ground


def _has_m0(ground: Ground) -> bool:
    """Whether the fundamental mode of `ground` exists at every frequency of GRID (the root search
    can miss it)."""
    return bool(np.isfinite(phase_velocities(ground, 0, GRID)).all())


def _draw(family: Family, rng: np.random.Generator, n: int) -> Ground:
    """A ground of `family` drawn from `rng`, `n` layers above its half-space where the family
    leaves their number open."""
    match family:
        case Family.GRADIENT:
            return _gradient(rng, n)
        case Family.STEPS:
            return _steps(rng, n)
        case Family.INVERSION:
            return _inversion(rng)
        case Family.STIFF_CRUST:
            return _stiff_crust(rng)
        case Family.THIN_LAYERS:
            return _thin_layers(rng, n)
        case Family.SHALLOW_BEDROCK:
            return _shallow_bedrock(rng)
        case Family.DEEP_BEDROCK:
            return _deep_bedrock(rng, n)


def _gradient(rng: np.random.Generator, n: int) -> Ground:
    """`n` layers 1 to 6 m thick, the top's Vs 100 to 250 and each layer's, the half-space's too,
    1.15 to 1.5 times the one above's; the half-space's 400 to 1200."""
    vs = _column(rng, (100.0, 250.0), [_STEP] * (n - 1), (400.0, 1200.0), _STEP)
    return _ground(rng.uniform(*_LAYER_M, n), vs, rng)


def _steps(rng: np.random.Generator, n: int) -> Ground:
    """`n` layers 1 to 6 m thick, the top's Vs 100 to 300 and each layer's, the half-space's too,
    1.5 to 3 times the one above's; the half-space's 500 to 1500."""
    vs = _column(rng, (100.0, 300.0), [(1.5, 3.0)] * (n - 1), (500.0, 1500.0), (1.5, 3.0))
    return _ground(rng.uniform(*_LAYER_M, n), vs, rng)


def _inversion(rng: np.random.Generator) -> Ground:
    """A soft layer (Vs 100 to 250), a stiffer one (1.5 to 2.5 times it), a softer one (0.5 to 0.8
    times the stiff one), each 1 to 6 m thick, over a half-space of 400 to 1000 stiffer than the
    softer one."""
    steps = [(1.5, 2.5), (0.5, 0.8)]
    vs = _column(rng, (100.0, 250.0), steps, (400.0, 1000.0), (_STEP[0], math.inf))
    return _ground(rng.uniform(*_LAYER_M, 3), vs, rng)


def _stiff_crust(rng: np.random.Generator) -> Ground:
    """A crust 0.5 to 2 m thick (Vs 300 to 600) over soft soil 3 to 8 m thick (100 to 200), over
    a half-space of 400 to 900."""
    vs = rng.uniform((300.0, 100.0, 400.0), (600.0, 200.0, 900.0))
    return _ground(rng.uniform((0.5, 3.0), (2.0, 8.0)), vs, rng)


def _thin_layers(rng: np.random.Generator, n: int) -> Ground:
    """`n` layers 0.5 to 1.5 m thick, their Vs alternately 10 to 25 % above and below a trend
    rising from 150 at the top to 500 at the half-space, whose Vs it is."""
    trend = np.linspace(150.0, 500.0, n + 1)
    swing = rng.uniform(0.10, 0.25, n) * rng.choice((-1.0, 1.0)) * (-1.0) ** np.arange(n)
    vs = np.append(trend[:n] * (1 + swing), trend[n])
    return _ground(rng.uniform(0.5, 1.5, n), vs, rng)


def _shallow_bedrock(rng: np.random.Generator) -> Ground:
    """Soft soil (Vs 150 to 300) over bedrock (800 to 2000) 2 to 8 m down."""
    return _ground(rng.uniform(2.0, 8.0, 1), rng.uniform((150.0, 800.0), (300.0, 2000.0)), rng)


def _deep_bedrock(rng: np.random.Generator, n: int) -> Ground:
    """A gradient of `n` layers (the top's Vs 100 to 250, each layer's 1.15 to 1.5 times the one
    above's) over bedrock (800 to 2000, at least 1.15 times the last layer's) 15 to 40 m down,
    the depth shared among the layers at random."""
    vs = _column(rng, (100.0, 250.0), [_STEP] * (n - 1), (800.0, 2000.0), (_STEP[0], math.inf))
    share = rng.uniform(0.5, 1.5, n)
    return _ground(rng.uniform(15.0, 40.0) * share / share.sum(), vs, rng)


def _column(
    rng: np.random.Generator,
    top: tuple[float, float],
    steps: Sequence[tuple[float, float]],
    half_space: tuple[float, float],
    jump: tuple[float, float],
) -> np.ndarray:
    """The Vs (m/s) of the layers from the surface down and the half-space's last: the top
    layer's drawn in `top`, each next layer's the one above's times a factor drawn in its own
    range of `steps`, the half-space's in `half_space` and between the bounds of `jump` times the
    last layer's. A column no half-space fits is drawn again."""
    lows, highs = np.array(steps).T
    while True:
        vs = rng.uniform(*top) * np.cumprod([1.0, *rng.uniform(lows, highs)])
        low = max(half_space[0], jump[0] * vs[-1])
        high = min(half_space[1], jump[1] * vs[-1])
        if low < high:
            return np.append(vs, rng.uniform(low, high))


def _ground(thickness: np.ndarray, vs: np.ndarray, rng: np.random.Generator) -> Ground:
    """The ground of layers `thickness` (m) over a half-space, `vs` (m/s) their Vs and the
    half-space's last: each one's Vp from a Vp/Vs ratio, and its density, drawn in their ranges."""
    ratio = rng.uniform(*_VP_VS, vs.size)
    return Ground(
        thickness=(*thickness.tolist(), HALF_SPACE_M),
        vs=tuple(vs.tolist()),
        vp=tuple((ratio * vs).tolist()),
        rho=tuple(rng.uniform(*_RHO, vs.size).tolist()),
    )


class Lateral(StrEnum):
    """How a line's ground changes along it."""

    NONE = "none"  # it does not
    VARYING = "varying"  # smoothly, along all of it
    FAULT = "fault"  # varying, with a fault at x0 to another ground
    CHANNEL = "channel"  # varying, with a softer lens between x0 and x1


# One term of a factor's curve: its wavelength (m), phase and weight; a curve is its amplitude
# (ln of the factor at most) and its terms, their weights summing to 1.
Term = tuple[float, float, float]
Curve = tuple[float, tuple[Term, ...]]


@dataclass(frozen=True, slots=True)
class Variation:
    """A ground's smooth variation along a line: each layer's thickness (above the half-space)
    and velocities times a factor that changes with x, the same beyond `span_m` (m) as at its
    nearer end. A factor is exp(A·Σ w·sin(2πx/λ + φ)), its curve's terms' weights summing to 1:
    within e^±A of 1, and its logarithm changing by A·2π/λ a metre at most. `thickness` holds a
    curve for each layer above the half-space, `velocity` one for each layer, the half-space
    last. `strength` is how strongly the deeper layers' bounds were widened (0 to 1); `trend`
    the logarithm of how many times the deeper layers' thickness changes from the span's start to
    its end, log-linearly, half of it either side of its middle (negative: they thin; 0: none)."""

    span_m: tuple[float, float]
    thickness: tuple[Curve, ...]
    velocity: tuple[Curve, ...]
    strength: float = 0.0
    trend: float = 0.0

    def factors(self, x: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Each layer's thickness factor (the half-space's 1) and velocity factor at `x` (m)."""
        start, end = self.span_m
        at = min(max(x, start), end)

        def factor(curve: Curve) -> float:
            amplitude, terms = curve
            wave = sum(
                w * math.sin(2 * math.pi * at / length + phase) for length, phase, w in terms
            )
            return math.exp(amplitude * wave)

        along = 2 * (at - start) / (end - start) - 1 if end > start else 0.0
        tilt = math.exp(self.trend * along / 2)
        deep = _deeper_layers(len(self.thickness) + 1)
        return (
            (
                *(factor(c) * (tilt if i in deep else 1.0) for i, c in enumerate(self.thickness)),
                1.0,
            ),
            tuple(factor(c) for c in self.velocity),
        )

    def within(self, half_space: float) -> Variation:
        """This variation with the half-space's velocity factor within e^±`half_space`."""
        amplitude, terms = self.velocity[-1]
        last = (min(amplitude, half_space), terms)
        return replace(self, velocity=(*self.velocity[:-1], last))


def _deeper_layers(n_layers: int) -> range:
    """The indices of a ground's deeper layers: the nearer half to the half-space of the layers
    above it, one at least (none for a half-space alone)."""
    above = n_layers - 1
    count = min(above, max(1, math.ceil(above / 2)))
    return range(above - count, above)


def draw_variation(
    n_layers: int, span_m: tuple[float, float], rng: np.random.Generator, *, trend: bool = False
) -> Variation:
    """The variation of a ground of `n_layers` layers (the half-space counted) along `span_m`
    (m), drawn from `rng`: first its strength, uniform from 0 to 1; then each layer's thickness
    within 1.5 times or 1/1.5 and its velocities within 1.25 times or 1/1.25, the deeper layers'
    bounds widened by the strength to up to 3 and 1.6 times (log-linearly), the amplitude of each
    curve a quarter of its bound to all of it, over wavelengths of 10 to 80 m (log-uniform); each
    curve 30 to 70 % a curve the layers share, the rest its own; with a `trend`, last, the deeper
    layers' thickening or thinning from one end to the other, 1 to 4 times (log-uniform)."""
    strength = float(rng.uniform(0.0, 1.0))
    deep = _deeper_layers(n_layers)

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

    thickness = [bound(_THICKNESS_FACTOR, _DEEP_THICKNESS_FACTOR, i) for i in range(n_layers - 1)]
    velocity = [bound(_VELOCITY_FACTOR, _DEEP_VELOCITY_FACTOR, i) for i in range(n_layers)]
    drawn = Variation(span_m, curves(thickness), curves(velocity), strength)
    if not trend:
        return drawn
    return replace(drawn, trend=float(rng.uniform(-math.log(_TREND), math.log(_TREND))))


@dataclass(frozen=True, slots=True)
class LineGround:
    """The ground along a line: `left` at its start and `right` where it has changed, the change
    (`kind`) at x0 or between x0 and x1 (m along the line), its smooth `variation` (None: none)
    over all of it, and its water table `water_table_m` (m down; None: dry) under all of it.
    `left` and `right` are the dry grounds the change is between, and the variation's layers are
    theirs: the ground under a position is `at`'s, the variation and the table in it."""

    kind: Lateral
    left: Ground
    right: Ground
    x0: float
    x1: float
    water_table_m: float | None = None
    variation: Variation | None = None

    def __post_init__(self) -> None:
        if self.water_table_m is not None:
            _check_depth(self.water_table_m)
        if not self.x0 <= self.x1:
            raise ValueError(f"A change needs x0 <= x1, got {self.x0} and {self.x1}")
        if self.variation is not None:
            layers = len(self.variation.velocity)
            if not layers == self.left.n_layers == self.right.n_layers:
                raise ValueError(
                    f"A variation of {layers} layers cannot vary grounds of "
                    f"{self.left.n_layers} and {self.right.n_layers}"
                )

    def at(self, x: float) -> Ground:
        """The ground under position `x` (m along the line): `left` before the change and `right`
        after it, a channel's `right` between x0 and x1 only; varied there (`Variation`), the
        density with the velocities by Gardner's rule; then the water table, in whatever ground
        that is (a lens's included)."""
        ground = self._dry_at(x)
        return ground if self.water_table_m is None else water_table(ground, self.water_table_m)

    def _dry_at(self, x: float) -> Ground:
        """The ground under position `x` before the water table."""
        ground = self._base_at(x)
        if self.variation is None:
            return ground
        thickness, velocity = self.variation.factors(x)
        return Ground(
            tuple(t * f for t, f in zip(ground.thickness, thickness, strict=True)),
            tuple(v * f for v, f in zip(ground.vs, velocity, strict=True)),
            tuple(v * f for v, f in zip(ground.vp, velocity, strict=True)),
            tuple(r * f**_GARDNER for r, f in zip(ground.rho, velocity, strict=True)),
        )

    def _base_at(self, x: float) -> Ground:
        """The ground under position `x` before the variation and the water table."""
        if self.kind is Lateral.FAULT:
            return self.left if x < self.x0 else self.right
        if self.kind is Lateral.CHANNEL:
            return self.right if self.x0 <= x <= self.x1 else self.left
        return self.left


def draw_line_ground(
    family: Family,
    lateral: Lateral,
    length_m: float,
    rng: np.random.Generator,
    *,
    water_table_m: float | None = None,
    step_m: float = 1.0,
) -> LineGround:
    """The ground along a line `length_m` long (at least MIN_LINE_M): a `family` ground at its
    start, changing as `lateral` says, with a water table `water_table_m` down under all of it
    (None: dry). The whole is drawn again until, in the ground at every point of the line's
    lattice (the positions `step_m` apart from its start, its end too; whole metres by default),
    the neighbouring layers' Vs keep the order of the ground varied there, the half-space's Vs
    lies in its family's range, and the fundamental mode exists at every frequency of GRID, the
    water table in it. A line whose paths are taken at a step (shots.synthesize_shot's `step_m`)
    is drawn with that step: M0 is guaranteed on GRID at the lattice's points, not between them.

    - NONE: it does not (`right` is `left`, x0 = x1 = 0, no variation).
    - VARYING: a ground varying along the whole line (x0 = 0, x1 = its length), its deeper
      layers thickening or thinning from one end to the other too (the variation's trend).
    - FAULT: varying, the ground changing at x0 (= x1), within the line's middle 60 % and at
      least 1 m from its ends, to another ground of the family with as many layers.
    - CHANNEL: varying, with a lens from x0 to x1, 10 to 30 % of the line long within its middle
      60 % (at least 1 m from its ends), of the same ground with the Vs and Vp of the layers above
      the half-space 0.5 to 0.85 times as much.

    The variation (`draw_variation`) is the line's over 0 to its length, its half-space's factor
    no wider than the family's range leaves room for."""
    if not length_m >= MIN_LINE_M:
        raise ValueError(f"A line must be at least {MIN_LINE_M:g} m long, got {length_m}")
    if water_table_m is not None:
        _check_depth(water_table_m)
    if not (math.isfinite(step_m) and step_m > 0):
        raise ValueError(f"step_m must be finite and > 0, got {step_m}")
    lattice = [*np.arange(0.0, length_m, step_m).tolist(), length_m]
    while True:
        line = replace(_draw_line(family, lateral, length_m, rng), water_table_m=water_table_m)
        kept = all(_keeps_its_family(line, family, x) for x in lattice)
        if kept and all(_has_m0(line.at(x)) for x in lattice):
            return line


def _keeps_its_family(line: LineGround, family: Family, x: float) -> bool:
    """Whether the ground under `x` keeps what makes it its family's: the neighbouring layers'
    Vs in the order of the ground varied there, and the half-space's Vs in its family's range."""
    base, ground = line._base_at(x), line._dry_at(x)  # pyright: ignore[reportPrivateUsage]
    order = all(
        (b < c) == (v < w) and (b > c) == (v > w)
        for (b, c), (v, w) in zip(pairwise(base.vs), pairwise(ground.vs), strict=True)
    )
    low, high = _HALF_SPACE_VS[family]
    return order and low <= ground.vs[-1] <= high


def _draw_line(
    family: Family, lateral: Lateral, length_m: float, rng: np.random.Generator
) -> LineGround:
    """The ground along a line `length_m` long, as `draw_line_ground` draws it before it checks
    it."""
    left = draw_ground(family, rng)
    if lateral is Lateral.NONE:
        return LineGround(lateral, left, left, 0.0, 0.0)
    if lateral is Lateral.CHANNEL:
        width = rng.uniform(0.1, 0.3) * length_m
        x0 = rng.uniform(0.2 * length_m, 0.8 * length_m - width)
        line = LineGround(lateral, left, _lens(left, rng.uniform(*_LENS)), x0, x0 + width)
    elif lateral is Lateral.FAULT:
        right = draw_ground(family, rng, left.n_layers)
        x0 = rng.uniform(0.2 * length_m, 0.8 * length_m)
        line = LineGround(lateral, left, right, x0, x0)
    else:
        line = LineGround(lateral, left, left, 0.0, length_m)
    # The half-space's factor within what the family's range leaves the grounds' half-spaces.
    low, high = _HALF_SPACE_VS[family]
    room = min(min(math.log(high / g.vs[-1]), math.log(g.vs[-1] / low)) for g in (left, line.right))
    variation = draw_variation(
        left.n_layers, (0.0, length_m), rng, trend=lateral is Lateral.VARYING
    ).within(max(room, 0.0))
    return replace(line, variation=variation)


def _lens(ground: Ground, factor: float) -> Ground:
    """`ground` with the Vs and Vp of its layers above the half-space times `factor`: what fills
    a channel cut into it."""
    return replace(
        ground,
        vs=(*(v * factor for v in ground.vs[:-1]), ground.vs[-1]),
        vp=(*(v * factor for v in ground.vp[:-1]), ground.vp[-1]),
    )
