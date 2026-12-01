"""The layered grounds of the synthetic lines: the families a ground is drawn from, the water
table, and a line's ground along its length (unchanged, gradual, a fault or a channel). Every
draw comes from the numpy Generator it is given: a seed gives the same grounds."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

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
    GRADUAL = "gradual"  # layer by layer from one ground to another, between x0 and x1
    FAULT = "fault"  # from one ground to another at x0
    CHANNEL = "channel"  # a softer lens between x0 and x1


@dataclass(frozen=True, slots=True)
class LineGround:
    """The ground along a line: `left` at its start and `right` where it has changed, the change
    (`kind`) at x0 or between x0 and x1 (m along the line), and its water table `water_table_m`
    (m down; None: dry) under all of it. A gradual change needs grounds of as many layers, and
    x0 < x1. `left` and `right` are the dry grounds the change is between: the ground under a
    position is `at`'s, the table in it."""

    kind: Lateral
    left: Ground
    right: Ground
    x0: float
    x1: float
    water_table_m: float | None = None

    def __post_init__(self) -> None:
        if self.water_table_m is not None:
            _check_depth(self.water_table_m)
        if self.kind is Lateral.GRADUAL:
            if self.left.n_layers != self.right.n_layers:
                raise ValueError(
                    "A gradual change needs grounds of as many layers, got "
                    f"{self.left.n_layers} and {self.right.n_layers}"
                )
            if not self.x0 < self.x1:
                raise ValueError(f"A gradual change needs x0 < x1, got {self.x0} and {self.x1}")

    def at(self, x: float) -> Ground:
        """The ground under position `x` (m along the line): `left` before the change and `right`
        after it, where a gradual change blends them layer by layer between x0 and x1, and a
        channel's `right` lies between x0 and x1 only; then the water table, in whatever ground
        that is (a lens's and a blend's included)."""
        ground = self._dry_at(x)
        return ground if self.water_table_m is None else water_table(ground, self.water_table_m)

    def _dry_at(self, x: float) -> Ground:
        """The ground under position `x` before the water table."""
        if self.kind is Lateral.GRADUAL:
            if x <= self.x0:
                return self.left
            if x >= self.x1:
                return self.right
            return _blend(self.left, self.right, (x - self.x0) / (self.x1 - self.x0))
        if self.kind is Lateral.FAULT:
            return self.left if x < self.x0 else self.right
        if self.kind is Lateral.CHANNEL:
            return self.right if self.x0 <= x <= self.x1 else self.left
        return self.left


def _blend(left: Ground, right: Ground, weight: float) -> Ground:
    """The ground `weight` of the way from `left` (0) to `right` (1), layer by layer."""

    def mix(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
        return tuple((1 - weight) * p + weight * q for p, q in zip(a, b, strict=True))

    return Ground(
        mix(left.thickness, right.thickness),
        mix(left.vs, right.vs),
        mix(left.vp, right.vp),
        mix(left.rho, right.rho),
    )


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
    (None: dry). The whole is drawn again until the fundamental mode exists at every frequency of
    GRID in the ground at every point of the line's lattice, the positions `step_m` apart from its
    start, its end too (whole metres by default), the grounds that `draw_ground` does not draw (a
    channel's lens, a gradual change's blends) included and the water table in each. A line whose
    paths are taken at a step (shots.synthesize_shot's `step_m`) is drawn with that step: M0 is
    guaranteed on GRID at the lattice's points, not between them.

    - NONE: it does not (`right` is `left`, x0 = x1 = 0).
    - GRADUAL: to another ground of the family with as many layers, from x0 (within the line's
      first 30 %) to x1 (within its last 30 %).
    - FAULT: to another ground of the family with as many layers, at x0 (= x1) within the line's
      middle 60 %, at least 1 m from its ends.
    - CHANNEL: a lens from x0 to x1, 10 to 30 % of the line long within its middle 60 % (at least
      1 m from its ends), of the same ground with the Vs and Vp of the layers above the
      half-space 0.5 to 0.85 times as much."""
    if not length_m >= MIN_LINE_M:
        raise ValueError(f"A line must be at least {MIN_LINE_M:g} m long, got {length_m}")
    if water_table_m is not None:
        _check_depth(water_table_m)
    if not (math.isfinite(step_m) and step_m > 0):
        raise ValueError(f"step_m must be finite and > 0, got {step_m}")
    lattice = [*np.arange(0.0, length_m, step_m).tolist(), length_m]
    while True:
        line = replace(_draw_line(family, lateral, length_m, rng), water_table_m=water_table_m)
        if all(_has_m0(line.at(x)) for x in lattice):
            return line


def _draw_line(
    family: Family, lateral: Lateral, length_m: float, rng: np.random.Generator
) -> LineGround:
    """The ground along a line `length_m` long, as `draw_line_ground` draws it before it checks
    the fundamental mode."""
    left = draw_ground(family, rng)
    if lateral is Lateral.NONE:
        return LineGround(lateral, left, left, 0.0, 0.0)
    if lateral is Lateral.CHANNEL:
        width = rng.uniform(0.1, 0.3) * length_m
        x0 = rng.uniform(0.2 * length_m, 0.8 * length_m - width)
        return LineGround(lateral, left, _lens(left, rng.uniform(*_LENS)), x0, x0 + width)
    right = draw_ground(family, rng, left.n_layers)
    if lateral is Lateral.FAULT:
        x0 = rng.uniform(0.2 * length_m, 0.8 * length_m)
        return LineGround(lateral, left, right, x0, x0)
    x0, x1 = rng.uniform(0.0, 0.3 * length_m), rng.uniform(0.7 * length_m, length_m)
    return LineGround(lateral, left, right, x0, x1)


def _lens(ground: Ground, factor: float) -> Ground:
    """`ground` with the Vs and Vp of its layers above the half-space times `factor`: what fills
    a channel cut into it."""
    return replace(
        ground,
        vs=(*(v * factor for v in ground.vs[:-1]), ground.vs[-1]),
        vp=(*(v * factor for v in ground.vp[:-1]), ground.vp[-1]),
    )
