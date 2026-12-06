"""The core's root count (sigpipe-core's mode_curves): every mode counted from the bottom of each
period's period equation, Rayleigh and Love, on grounds where modes crowd and today's tracked
search derailed (data/crowded_grounds.json: step 0's library lines 121 and 205, and four grounds
made by hand), above soft layers at high frequencies, a few mm/s above a very soft layer's Vs,
either side of the half-space's Vs where it is a cusp, behind stiff layers, where two waveguides
are coupled through a layer, and beside an overshoot of the equation: as the count's own fine
scan counts them, and as a plain scan of the period equation, written here on its own, finds
them, mode 0 without an isolated spike along GRID; two roots closer than the tolerance both counted;
the count ending on any ground and any step, where two roots lie closer than its tolerance too,
and refusing a step that is not positive and finite; a mode's velocity the same on any frequency
axis and whatever the highest mode asked with it; and phase_dispersion reading the count, the
only search, the old tracked one gone with its switch."""

import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
import sigpipe_core
from drawn_grounds import GRID, drawn

from sigpipe.objects.dispersion import WaveType


class Ground(TypedDict):
    """A ground of the fixture, in m, m/s and kg/m³, the half-space last; its line and x (m) in
    step 0's library, and the axes today's tracked search derails on there (none for the grounds
    made by hand)."""

    name: str
    line: int | None
    x: float | None
    derails_on: list[str]
    thicknesses: list[float]
    compressional_velocities: list[float]
    shear_velocities: list[float]
    densities: list[float]


GROUNDS: list[Ground] = json.loads(
    (Path(__file__).parent / "data" / "crowded_grounds.json").read_text(encoding="utf-8")
)
PERIODS = 1.0 / np.asarray(GRID)  # s, by decreasing period: the count takes any order
# The axes the old search's derailments were found on, to 60 Hz (exact decimals, so that the
# frequencies they share are the same floats).
FINE_FROM_10 = np.arange(100, 601) / 10.0  # Hz, 0.1 Hz from 10 Hz
QUARTER_FROM_5 = np.arange(20, 241) / 4.0  # Hz, 0.25 Hz from 5 Hz
HIGH = np.arange(120, 241) / 2.0  # Hz, 0.5 Hz from 60 to 120 Hz

# The plain scan the count is checked against: the period equation every 0.1 m/s from surf96's
# floor (a grid holding the count's fine steps, so that it sees whatever dip they see), sampled
# again a thousand times as finely across the two steps of each dip of its samples and the step
# holding each cusp, a velocity of the half-space below the top.
REFERENCE_VELOCITY_STEP = 0.1  # m/s
DIP_SAMPLES = 2_000
VELOCITY_STEP = 5.0  # m/s, the core's own

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
WAVE_TYPES: tuple[WaveType, ...] = ("rayleigh", "love")
LINE_GROUNDS = [ground for ground in GROUNDS if ground["line"] is not None]
# Soft layers over a half-space (thickness m, Vs and the half-space's Vs m/s): at high
# frequencies their higher modes crowd just above the layer's Vs, a fraction of a m/s apart, the
# closer the thicker and softer the layer.
SOFT_LAYERS = [
    (thickness, vs, half_space)
    for thickness in (10.0, 20.0, 40.0)
    for vs in (100.0, 150.0, 200.0)
    for half_space in (400.0, 800.0)
]
# A stiff crust over soft ground over a half-space softer than the crust (thickness m and Vs m/s
# of the two layers, the half-space's Vs): its Vs lies below the top, a cusp of the period
# equation, which is about even across it (surf96 takes the half-space's decay past it as before
# it), so that a mode just above its cut-off has a root just below the cusp and another just
# above it.
CUSPED = [
    (1.0, 600.0, 4.0, 150.0, 400.0),
    (2.0, 500.0, 6.0, 200.0, 300.0),
    (1.0, 400.0, 3.0, 120.0, 250.0),
]
# Soft waveguides each under stiff layers their waves decay through (thicknesses m and Vs m/s,
# the half-space last): their resonances are seen through those layers as jumps of the period
# equation of one flat magnitude inside and out, two guides' a fraction of a m/s apart. The first
# is a random stack's (the second review's), the others are made alike by hand.
BURIED = [
    (
        [1.8, 1.33, 7.69, 9.93, 12.38, 16.96],
        [423.0, 579.0, 510.0, 151.5, 411.0, 149.0, 940.0],
    ),
    ([2.0, 8.0, 10.0, 15.0], [450.0, 150.0, 420.0, 140.0, 900.0]),
    ([1.5, 6.0, 12.0, 18.0], [500.0, 180.0, 480.0, 160.0, 1_000.0]),
]
# Two soft waveguides under stiff layers, parted by a layer their S wave decays through only
# weakly (thicknesses m and Vs m/s, the half-space last): coupled through it, their resonances
# repel where they would cross, to 0.15 m/s at 92 Hz on the first, both within one flat stretch
# of the period equation. Random stacks: the third review's, and one of the fourth round's census.
COUPLED = [
    (
        [8.25, 20.63, 4.17, 21.92, 15.74, 16.97],
        [578.7, 324.0, 320.0, 307.4, 319.3, 312.9, 766.0],
    ),
    ([24.82, 14.54, 21.9, 17.38, 6.79], [479.3, 344.6, 313.1, 317.1, 310.9, 859.2]),
]
# A random stack of the fourth round's census (thicknesses m and Vs m/s, to the last digit): at
# 63.5 Hz its soft layer's resonance, behind 24 m the S wave decays through, flips the period
# equation's sign at 243.565 m/s, and on the floats either side of the flip the equation is
# thousands of times what it is around them, as beside a pole.
OVERSHOT = (
    [23.715772329742306, 6.064322276474426, 14.270748983532987],
    [277.610872237655, 153.1986889328952, 547.2493057760535, 942.8887897219729],
)
# Two alike waveguides under a stiff layer, parted by layers their S wave decays through only
# weakly (thicknesses m and Vs m/s, the half-space last; the fourth review's random stack): at
# 35.5 and 36 Hz two of their resonances, 0.02 and 0.06 m/s apart, lie 0.2 m/s below a third
# root, the three within one step of 5 m/s.
TRIPLET = (
    [4.14, 23.405, 13.047, 25.219, 6.538, 20.865],
    [593.7, 235.2, 246.0, 235.4, 281.2, 233.9, 864.9],
)
# Very soft layers over a fast half-space (thickness m, Vs and the half-space's Vs m/s): at 100
# and 120 Hz their first modes above the layer's Vs lie a few mm/s apart, closer than a tolerance
# of the half-space's Vs, the count's top. A plain scan every LADDER_VELOCITY_STEP sees each of
# them.
LADDERS = [(60.0, 50.0, 2_000.0), (30.0, 30.0, 2_000.0), (150.0, 100.0, 2_000.0)]
LADDER_VELOCITY_STEP = 2e-5  # m/s


def _model(ground: Ground) -> Model:
    """The ground as the core takes it: thicknesses, compressional and shear velocities,
    densities."""
    return (
        np.array(ground["thicknesses"]),
        np.array(ground["compressional_velocities"]),
        np.array(ground["shear_velocities"]),
        np.array(ground["densities"]),
    )


def _of_vs(thicknesses: list[float], shear_velocities: list[float]) -> Model:
    """Layers of `thicknesses` (m) and `shear_velocities` (m/s), their compressional velocities
    twice as much, Gardner's densities (kg/m³)."""
    shear = np.array(shear_velocities)
    compressional = 2 * shear
    return np.array(thicknesses), compressional, shear, 0.32 * compressional + 770


def _count(
    periods: np.ndarray,
    model: Model,
    max_mode: int,
    wave_type: WaveType,
    velocity_step: float = VELOCITY_STEP,
    thread_count: int = 1,
) -> np.ndarray:
    """The count's phase velocities of `model` at `periods`, modes 0 to `max_mode` (m/s, NaN where
    a mode is missing)."""
    return sigpipe_core.mode_curves(
        periods,
        *model,
        max_mode,
        wave_type=wave_type,
        velocity_type="phase",
        velocity_step=velocity_step,
        thread_count=thread_count,
    )


# The grounds where modes crowd, by name: the fixture's, and those of the tests of buried and
# coupled waveguides, of the overshoot and of the three roots in one step.
CROWDED: dict[str, Model] = {ground["name"]: _model(ground) for ground in GROUNDS} | {
    f"{kind} {k}": _of_vs([*thickness, 1_000.0], vs)
    for kind, grounds in (
        ("buried", BURIED),
        ("coupled", COUPLED),
        ("overshot", [OVERSHOT]),
        ("triplet", [TRIPLET]),
    )
    for k, (thickness, vs) in enumerate(grounds)
}


def _bounds(model: Model) -> tuple[float, float]:
    """surf96's floor and top (m/s), found here on their own: 0.9 times the half-space Rayleigh
    velocity of the slowest layer (a fluid layer's P velocity where that is the slowest), and the
    fastest Vs."""
    _, vp, vs, _ = model
    slowest = min(range(vs.size), key=lambda i: vs[i] if vs[i] > 10.0 else vp[i])
    if vs[slowest] <= 10.0:
        return 0.9 * float(vp[slowest]), float(vs.max())
    gamma = float(vs[slowest] / vp[slowest])

    def rayleigh(k: float) -> float:
        return (2 - k * k) ** 2 - 4 * float(np.sqrt(1 - (gamma * k) ** 2) * np.sqrt(1 - k * k))

    low, high = 0.5, 1.0  # c / Vs: the Rayleigh function changes sign once between them
    while (middle := 0.5 * (low + high)) not in (low, high):
        low, high = (
            (middle, high) if (rayleigh(middle) < 0) == (rayleigh(low) < 0) else (low, middle)
        )
    k = low
    return 0.9 * k * float(vs[slowest]), float(vs.max())


def _cusps(model: Model, wave_type: WaveType) -> list[float]:
    """The half-space's velocities (m/s) where the period equation has a cusp: its Vs, and its Vp
    for Rayleigh waves."""
    _, vp, vs, _ = model
    return [float(vs[-1])] + ([float(vp[-1])] if wave_type == "rayleigh" else [])


def _plain_roots(
    model: Model, period: float, wave_type: WaveType, up_to: float
) -> list[tuple[float, float]]:
    """Brackets (m/s) of the sign changes of the period equation at `period`, from surf96's floor
    to `up_to` (the top at most, sampled itself): those of a scan by REFERENCE_VELOCITY_STEP, its steps
    sampled again DIP_SAMPLES / 2 times as finely on either side of each dip of its samples
    (three of one sign, the middle least in magnitude) and where a velocity of the half-space
    lies below the top, a cusp of the equation."""
    floor, top = _bounds(model)
    end = min(up_to, top)
    step = REFERENCE_VELOCITY_STEP
    cs = np.minimum(floor + step * np.arange(int((end - floor) / step) + 2), top)

    def equation(cs: np.ndarray) -> np.ndarray:
        return np.array(
            [
                sigpipe_core.period_equation(period, float(c), *model, wave_type=wave_type)
                for c in cs
            ]
        )

    values = equation(cs)
    negative = values < 0
    magnitude = np.abs(values)
    again = np.zeros(cs.size, dtype=bool)  # by step, from cs[i - 1] to cs[i]
    for i in range(1, cs.size - 1):
        if (
            negative[i - 1] == negative[i] == negative[i + 1]
            and magnitude[i] < magnitude[i - 1]
            and magnitude[i] < magnitude[i + 1]
        ):
            again[i : i + 2] = True
    for cusp in _cusps(model, wave_type):
        at = int(np.searchsorted(cs, cusp))
        if cusp < top and 1 <= at < cs.size:
            again[at] = True
    brackets: list[tuple[float, float]] = []
    for i in range(1, cs.size):
        if again[i]:
            fine = np.linspace(cs[i - 1], cs[i], DIP_SAMPLES // 2 + 1)
            below = equation(fine) < 0
            brackets += [
                (float(fine[j - 1]), float(fine[j]))
                for j in range(1, fine.size)
                if below[j - 1] != below[j]
            ]
        elif negative[i - 1] != negative[i]:
            brackets.append((float(cs[i - 1]), float(cs[i])))
    return brackets


def _changes_sign(
    model: Model, period: float, wave_type: WaveType, root: float, top: float
) -> bool:
    """Whether the period equation changes sign within 4 tolerances of `root` (to `top` at most),
    sampled 80 times across them and at a cusp among them, so that a pair closer than that shows
    too."""
    span = 4 * sigpipe_core.TOLERANCE * root
    cs = np.linspace(root - span, min(root + span, top), 81)
    cs = np.sort(np.append(cs, [v for v in _cusps(model, wave_type) if cs[0] < v < cs[-1]]))
    below = np.array(
        [
            sigpipe_core.period_equation(period, float(c), *model, wave_type=wave_type) < 0
            for c in cs
        ]
    )
    return bool((below[1:] != below[:-1]).any())


def _misses(
    model: Model, periods: np.ndarray, curves: np.ndarray, wave_type: WaveType
) -> list[str]:
    """The periods where a root the plain scan finds below the count's highest root (`curves`:
    modes x periods, NaN where missing) is not counted, each by a root of its own, or where a
    root counted is none: the equation does not change sign within 4 tolerances of it. The count
    may find more than the plain scan: pairs too close for its samples."""
    top = _bounds(model)[1]
    missed: list[str] = []
    for period, column in zip(periods, curves.T, strict=True):
        roots = column[np.isfinite(column)]
        if roots.size == 0:
            continue
        tolerance = 4 * sigpipe_core.TOLERANCE * float(roots[-1])
        brackets = _plain_roots(
            model, float(period), wave_type, float(roots[-1]) + 3 * REFERENCE_VELOCITY_STEP
        )
        uncounted: list[tuple[float, float]] = []
        k = 0  # the roots before k are matched, or lie below the brackets left
        for lo, hi in (bracket for bracket in brackets if bracket[0] <= roots[-1] + tolerance):
            while k < roots.size and roots[k] < lo - tolerance:
                k += 1
            if k < roots.size and roots[k] <= hi + tolerance:
                k += 1
            else:
                uncounted.append((lo, hi))
        spurious = [
            root
            for root in roots.tolist()
            if not _changes_sign(model, float(period), wave_type, root, top)
        ]
        if uncounted or spurious:
            missed.append(
                f"{1 / period:.4f} Hz: counted {np.round(roots, 3).tolist()}, plain roots not "
                f"counted {[round((lo + hi) / 2, 3) for lo, hi in uncounted]}, counted roots "
                f"with no sign change {spurious}"
            )
    return missed


def _spikes(values: np.ndarray, rise: float = 0.05, longest: int = 3) -> list[int]:
    """Where a run of one to `longest` values starts that are all more than `rise` above the
    values either side of the run."""
    return [
        start
        for length in range(1, longest + 1)
        for start in range(1, values.size - length)
        if np.all(
            values[start : start + length]
            > (1 + rise) * max(values[start - 1], values[start + length])
        )
    ]


def _run(
    script: str, timeout: float = 60, memory: int | None = None, **variables: str
) -> subprocess.CompletedProcess[str]:
    """`script` run by this Python, the environment's `variables` added, stopped after `timeout`
    s, and its address space capped at `memory` bytes (None: not)."""
    # numpy's address space small under the cap
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", **variables)

    def cap() -> None:
        if memory is not None:
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))

    return subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        preexec_fn=cap,
    )


def _counted_apart(model: Model, periods: np.ndarray, calls: str) -> list[np.ndarray]:
    """The curves of `calls` (Python source: calls of the core on `model` and `periods`, one after
    the other, each giving an array), counted by another Python, which must end within 30 s and
    4 GB."""
    given = json.dumps([[column.tolist() for column in model], periods.tolist()])
    script = (
        "import json, numpy as np, sigpipe_core\n"
        f"columns, periods = json.loads({given!r})\n"
        "model, periods = [np.array(column) for column in columns], np.array(periods)\n"
        f"print(json.dumps([curves.tolist() for curves in {calls}]))\n"
    )
    done = _run(script, timeout=30, memory=4 << 30)
    assert done.returncode == 0, done.stderr
    return [np.array(curves) for curves in json.loads(done.stdout)]


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_every_mode_is_counted_from_the_bottom_on_crowded_grounds(
    ground: Ground, wave_type: WaveType
) -> None:
    max_mode = 2 if ground["line"] is not None else 5
    model = _model(ground)

    coarse = _count(PERIODS, model, max_mode, wave_type)
    fine = _count(PERIODS, model, max_mode, wave_type, sigpipe_core.FINE_VELOCITY_STEP)

    assert coarse.shape == (max_mode + 1, PERIODS.size)
    np.testing.assert_allclose(coarse, fine, rtol=1e-5, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_every_sign_change_below_the_highest_root_is_counted(
    ground: Ground, wave_type: WaveType
) -> None:
    max_mode = 2 if ground["line"] is not None else 5
    model = _model(ground)
    curves = _count(PERIODS, model, max_mode, wave_type)

    missed = _misses(model, PERIODS, curves, wave_type)

    assert not missed, "\n".join(missed)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize(
    "layer", SOFT_LAYERS, ids=lambda layer: "{:g} m of {:g} over {:g}".format(*layer)
)
def test_every_mode_above_a_soft_layer_is_counted(
    layer: tuple[float, float, float], wave_type: WaveType
) -> None:
    thickness, vs, half_space = layer
    model = _of_vs([thickness, 1_000.0], [vs, half_space])
    curves = _count(1.0 / HIGH, model, 5, wave_type)

    missed = _misses(model, 1.0 / HIGH, curves, wave_type)

    assert curves.shape == (6, HIGH.size)
    assert not missed, "\n".join(missed)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize(
    "layers", CUSPED, ids=lambda layers: "{:g} m of {:g}, {:g} m of {:g} over {:g}".format(*layers)
)
def test_the_roots_either_side_of_a_cusp_are_counted(
    layers: tuple[float, float, float, float, float], wave_type: WaveType
) -> None:
    crust, crust_vs, soft, soft_vs, half_space = layers
    model = _of_vs([crust, soft, 1_000.0], [crust_vs, soft_vs, half_space])
    curves = _count(1.0 / FINE_FROM_10, model, 5, wave_type)

    missed = _misses(model, 1.0 / FINE_FROM_10, curves, wave_type)

    assert not missed, "\n".join(missed)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("layers", BURIED, ids=lambda layers: f"{len(layers[0])} layers")
def test_the_resonances_behind_stiff_layers_are_counted(
    layers: tuple[list[float], list[float]], wave_type: WaveType
) -> None:
    thickness, vs = layers
    model = _of_vs([*thickness, 1_000.0], vs)
    curves = _count(PERIODS, model, 5, wave_type)

    missed = _misses(model, PERIODS, curves, wave_type)

    assert not missed, "\n".join(missed)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("layers", COUPLED, ids=lambda layers: f"{len(layers[0])} layers")
def test_the_resonances_of_two_coupled_waveguides_are_counted(
    layers: tuple[list[float], list[float]], wave_type: WaveType
) -> None:
    thickness, vs = layers
    model = _of_vs([*thickness, 1_000.0], vs)
    curves = _count(PERIODS, model, 5, wave_type)

    missed = _misses(model, PERIODS, curves, wave_type)

    assert not missed, "\n".join(missed)


def test_two_rayleigh_roots_closer_than_the_tolerance_are_both_counted() -> None:
    # Near 47.6907 Hz the resonances of the second buried ground's two waveguides cross, mode 3 and
    # mode 4 closer than the tolerance: a plain scan every 1e-6 m/s shows the two sign changes, and
    # the count has a root for each.
    thickness, vs = BURIED[1]
    model = _of_vs([*thickness, 1_000.0], vs)

    for frequency in (47.6906, 47.6907, 47.6908):
        period = 1.0 / frequency
        counted = _count(np.array([period]), model, 5, "rayleigh")[:, 0]
        span = 2 * sigpipe_core.TOLERANCE * counted[3]
        cs = np.arange(counted[3] - span, counted[3] + span, 1e-6)
        below = np.array(
            [
                sigpipe_core.period_equation(period, float(c), *model, wave_type="rayleigh") < 0
                for c in cs
            ]
        )
        changes = cs[1:][below[1:] != below[:-1]]

        assert changes.size == 2, (frequency, counted.tolist(), changes.tolist())
        np.testing.assert_allclose(counted[3:5], changes, rtol=2 * sigpipe_core.TOLERANCE, atol=0.0)


def test_a_root_beside_which_the_equation_overshoots_is_counted() -> None:
    thickness, vs = OVERSHOT
    model = _of_vs([*thickness, 1_000.0], vs)
    periods = np.array([1 / 63.5])
    curves = _count(periods, model, 5, "rayleigh")

    missed = _misses(model, periods, curves, "rayleigh")

    assert not missed, "\n".join(missed)
    assert abs(curves[3, 0] - 243.565) < 1e-3


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("frequency", [100.0, 120.0])
@pytest.mark.parametrize(
    "layer", LADDERS, ids=lambda layer: "{:g} m of {:g} over {:g}".format(*layer)
)
def test_the_modes_a_few_mm_s_above_a_very_soft_layers_vs_are_counted(
    layer: tuple[float, float, float], frequency: float, wave_type: WaveType
) -> None:
    thickness, vs, half_space = layer
    model = _of_vs([thickness, 1_000.0], [vs, half_space])
    period = 1.0 / frequency
    counted = _count(np.array([period]), model, 5, wave_type)[:, 0]

    # The sign changes of a plain scan from the layer's Vs to past the highest root counted.
    step = LADDER_VELOCITY_STEP
    cs = np.arange(vs, counted[-1] + 10 * step, step)
    below = np.array(
        [
            sigpipe_core.period_equation(period, float(c), *model, wave_type=wave_type) < 0
            for c in cs
        ]
    )
    rungs = cs[1:][below[1:] != below[:-1]]

    above = counted[counted > vs]
    # Rayleigh mode 0 lies below the layer's Vs.
    assert above.size == (5 if wave_type == "rayleigh" else 6)
    assert rungs.size >= above.size
    np.testing.assert_allclose(
        above, rungs[: above.size], rtol=4 * sigpipe_core.TOLERANCE, atol=step
    )


@pytest.mark.parametrize("velocity_step", [VELOCITY_STEP, sigpipe_core.FINE_VELOCITY_STEP])
@pytest.mark.parametrize("frequency", [35.5, 36.0])
def test_mode_0_asked_alone_is_the_slowest_of_three_roots_in_one_step(
    frequency: float, velocity_step: float
) -> None:
    thickness, vs = TRIPLET
    model = _of_vs([*thickness, 1_000.0], vs)
    periods = np.array([1.0 / frequency])
    # The sign changes of a plain scan every 2e-6 m/s across the three roots.
    cs = np.arange(236.9, 237.3, 2e-6)
    below = np.array(
        [
            sigpipe_core.period_equation(periods[0], float(c), *model, wave_type="rayleigh") < 0
            for c in cs
        ]
    )
    roots = cs[1:][below[1:] != below[:-1]]

    alone = _count(periods, model, 0, "rayleigh", velocity_step)[0]
    # Each mode located as a curve asks it, as the highest of the modes it locates.
    each = [
        sigpipe_core.located_curves(
            periods,
            *model,
            mode,
            wave_type="rayleigh",
            velocity_type="phase",
            velocity_step=velocity_step,
        )[mode]
        for mode in range(3)
    ]

    assert roots.size == 3
    np.testing.assert_allclose(alone, roots[:1], rtol=2 * sigpipe_core.TOLERANCE, atol=0.0)
    for velocity, root in zip(each, roots, strict=True):
        np.testing.assert_allclose(velocity, root, rtol=2 * sigpipe_core.TOLERANCE, atol=0.0)


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("model", list(CROWDED.values()), ids=list(CROWDED))
def test_a_mode_is_the_same_whatever_the_highest_mode_asked(
    model: Model, wave_type: WaveType
) -> None:
    for velocity_step in (VELOCITY_STEP, sigpipe_core.FINE_VELOCITY_STEP):
        most = _count(PERIODS, model, 7, wave_type, velocity_step)

        for max_mode in range(7):
            curves = _count(PERIODS, model, max_mode, wave_type, velocity_step)
            np.testing.assert_allclose(
                curves,
                most[: max_mode + 1],
                rtol=1e-5,
                atol=0.0,
                equal_nan=True,
                err_msg=f"max_mode {max_mode}, velocity_step {velocity_step}",
            )


def test_the_count_ends_where_two_love_roots_lie_closer_than_its_tolerance() -> None:
    # From 107.963 to 107.9638 Hz the Love modes of x62's two soft layers cross, mode 0 and mode 1
    # closer than the tolerance: the count, run apart, ends there, with mode 0 alone asked too.
    model = _model(next(ground for ground in GROUNDS if ground["name"] == "line121_x62"))
    periods = 1.0 / np.array([107.963, 107.9632, 107.9634, 107.9636, 107.9638])

    curves, mode_0 = _counted_apart(
        model,
        periods,
        "(sigpipe_core.mode_curves(periods, *model, n, wave_type='love', velocity_type='phase')"
        " for n in (2, 0))",
    )

    assert not _misses(model, periods, curves, "love")
    np.testing.assert_allclose(mode_0[0], curves[0], rtol=2 * sigpipe_core.TOLERANCE, atol=0.0)


def test_the_count_ends_on_any_ground() -> None:
    # Grounds the count makes little or nothing of, at periods from a nanosecond to 30 years.
    grounds = [
        _of_vs([10.0, 1_000.0], [200.0, float("inf")]),
        _of_vs([10.0, 10.0, 1_000.0], [200.0, float("nan"), 600.0]),
        _of_vs([0.0, 10.0, 1_000.0], [300.0, 200.0, 600.0]),
        _of_vs([10.0, 10.0, 1_000.0], [200.0, 0.0, 600.0]),
        _of_vs([1.0e5, 1_000.0], [200.0, 800.0]),
    ]
    periods = np.array([1e-9, 1 / 120, 1 / 5, 1e9])

    for model in grounds:
        counted = _counted_apart(
            model,
            periods,
            "(sigpipe_core.mode_curves(periods, *model, 5, wave_type=w, velocity_type='phase')"
            " for w in ('rayleigh', 'love'))",
        )

        assert [curves.shape for curves in counted] == [(6, periods.size)] * 2


def test_the_count_ends_on_any_step() -> None:
    # A step below the floats' resolution at the floor, through each of the core's calls: taken as
    # a tolerance of the top, it gives the roots the fine step gives. And a half-space so fast that
    # the caller's step would take billions of samples to its top.
    model = _of_vs([20.0, 1_000.0], [150.0, 800.0])
    periods = np.array([1 / 60])
    fine = _count(periods, model, 0, "rayleigh", sigpipe_core.FINE_VELOCITY_STEP)[0]
    keywords = "wave_type='rayleigh', velocity_type='phase', velocity_step=1e-15"

    counted = _counted_apart(
        model,
        periods,
        f"(sigpipe_core.mode_curves(periods, *model, 0, {keywords})[0],"
        f" sigpipe_core.located_curves(periods, *model, 0, {keywords})[0],"
        " sigpipe_core.phase_dispersion("
        "periods, *model, 0, wave_type='rayleigh', velocity_step=1e-15)[1])",
    )
    fastest = _counted_apart(
        _of_vs([10.0, 1_000.0], [200.0, 1e10]),
        np.array([1.0]),
        "(sigpipe_core.mode_curves(periods, *model, 5, wave_type='love', velocity_type='phase'),)",
    )

    for curve in counted:
        np.testing.assert_allclose(curve, fine, rtol=2 * sigpipe_core.TOLERANCE, atol=0.0)
    assert fastest[0].shape == (6, 1)


@pytest.mark.parametrize("ground", GROUNDS[:3], ids=lambda ground: ground["name"])
def test_the_curves_are_the_same_on_any_number_of_threads(ground: Ground) -> None:
    model = _model(ground)
    one = _count(PERIODS, model, 3, "rayleigh")

    for thread_count in (2, 5, 1_000):
        np.testing.assert_array_equal(
            _count(PERIODS, model, 3, "rayleigh", thread_count=thread_count), one
        )
    np.testing.assert_array_equal(
        _count(PERIODS[:1], model, 3, "rayleigh", thread_count=4), one[:, :1]
    )


def test_the_core_refuses_no_thread() -> None:
    model = _of_vs([20.0, 1_000.0], [150.0, 800.0])

    with pytest.raises(ValueError, match="thread_count must be 1 or more"):
        _count(np.array([1 / 60]), model, 0, "rayleigh", thread_count=0)


@pytest.mark.parametrize("velocity_step", [0.0, -5.0, float("nan"), float("inf")])
def test_the_core_refuses_a_step_that_is_not_positive_and_finite(velocity_step: float) -> None:
    model = _of_vs([20.0, 1_000.0], [150.0, 800.0])
    periods = np.array([1 / 60])

    calls = [
        lambda: _count(periods, model, 0, "rayleigh", velocity_step),
        lambda: sigpipe_core.located_curves(
            periods,
            *model,
            0,
            wave_type="rayleigh",
            velocity_type="phase",
            velocity_step=velocity_step,
        ),
        lambda: sigpipe_core.phase_dispersion(
            periods, *model, 0, wave_type="rayleigh", velocity_step=velocity_step
        ),
    ]

    for call in calls:
        with pytest.raises(ValueError, match="velocity_step must be positive and finite"):
            call()


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("ground", LINE_GROUNDS, ids=lambda ground: ground["name"])
def test_mode_0_has_no_isolated_spike_along_grid(ground: Ground, wave_type: WaveType) -> None:
    mode_0 = _count(PERIODS, _model(ground), 0, wave_type)[0]  # by GRID's order

    spikes = _spikes(mode_0)

    assert not spikes, [(float(GRID[i]), float(mode_0[i])) for i in spikes]


@pytest.mark.parametrize(
    "ground",
    [ground for ground in GROUNDS if ground["line"] == 121],
    ids=lambda ground: ground["name"],
)
def test_a_modes_velocity_is_the_same_on_any_axis(ground: Ground) -> None:
    model = _model(ground)
    shared = np.arange(10.0, 61.0, 10.0)  # Hz, on both axes

    curves = [
        _count(1.0 / axis, model, 2, "rayleigh")[:, np.isin(axis, shared)]
        for axis in (FINE_FROM_10, QUARTER_FROM_5)
    ]

    assert curves[0].shape == (3, shared.size)
    np.testing.assert_allclose(curves[0], curves[1], rtol=1e-5, atol=0.0, equal_nan=True)


# Where a mode's branch folds back, a root of negative group velocity lies beside one of positive:
# the modes below a velocity do not see the pair, a scan of the period equation does. Draws of the
# families (as the comparison draws them) that fold at the frequency given (Hz, on FINE_FROM_10).
FOLDED_DRAWS = [
    ("steps", 28, 11.8),
    ("steps", 41, 16.4),
    ("steps", 46, 18.0),
    ("shallow_bedrock", 35, 35.2),
    ("shallow_bedrock", 38, 23.2),
    ("deep_bedrock", 9, 10.8),
]


def _drawn(family: str, seed: int) -> Model:
    """The family's draw `seed`."""
    thicknesses, compressional_velocities, shear_velocities, densities = drawn(family, seed)
    return (
        np.array(thicknesses),
        np.array(compressional_velocities),
        np.array(shear_velocities),
        np.array(densities),
    )


def test_mode_0_is_the_slowest_root_where_its_own_branch_folds() -> None:
    # 5.6, 0.9 and 7.3 m of Vs 755, 394 and 113 m/s over 1058 m/s: at 5.4 Hz the period equation
    # changes sign at 328.7, 490.6, 702.0 and 955.9 m/s, mode 0's branch folding back past the
    # first. Asked alone, by increasing period (from 8 Hz) and by decreasing period (from 4 Hz).
    model = (
        np.array([5.6, 0.9, 7.3, 1_000.0]),
        np.array([1_345.0, 1_253.0, 385.0, 2_337.0]),
        np.array([755.0, 394.0, 113.0, 1_058.0]),
        np.full(4, 1_900.0),
    )
    for axis in (np.array([5.4]), np.arange(40, 26, -1) / 5.0, np.arange(20, 28) / 5.0):
        at = np.flatnonzero(axis == 5.4)

        curves = _count(1.0 / axis, model, 1, "rayleigh")

        assert _misses(model, 1.0 / axis[at], curves[:, at], "rayleigh") == [], axis


@pytest.mark.parametrize("draw", FOLDED_DRAWS, ids=lambda draw: f"{draw[0]}#{draw[1]}")
def test_a_folded_pair_is_counted_on_any_axis(draw: tuple[str, int, float]) -> None:
    family, seed, folds_hz = draw
    model = _drawn(family, seed)
    at = np.flatnonzero(np.isclose(FINE_FROM_10, folds_hz))

    down = _count(1.0 / FINE_FROM_10, model, 2, "rayleigh")  # as the synthetic modes ask
    up = _count(1.0 / FINE_FROM_10[::-1], model, 2, "rayleigh")[:, ::-1]
    alone = np.column_stack(
        [_count(np.array([1.0 / f]), model, 2, "rayleigh")[:, 0] for f in FINE_FROM_10]
    )

    assert _misses(model, 1.0 / FINE_FROM_10[at], down[:, at], "rayleigh") == []
    np.testing.assert_allclose(up, down, rtol=1e-5, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(alone, down, rtol=1e-5, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_phase_dispersion_reads_the_count(ground: Ground) -> None:
    # The samplers' located_curves locates its roots from the period before (test_core_located).
    model = _model(ground)
    periods = np.sort(PERIODS)  # increasing, as phase_dispersion takes them
    for mode in range(3):
        row = _count(periods, model, mode, "rayleigh")[mode]

        found, dispersion = sigpipe_core.phase_dispersion(
            periods, *model, mode, wave_type="rayleigh"
        )

        exists = np.isfinite(row)
        np.testing.assert_array_equal(found, periods[exists])
        np.testing.assert_array_equal(dispersion, row[exists])


def test_the_core_has_one_search() -> None:
    """The old tracked search is gone with its switch: SIGPIPE_CORE_SEARCH=tracked changes no
    curve, on the line-121 ground where the old search derailed by more than 20 %."""
    ground = next(
        ground
        for ground in GROUNDS
        if ground["line"] == 121 and "fine_from_10" in ground["derails_on"]
    )
    model = _model(ground)
    periods = np.sort(1.0 / FINE_FROM_10)
    count = _count(periods, model, 0, "rayleigh", sigpipe_core.FINE_VELOCITY_STEP)[0]
    script = (
        "import json, numpy as np, sigpipe_core\n"
        f"model = [np.array(column) for column in {json.dumps([c.tolist() for c in model])}]\n"
        f"periods = np.array({json.dumps(periods.tolist())})\n"
        "found, velocity = sigpipe_core.phase_dispersion(periods, *model, 0,"
        " wave_type='rayleigh', velocity_step=sigpipe_core.FINE_VELOCITY_STEP)\n"
        "print(json.dumps([hasattr(sigpipe_core, 'search'), found.tolist(), velocity.tolist()]))\n"
    )

    done = _run(script, SIGPIPE_CORE_SEARCH="tracked")

    assert done.returncode == 0, done.stderr
    has_search, found, velocity = json.loads(done.stdout)
    assert not has_search
    np.testing.assert_array_equal(found, periods)
    np.testing.assert_array_equal(velocity, count)
