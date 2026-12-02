"""The core's root count (sigpipe-core's mode_curves): every mode counted from the bottom of each
period's period equation, Rayleigh and Love, on grounds where modes crowd and today's tracked
search derailed (data/crowded_grounds.json: step 0's library lines 121 and 205, and four grounds
made by hand): as the count's own fine scan counts them, and as a plain scan of the period
equation, written here on its own, finds them, M0 without an isolated spike along GRID; a mode's
velocity the same on any frequency axis; the old APIs reading the count; and SIGPIPE_CORE_SEARCH
selecting the tracked search, read once a process."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pytest
import sigpipe_core

from sigpipe.synthetic.modes import GRID


class Ground(TypedDict):
    """A ground of the fixture, in km, km/s and g/cm³, the half-space last; its line and x (m)
    in step 0's library, and the axes today's tracked search derails on there (none for the
    grounds made by hand)."""

    name: str
    line: int | None
    x_m: float | None
    derails_on: list[str]
    thickness_km: list[float]
    vp_km_s: list[float]
    vs_km_s: list[float]
    rho_g_cm3: list[float]


GROUNDS: list[Ground] = json.loads(
    (Path(__file__).parent / "data" / "crowded_grounds.json").read_text(encoding="utf-8")
)
PERIODS = 1.0 / np.asarray(GRID)  # s, by decreasing period: the count takes any order
# The axes the old search's derailments were found on, to 60 Hz (exact decimals, so that the
# frequencies they share are the same floats).
FINE_FROM_10 = np.arange(100, 601) / 10.0  # Hz, 0.1 Hz from 10 Hz
QUARTER_FROM_5 = np.arange(20, 241) / 4.0  # Hz, 0.25 Hz from 5 Hz

# The plain scan the count is checked against: the period equation every 0.1 m/s from surf96's
# floor (a grid holding the count's fine steps, so that it sees whatever dip they see), and each
# dip of its samples sampled again across its two steps, a thousand times as finely.
REFERENCE_DC = 1e-4  # km/s
DIP_SAMPLES = 2000

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
type Wave = Literal["rayleigh", "love"]
WAVES: tuple[Wave, ...] = ("rayleigh", "love")
LINE_GROUNDS = [ground for ground in GROUNDS if ground["line"] is not None]


def _model(ground: Ground) -> Model:
    """The ground as the core takes it: thicknesses, Vp, Vs, densities."""
    return (
        np.array(ground["thickness_km"]),
        np.array(ground["vp_km_s"]),
        np.array(ground["vs_km_s"]),
        np.array(ground["rho_g_cm3"]),
    )


def _bounds(model: Model) -> tuple[float, float]:
    """surf96's floor and top (km/s), found here on their own: 0.9 times the half-space Rayleigh
    velocity of the slowest layer (a fluid layer's P velocity where that is the slowest), and the
    fastest Vs."""
    _, vp, vs, _ = model
    slowest = min(range(vs.size), key=lambda i: vs[i] if vs[i] > 0.01 else vp[i])
    if vs[slowest] <= 0.01:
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


def _plain_roots(
    model: Model, period: float, wave: Wave, up_to: float
) -> list[tuple[float, float]]:
    """Brackets (km/s) of the sign changes of the period equation at `period`, from surf96's floor
    to `up_to` (the top at most, sampled itself): those of a scan by REFERENCE_DC, and those of
    each dip of its samples (three of one sign, the middle least in magnitude), sampled again by
    DIP_SAMPLES across its two steps."""
    floor, top = _bounds(model)
    end = min(up_to, top)
    cs = np.minimum(floor + REFERENCE_DC * np.arange(int((end - floor) / REFERENCE_DC) + 2), top)

    def equation(cs: np.ndarray) -> np.ndarray:
        return np.array(
            [sigpipe_core.period_equation(period, float(c), *model, wave=wave) for c in cs]
        )

    values = equation(cs)
    negative = values < 0
    brackets = [
        (float(cs[i - 1]), float(cs[i]))
        for i in range(1, cs.size)
        if negative[i - 1] != negative[i]
    ]
    magnitude = np.abs(values)
    for i in range(1, cs.size - 1):
        if (
            negative[i - 1] == negative[i] == negative[i + 1]
            and magnitude[i] < magnitude[i - 1]
            and magnitude[i] < magnitude[i + 1]
        ):
            fine = np.linspace(cs[i - 1], cs[i + 1], DIP_SAMPLES + 1)
            below = equation(fine) < 0
            brackets += [
                (float(fine[j - 1]), float(fine[j]))
                for j in range(1, fine.size)
                if below[j - 1] != below[j]
            ]
    return sorted(brackets)


def _changes_sign(model: Model, period: float, wave: Wave, root: float, top: float) -> bool:
    """Whether the period equation changes sign within 4 tolerances of `root` (to `top` at most),
    sampled 80 times across them, so that a pair closer than that shows too."""
    span = 4 * sigpipe_core.TOLERANCE * root
    cs = np.linspace(root - span, min(root + span, top), 81)
    below = np.array(
        [sigpipe_core.period_equation(period, float(c), *model, wave=wave) < 0 for c in cs]
    )
    return bool((below[1:] != below[:-1]).any())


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


def _run(script: str, search: str | None) -> subprocess.CompletedProcess[str]:
    """`script` run by this Python, SIGPIPE_CORE_SEARCH set to `search` (None: unset)."""
    env = {key: value for key, value in os.environ.items() if key != "SIGPIPE_CORE_SEARCH"}
    if search is not None:
        env["SIGPIPE_CORE_SEARCH"] = search
    return subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )


@pytest.mark.parametrize("wave", WAVES)
@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_every_mode_is_counted_from_the_bottom_on_crowded_grounds(
    ground: Ground, wave: Wave
) -> None:
    max_mode = 2 if ground["line"] is not None else 5
    model = _model(ground)

    coarse = sigpipe_core.mode_curves(PERIODS, *model, max_mode, wave=wave, dc=0.005)
    fine = sigpipe_core.mode_curves(PERIODS, *model, max_mode, wave=wave, dc=sigpipe_core.FINE_DC)

    assert coarse.shape == (max_mode + 1, PERIODS.size)
    np.testing.assert_allclose(coarse, fine, rtol=1e-5, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("wave", WAVES)
@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_every_sign_change_below_the_highest_root_is_counted(ground: Ground, wave: Wave) -> None:
    # Every root the plain scan finds below the count's highest root is counted (each by a root
    # of its own), and every root counted is one: the equation changes sign within 4 tolerances
    # of it. The count may find more than the plain scan: pairs too close for its samples.
    max_mode = 2 if ground["line"] is not None else 5
    model = _model(ground)
    top = _bounds(model)[1]
    curves = sigpipe_core.mode_curves(PERIODS, *model, max_mode, wave=wave, dc=0.005)

    missed: list[str] = []
    for period, column in zip(PERIODS, curves.T, strict=True):
        roots = column[np.isfinite(column)]
        if roots.size == 0:
            continue
        tolerance = 4 * sigpipe_core.TOLERANCE * float(roots[-1])
        brackets = _plain_roots(model, float(period), wave, float(roots[-1]) + 3 * REFERENCE_DC)
        unmatched = iter(roots.tolist())
        uncounted = [
            (lo, hi)
            for lo, hi in brackets
            if lo <= roots[-1] + tolerance
            and not any(lo - tolerance <= root <= hi + tolerance for root in unmatched)
        ]
        spurious = [
            root
            for root in roots.tolist()
            if not _changes_sign(model, float(period), wave, root, top)
        ]
        if uncounted or spurious:
            missed.append(
                f"{1 / period:.1f} Hz: counted {np.round(roots, 6).tolist()}, plain roots not "
                f"counted {[round((lo + hi) / 2, 6) for lo, hi in uncounted]}, counted roots "
                f"with no sign change {spurious}"
            )

    assert not missed, "\n".join(missed)


@pytest.mark.parametrize("wave", WAVES)
@pytest.mark.parametrize("ground", LINE_GROUNDS, ids=lambda ground: ground["name"])
def test_m0_has_no_isolated_spike_along_grid(ground: Ground, wave: Wave) -> None:
    m0 = sigpipe_core.mode_curves(PERIODS, *_model(ground), 0, wave=wave)[0]  # by GRID's order

    spikes = _spikes(m0)

    assert not spikes, [(float(GRID[i]), float(m0[i])) for i in spikes]


@pytest.mark.parametrize(
    "ground",
    [ground for ground in GROUNDS if ground["line"] == 121],
    ids=lambda ground: ground["name"],
)
def test_a_modes_velocity_is_the_same_on_any_axis(ground: Ground) -> None:
    model = _model(ground)
    shared = np.arange(10.0, 61.0, 10.0)  # Hz, on both axes

    curves = [
        sigpipe_core.mode_curves(1.0 / axis, *model, 2)[:, np.isin(axis, shared)]
        for axis in (FINE_FROM_10, QUARTER_FROM_5)
    ]

    assert curves[0].shape == (3, shared.size)
    np.testing.assert_allclose(curves[0], curves[1], rtol=1e-5, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_the_old_apis_read_the_count(ground: Ground) -> None:
    model = _model(ground)
    periods = np.sort(PERIODS)  # increasing, as phase_dispersion takes them
    for mode in range(3):
        row = sigpipe_core.mode_curves(periods, *model, mode, dc=0.005)[mode]

        velocity = sigpipe_core.rayleigh_phase(periods, *model, mode, 0.005)
        found, dispersion = sigpipe_core.phase_dispersion(periods, *model, mode, dc=0.005)

        assert velocity is not None
        np.testing.assert_array_equal(velocity, np.where(np.isnan(row), 0.0, row))
        exists = np.isfinite(row)
        np.testing.assert_array_equal(found, periods[exists])
        np.testing.assert_array_equal(dispersion, row[exists])


def test_the_switch_selects_the_old_search() -> None:
    ground = next(
        ground
        for ground in GROUNDS
        if ground["line"] == 121 and "fine_from_10" in ground["derails_on"]
    )
    model = _model(ground)
    periods = np.sort(1.0 / FINE_FROM_10)
    count = sigpipe_core.mode_curves(periods, *model, 0, dc=sigpipe_core.FINE_DC)[0]
    script = (
        "import json, numpy as np, sigpipe_core\n"
        f"model = [np.array(column) for column in {json.dumps([c.tolist() for c in model])}]\n"
        f"periods = np.array({json.dumps(periods.tolist())})\n"
        "found, velocity = sigpipe_core.phase_dispersion(periods, *model, 0, dc=sigpipe_core.FINE_DC)\n"
        "print(json.dumps([sigpipe_core.search(), found.tolist(), velocity.tolist()]))\n"
    )

    tracked = _run(script, "tracked")
    unset = _run("import sigpipe_core\nprint(sigpipe_core.search())", None)
    bogus = _run(script, "bogus")

    assert tracked.returncode == 0, tracked.stderr
    search, found, velocity = json.loads(tracked.stdout)
    assert search == "tracked"
    old = np.full(periods.size, np.nan)
    old[np.searchsorted(periods, found)] = velocity
    assert np.nanmax(np.abs(old - count) / count) > 0.2
    assert unset.returncode == 0, unset.stderr
    assert unset.stdout.strip() == "count"
    assert bogus.returncode != 0
    assert "count" in bogus.stderr and "tracked" in bogus.stderr
