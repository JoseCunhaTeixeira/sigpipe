"""The core's root count (sigpipe-core's mode_curves): every mode counted from the bottom of each
period's period equation, as the fine scan counts it, on grounds where modes crowd and today's
tracked search derailed (data/crowded_grounds.json: step 0's library lines 121 and 205, and four
grounds made by hand); a mode's velocity the same on any frequency axis; the old APIs reading
the count; and SIGPIPE_CORE_SEARCH selecting the tracked search, read once a process."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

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

type Model = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _model(ground: Ground) -> Model:
    """The ground as the core takes it: thicknesses, Vp, Vs, densities."""
    return (
        np.array(ground["thickness_km"]),
        np.array(ground["vp_km_s"]),
        np.array(ground["vs_km_s"]),
        np.array(ground["rho_g_cm3"]),
    )


def _run(script: str, search: str | None) -> subprocess.CompletedProcess[str]:
    """`script` run by this Python, SIGPIPE_CORE_SEARCH set to `search` (None: unset)."""
    env = {key: value for key, value in os.environ.items() if key != "SIGPIPE_CORE_SEARCH"}
    if search is not None:
        env["SIGPIPE_CORE_SEARCH"] = search
    return subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60
    )


@pytest.mark.parametrize("ground", GROUNDS, ids=lambda ground: ground["name"])
def test_every_mode_is_counted_from_the_bottom_on_crowded_grounds(ground: Ground) -> None:
    max_mode = 2 if ground["line"] is not None else 5
    model = _model(ground)

    coarse = sigpipe_core.mode_curves(PERIODS, *model, max_mode, dc=0.005)
    fine = sigpipe_core.mode_curves(PERIODS, *model, max_mode, dc=sigpipe_core.FINE_DC)

    assert coarse.shape == (max_mode + 1, PERIODS.size)
    np.testing.assert_allclose(coarse, fine, rtol=1e-5, atol=0.0, equal_nan=True)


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
