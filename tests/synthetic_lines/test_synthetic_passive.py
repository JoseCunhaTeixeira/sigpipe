"""The synthetic passive records (sigpipe.synthetic.passive): distant noise sources, and a passing
vehicle, whose waves travel through the line's ground along its modes, with the shots' constant Q.
Their records follow the line's true (attenuated) M0, the vehicle's with the delay and the Doppler
of its motion; a seed gives the same records."""

import dataclasses
from typing import Any

import numpy as np
import pytest

from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.synthetic import passive
from sigpipe.synthetic.grounds import Ground, Lateral, LineGround, draw_variation
from sigpipe.synthetic.modes import GRID, group_velocities, path_slowness, phase_velocities
from sigpipe.synthetic.passive import NoiseField, synthesize_passive, synthesize_vehicle
from sigpipe.synthetic.shots import (
    attenuated_phase_velocities,
    attenuated_velocities,
    green,
    mode_weights,
    shifted_frequencies,
    wavenumbers,
)

# Soft soil 15 m deep over a stiffer half-space: its M0 runs from 30 m wavelengths at 10 Hz to
# 5 m at 40 Hz, within the spread and above its spatial Nyquist; its M1 begins at 9 Hz, and its
# slowest waves (M0's group velocity near 21 Hz) travel at 179 m/s.
DEEP_SOIL = Ground(
    thickness=(5.0, 10.0, 10.0),
    vs=(220.0, 300.0, 450.0),
    vp=(550.0, 700.0, 1100.0),
    rho=(1750.0, 1850.0, 2000.0),
)
# The shots' soil: interfaces at 2 and 6 m over a stiff half-space, its M1 from 12.5 Hz, its
# slowest waves (M0's group velocity near 20 Hz) at 98 m/s.
SOIL = Ground(
    thickness=(2.0, 4.0, 10.0),
    vs=(150.0, 250.0, 600.0),
    vp=(400.0, 600.0, 1400.0),
    rho=(1700.0, 1800.0, 2000.0),
)
# A half-space: M0 at 0.9325 Vs at every frequency (vp/vs = 2), no higher mode.
HALF_SPACE = Ground(
    thickness=(10.0, 10.0), vs=(300.0, 300.0), vp=(600.0, 600.0), rho=(1800.0, 1800.0)
)
RAYLEIGH = 0.9325 * 300.0
RECEIVERS = np.arange(24) * 2.0
SAMPLING_HZ = 500.0
Q = 30.0
EVERY_DIRECTION = NoiseField(
    sources=100,
    distance_m=(100.0, 150.0),
    azimuth_spread_deg=360.0,
    azimuth_deg=0.0,
    band=(5.0, 50.0),
)
# From beyond the line's start (azimuth 180), within 15 degrees of its axis.
FROM_THE_START = dataclasses.replace(EVERY_DIRECTION, azimuth_spread_deg=30.0, azimuth_deg=180.0)


def varying(ground: Ground, span_m: tuple[float, float], seed: int = 0) -> LineGround:
    """A line whose `ground` varies over `span_m` (m; a drawn variation), the same beyond."""
    variation = draw_variation(ground.n_layers, span_m, np.random.default_rng(seed))
    return LineGround(Lateral.VARYING, ground, ground, *span_m, variation=variation)


def uniform(ground: Ground) -> LineGround:
    return LineGround(Lateral.NONE, ground, ground, 0.0, 0.0)


def correlations(
    xt: np.ndarray, band: tuple[float, float] = (5.0, 50.0), segment_s: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """The correlations of each receiver with the first, as a passive pipeline makes them: the
    record cut into segments, each whitened in `band`, correlated without wrapping, and stacked.
    Their causal and acausal parts, each from lag 0 to the segment's length."""
    n = round(segment_s * SAMPLING_HZ)
    segments = xt[:, : xt.shape[1] // n * n].reshape(xt.shape[0], -1, n)
    spectra = np.fft.rfft(segments, axis=2)
    f = np.fft.rfftfreq(n, 1 / SAMPLING_HZ)
    inside = (f >= band[0]) & (f <= band[1])
    whitened = np.fft.irfft(np.where(inside, spectra / (np.abs(spectra) + 1e-300), 0.0), n, axis=2)
    padded = np.fft.rfft(whitened, n=2 * n, axis=2)
    full = np.fft.irfft((padded * np.conj(padded[:1])).sum(axis=1), 2 * n, axis=1)
    return full[:, :n], np.concatenate((full[:, :1], full[:, :-n:-1]), axis=1)


def ridge(
    corr: np.ndarray, fmin: float = 10.0, fmax: float = 40.0
) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (Hz) and velocities (m/s) of the phase-shift image's maximum of `corr`."""
    fs, vs, image = phase_shift(
        corr, SAMPLING_HZ, RECEIVERS - RECEIVERS[0], fmin=fmin, fmax=fmax, vmin=50.0,
        vmax=1000.0, nv=1901,
    )  # fmt: skip
    return fs.astype(np.float64), vs[image.argmax(axis=1)].astype(np.float64)


def off_m0(ground: Ground, fs: np.ndarray, picked: np.ndarray, q: float = Q) -> float:
    """The median relative distance of `picked` from the ground's true (attenuated) M0."""
    true = attenuated_phase_velocities(ground, 0, fs, q)
    return float(np.median(np.abs(picked / true - 1)))


def field_record(
    field: NoiseField = EVERY_DIRECTION,
    line: LineGround | None = None,
    duration_s: float = 30.0,
    seed: int = 0,
) -> np.ndarray:
    return synthesize_passive(
        uniform(DEEP_SOIL) if line is None else line,
        RECEIVERS,
        SAMPLING_HZ,
        duration_s,
        field,
        np.random.default_rng(seed),
        q=Q,
    )


def vehicle_record(
    speed_mps: float = 20.0,
    line: LineGround | None = None,
    duration_s: float = 10.0,
    seed: int = 0,
    **keywords: float | tuple[float, float],
) -> np.ndarray:
    return synthesize_vehicle(
        uniform(DEEP_SOIL) if line is None else line,
        RECEIVERS,
        SAMPLING_HZ,
        duration_s,
        speed_mps,
        np.random.default_rng(seed),
        **{"q": Q, **keywords},
    )


def lag_s(a: np.ndarray, b: np.ndarray, most_s: float) -> float:
    """The lag (s) of trace `a` behind trace `b` that best aligns them, within ±most_s, to a
    fraction of a sample (the correlation's peak, fitted by a parabola)."""
    n = a.size
    spectrum = np.fft.rfft(a, 2 * n) * np.conj(np.fft.rfft(b, 2 * n))
    corr = np.fft.irfft(spectrum, 2 * n)
    most = round(most_s * SAMPLING_HZ)
    lags = np.concatenate((np.arange(-most, 0), np.arange(most + 1)))
    values = corr[lags]
    i = int(np.argmax(values))
    shift = 0.0
    if 0 < i < lags.size - 1:
        left, mid, right = values[i - 1], values[i], values[i + 1]
        shift = 0.5 * (left - right) / (left - 2 * mid + right)
    return float((lags[i] + shift) / SAMPLING_HZ)


# --- the distant noise field


def test_isotropic_noise_correlations_follow_the_true_m0() -> None:
    # 120 s, 24 receivers 2 m apart, 100 sources from every direction, 500 Hz: the correlations
    # of each receiver with the first, stacked over 1 s segments (both sides: the sources lie
    # all round), then phase-shifted. An isotropic field's correlations converge slowly (their
    # coherence decays as J0(kx), about 0.13 on the far traces at 30 Hz): 30 s leaves the
    # ridge's median within 5 % in 22 draws of 30, 120 s in 28.
    causal, acausal = correlations(field_record(duration_s=120.0))
    fs, picked = ridge(causal + acausal)
    assert off_m0(DEEP_SOIL, fs, picked) < 0.05


def test_one_sided_noise_still_makes_records_and_lopsided_correlations() -> None:
    xt = field_record(FROM_THE_START)
    assert np.isfinite(xt).all() and xt.std() > 0
    # Its waves travel towards the line's end: they reach the first receiver first, so the
    # correlations hold them at positive lags, and the truth still holds on that side.
    causal, acausal = correlations(xt)
    far = slice(12, None)
    assert (causal[far] ** 2).sum() > 5 * (acausal[far] ** 2).sum()
    fs, picked = ridge(causal)
    assert off_m0(DEEP_SOIL, fs, picked) < 0.03
    # From beyond the line's end, the other side.
    causal, acausal = correlations(
        field_record(dataclasses.replace(FROM_THE_START, azimuth_deg=0.0))
    )
    assert (acausal[far] ** 2).sum() > 5 * (causal[far] ** 2).sum()


def test_a_source_s_azimuth_is_the_direction_it_lies_in_from_the_line_s_middle() -> None:
    def lag_of_the_last_receiver(azimuth_deg: float) -> float:
        field = NoiseField(1, (200.0, 200.0), 0.0, azimuth_deg, (5.0, 50.0))
        xt = field_record(field, duration_s=10.0)
        return lag_s(xt[-1], xt[0], most_s=0.5)

    # Beyond the start (180), the waves reach the last receiver 46 m after the first (0.15 to
    # 0.25 s at the soil's velocities); beyond the end (0), before it; abeam (90, 270), with it.
    assert lag_of_the_last_receiver(180.0) > 0.1
    assert lag_of_the_last_receiver(0.0) < -0.1
    assert abs(lag_of_the_last_receiver(90.0)) < 0.01
    assert abs(lag_of_the_last_receiver(270.0)) < 0.01


def test_a_mode_with_a_cut_off_leaves_no_nan_and_is_in_the_records() -> None:
    assert np.isnan(phase_velocities(SOIL, 1, GRID)).any()  # M1 has a cut-off in the band
    xt = field_record(line=uniform(SOIL), duration_s=10.0)
    assert np.isfinite(xt).all() and xt.std() > 0


def test_a_source_among_the_receivers_is_floored_at_half_a_spacing() -> None:
    near = NoiseField(20, (0.0, 3.0), 360.0, 0.0, (5.0, 50.0))
    xt = field_record(near, duration_s=10.0)
    assert np.isfinite(xt).all()
    rms = np.sqrt((xt**2).mean(axis=1))
    assert rms[10:14].mean() > rms[[0, -1]].mean()  # the receivers nearest the sources loudest


def test_a_record_has_an_rms_of_1_and_a_seed_gives_the_same_record() -> None:
    xt = field_record(duration_s=10.0)
    assert xt.shape == (24, 5000) and xt.dtype == np.float64
    assert np.sqrt((xt**2).mean()) == pytest.approx(1.0)
    assert np.array_equal(xt, field_record(duration_s=10.0))
    assert not np.array_equal(xt, field_record(duration_s=10.0, seed=1))


def test_each_source_s_spectrum_is_its_own() -> None:
    # A source at one place, drawn again: only its spectrum changes, and the record's with it
    # (its tilt alone scales 10-20 Hz against 30-40 Hz by a fifth to five).
    field = NoiseField(1, (150.0, 150.0), 0.0, 180.0, (5.0, 50.0))

    def low_over_high(seed: int) -> float:
        xt = field_record(field, duration_s=10.0, seed=seed)
        power = (np.abs(np.fft.rfft(xt[0])) ** 2)[:2500].reshape(-1, 100).sum(axis=1)  # 10 Hz
        return float(power[1] / power[3])  # 10-20 Hz over 30-40 Hz

    ratios = [low_over_high(seed) for seed in range(4)]
    assert max(ratios) > 2 * min(ratios)


# Paths from lattice point to lattice point (of a metre and of 0.75 m: beyond the span, across
# it, a point) and off them.
PATHS = ((-120.0, 3.0), (46.5, 0.0), (12.0, 33.75), (-0.75, 46.5), (17.25, 17.25), (-3.3, 30.1))


def test_a_path_s_slowness_is_path_slowness_s_integral_of_1_over_c() -> None:
    # The field and the vehicle read every path from M0's and M1's integrals along the line, for
    # all paths at once: a path's slowness is path_slowness's, the shots' and the truth's.
    fault = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, 23.4, 23.4)
    gradual = varying(DEEP_SOIL, (10.0, 40.0))
    fs = GRID[(GRID >= 5.0) & (GRID <= 50.0)]
    for line in (fault, gradual):
        alongs = passive._alongs(line, RECEIVERS, fs)  # pyright: ignore[reportPrivateUsage]
        for mode, (along, _) in enumerate(alongs):
            for xa, xb in PATHS:
                expected = path_slowness(line, xa, xb, mode, fs)
                got = along.mean(np.array([xa]), np.array([xb]))[0]
                np.testing.assert_allclose(got, expected, rtol=1e-11, err_msg=f"{xa} to {xb}")


def test_the_grounds_a_path_crosses_hold_the_water_table() -> None:
    # A line's two dry grounds are what its change is between: no path crosses them once the
    # table is under the line, only what `at` gives.
    stiffer = dataclasses.replace(SOIL, vs=(170.0, 280.0, 650.0))
    line = LineGround(Lateral.FAULT, SOIL, stiffer, 23.0, 23.0, water_table_m=2.0)
    crossed = passive._grounds(line, RECEIVERS)  # pyright: ignore[reportPrivateUsage]
    assert line.left not in crossed and line.right not in crossed
    assert line.at(-1.0) in crossed and line.at(100.0) in crossed
    assert all(ground.vp[1] >= 1500.0 for ground in crossed)  # under the table at 2 m


def test_a_line_under_a_water_table_carries_its_waves_through_the_saturated_grounds() -> None:
    dry = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, 23.0, 23.0)
    wet = dataclasses.replace(dry, water_table_m=1.0)
    records = [
        synthesize_passive(
            line, RECEIVERS, SAMPLING_HZ, 4.0, EVERY_DIRECTION, np.random.default_rng(5), q=Q
        )
        for line in (dry, wet)
    ]
    assert np.isfinite(records[1]).all() and records[1].std() > 0
    assert not np.allclose(records[0], records[1])  # the saturated M0 is not the dry one


def test_a_path_s_slowness_is_path_slowness_s_integral_at_the_step_of_the_lattice() -> None:
    # With the records on a lattice of 0.75 m (receivers 1.5 m apart), the integral along x takes
    # the grounds of that lattice, and a path's slowness is path_slowness's at that step: the
    # field, the vehicle, the shots and the truth read one ground and one integral.
    fault = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, 23.4, 23.4)
    gradual = varying(DEEP_SOIL, (10.0, 40.0))
    fs = GRID[(GRID >= 5.0) & (GRID <= 50.0)]
    step = 0.75
    for line in (fault, gradual):
        alongs = passive._alongs(line, RECEIVERS, fs, step)  # pyright: ignore[reportPrivateUsage]
        for mode, (along, _) in enumerate(alongs):
            assert along.x0 / step == round(along.x0 / step) and along.x0 < 0.0  # on the lattice
            for xa, xb in PATHS:
                expected = path_slowness(line, xa, xb, mode, fs, step)
                got = along.mean(np.array([xa]), np.array([xb]))[0]
                np.testing.assert_allclose(got, expected, rtol=1e-11, err_msg=f"{xa} to {xb}")


def test_the_grounds_a_path_crosses_are_those_of_the_lattice_it_is_given() -> None:
    gradual = varying(DEEP_SOIL, (10.0, 40.0))
    metres = passive._grounds(gradual, RECEIVERS)  # pyright: ignore[reportPrivateUsage]
    lattice = passive._grounds(gradual, RECEIVERS, 0.75)  # pyright: ignore[reportPrivateUsage]
    on_it, between = gradual.at(12.75), gradual.at(13.0)  # 17 steps of 0.75 m; and a metre
    assert on_it in lattice and between not in lattice
    assert on_it not in metres and between in metres
    # A point past the span each way: the ends' grounds.
    assert gradual.at(-0.75) in lattice and gradual.at(46.5) in lattice
    assert len(lattice) > len(metres) > 0


def test_a_step_changes_nothing_on_a_line_whose_ground_does_not_change() -> None:
    line = uniform(DEEP_SOIL)
    field = synthesize_passive(
        line,
        RECEIVERS,
        SAMPLING_HZ,
        4.0,
        EVERY_DIRECTION,
        np.random.default_rng(5),
        q=Q,
        step_m=0.75,
    )
    default = synthesize_passive(
        line, RECEIVERS, SAMPLING_HZ, 4.0, EVERY_DIRECTION, np.random.default_rng(5), q=Q
    )
    np.testing.assert_allclose(field, default, rtol=1e-9, atol=1e-9 * np.abs(default).max())
    for heading in (0.0, 90.0):
        records = [
            vehicle_record(12.0, line, 4.0, 3, heading_deg=heading, **step)
            for step in ({}, {"step_m": 0.75})
        ]
        np.testing.assert_allclose(
            records[1], records[0], rtol=1e-9, atol=1e-9 * np.abs(records[0]).max()
        )


def test_a_step_reaches_the_records_of_a_line_that_changes() -> None:
    fault = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, 23.4, 23.4)
    field = [
        synthesize_passive(
            fault,
            RECEIVERS,
            SAMPLING_HZ,
            4.0,
            EVERY_DIRECTION,
            np.random.default_rng(5),
            q=Q,
            **step,
        )
        for step in ({}, {"step_m": 0.75})
    ]
    # A step moves the fault in a path's average by less than itself: 2 % of the peak, measured.
    assert not np.array_equal(field[0], field[1])
    np.testing.assert_allclose(field[1], field[0], atol=0.06 * np.abs(field[0]).max())
    vehicle = [vehicle_record(12.0, fault, 4.0, 3, **step) for step in ({}, {"step_m": 0.75})]
    assert not np.array_equal(vehicle[0], vehicle[1])
    np.testing.assert_allclose(vehicle[1], vehicle[0], atol=0.06 * np.abs(vehicle[0]).max())


@pytest.mark.parametrize("step_m", [0.0, -0.5, np.nan, np.inf])
def test_a_step_that_is_no_step_is_refused_before_any_draw(step_m: float) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="step_m"):
        synthesize_passive(
            uniform(DEEP_SOIL),
            RECEIVERS,
            SAMPLING_HZ,
            2.0,
            EVERY_DIRECTION,
            rng,
            q=Q,
            step_m=step_m,
        )
    with pytest.raises(ValueError, match="step_m"):
        synthesize_vehicle(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_HZ, 2.0, 10.0, rng, q=Q, step_m=step_m
        )
    assert rng.bit_generator.state == state


def test_a_path_through_a_ground_lacking_a_mode_lacks_it() -> None:
    # SOIL has no M1 below 12.5 Hz, DEEP_SOIL has from 9 Hz: a path crossing SOIL lacks it there.
    fault = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, 30.0, 30.0)
    fs = GRID[(GRID >= 10.0) & (GRID <= 20.0)]
    along, group = passive._alongs(fault, RECEIVERS, fs)[1]  # pyright: ignore[reportPrivateUsage]
    both = along.mean(np.array([10.0, 10.0]), np.array([25.0, 40.0]))
    np.testing.assert_array_equal(
        np.isnan(both[1]), np.isnan(path_slowness(fault, 10.0, 40.0, 1, fs))
    )
    assert np.isfinite(both[0]).all() and np.isnan(both[1]).any()
    groups = group.mean(np.array([10.0, 10.0]), np.array([25.0, 40.0]))
    np.testing.assert_array_equal(np.isnan(groups), np.isnan(both))  # its group slowness too


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"sources": 0}, "sources", id="no source"),
        pytest.param({"distance_m": (-1.0, 10.0)}, "distance", id="a negative distance"),
        pytest.param({"distance_m": (50.0, 10.0)}, "distance", id="reversed distances"),
        pytest.param({"distance_m": (10.0, np.inf)}, "distance", id="an infinite distance"),
        pytest.param({"azimuth_spread_deg": 400.0}, "spread", id="a spread past a full turn"),
        pytest.param({"azimuth_spread_deg": -1.0}, "spread", id="a negative spread"),
        pytest.param({"azimuth_deg": np.nan}, "azimuth", id="no azimuth"),
        pytest.param({"band": (40.0, 5.0)}, "band", id="a reversed band"),
        pytest.param({"band": (0.5, 40.0)}, "band", id="a band below the modes' grid"),
        pytest.param({"band": (5.0, 150.0)}, "band", id="a band above the modes' grid"),
    ],
)
def test_a_noise_field_refuses_what_has_no_meaning(changes: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        dataclasses.replace(EVERY_DIRECTION, **changes)


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"receiver_x": np.array([5.0])}, "receivers", id="one receiver"),
        pytest.param({"receiver_x": np.zeros(3)}, "apart", id="receivers in one place"),
        pytest.param({"sampling_hz": 0.0}, "sampling_hz", id="no sampling"),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no record"),
        pytest.param({"sampling_hz": 80.0}, "Nyquist", id="a band the sampling aliases"),
        pytest.param({"duration_s": 0.01}, "no frequency", id="a band the record cannot hold"),
        pytest.param({"q": 0.0}, "q", id="no quality factor"),
    ],
)
def test_synthesize_passive_refuses_a_record_it_cannot_make_and_draws_nothing(
    arguments: dict[str, Any], said: str
) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    call: dict[str, Any] = {
        "line": uniform(DEEP_SOIL),
        "receiver_x": RECEIVERS,
        "sampling_hz": SAMPLING_HZ,
        "duration_s": 2.0,
        "field": EVERY_DIRECTION,
        "rng": rng,
        "q": Q,
    } | arguments
    with pytest.raises(ValueError, match=said):
        synthesize_passive(**call)
    assert rng.bit_generator.state == state


def test_a_field_too_far_for_its_band_is_refused_and_one_at_the_grid_s_top_is_made() -> None:
    # 10,000 km away, Q leaves nothing of any frequency: the record would be all zeros. The one
    # refusal that comes after the draws (the sources' places are drawn first).
    with pytest.raises(ValueError, match="reached"):
        field_record(NoiseField(3, (1e7, 1e7), 360.0, 0.0, (5.0, 50.0)), duration_s=2.0)
    # A band of one frequency, at the modes' grid's top: the record still holds it.
    top = NoiseField(5, (100.0, 150.0), 360.0, 0.0, (119.5, 120.0))
    xt = field_record(top, duration_s=1.0)
    assert np.isfinite(xt).all() and xt.std() > 0


def test_a_field_s_band_edges_on_its_record_s_bins_are_kept() -> None:
    # The field reads the modes from the two GRID frequencies around each of its bins: a band
    # whose edges fall on the record's bins (5.5 and 40.25 Hz, a quarter hertz off GRID, in a 4 s
    # record) keeps both, and nothing outside them.
    field = NoiseField(5, (100.0, 150.0), 360.0, 0.0, (5.5, 40.25))
    xt = field_record(field, duration_s=4.0)
    spectrum = np.abs(np.fft.rfft(xt, axis=1)).sum(axis=0)
    f = np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ)
    assert np.isfinite(xt).all()
    assert spectrum[f == 5.5][0] > 0 and spectrum[f == 40.25][0] > 0
    assert spectrum[(f < 5.5) | (f > 40.25)].max() < 1e-9 * spectrum.max()


def test_a_line_without_m0_is_refused_before_any_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    def nothing(_ground: Ground, _mode: int, fs: np.ndarray) -> np.ndarray:
        return np.full(np.shape(fs), np.nan)

    monkeypatch.setattr(passive, "phase_velocities", nothing)
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="M0"):
        synthesize_passive(
            uniform(DEEP_SOIL), RECEIVERS, SAMPLING_HZ, 2.0, EVERY_DIRECTION, rng, q=Q
        )
    with pytest.raises(ValueError, match="M0"):
        synthesize_vehicle(uniform(DEEP_SOIL), RECEIVERS, SAMPLING_HZ, 2.0, 10.0, rng, q=Q)
    assert rng.bit_generator.state == state


# --- the shots' waves, shared


def test_the_far_field_is_the_green_s_function_a_wavelength_or_more_away() -> None:
    fs = np.array([5.0, 20.0, 40.0])
    slowness = np.full(fs.size, 1 / 200.0)
    k = wavenumbers(slowness, slowness, fs, Q)
    for r in (20.0, 100.0, 400.0):
        exact, far = green(k, r), green(k, r, far_field=True)
        assert np.all(np.abs(far / exact - 1) < 1 / (4 * np.abs(k) * r))  # its error is ~1/(8kr)
    np.testing.assert_allclose(
        2 * np.pi * fs / k.real, attenuated_velocities(np.full(fs.size, 200.0), fs, Q)
    )
    assert np.all(k.imag < 0)  # damped along its way


def test_mode_weights_fade_each_path_s_mode_where_it_begins() -> None:
    fs = GRID[(GRID >= 5.0) & (GRID <= 30.0)]
    slowness = np.stack([1 / phase_velocities(SOIL, 1, fs), 1 / phase_velocities(SOIL, 0, fs)])
    weights = mode_weights(slowness, fs)
    assert not weights[np.isnan(slowness)].any()
    first = int(np.flatnonzero(np.isfinite(slowness[0]))[0])
    assert weights[0, first] < 0.05 and weights[0, -1] > 0.999  # M1 fades in from its cut-off
    assert (weights[1] == 1.0).all()  # M0 exists all along: nothing to fade


# --- the vehicle


def energy_peaks_s(xt: np.ndarray, smooth_s: float = 0.5) -> np.ndarray:
    """Each trace's time (s) of its largest energy, smoothed over `smooth_s`."""
    window = np.ones(round(smooth_s * SAMPLING_HZ))
    energy = np.array([np.convolve(trace**2, window, mode="same") for trace in xt])
    return energy.argmax(axis=1) / SAMPLING_HZ


def test_an_along_vehicle_passes_the_first_receiver_before_the_last() -> None:
    xt = vehicle_record(20.0)  # abeam of the line's middle at 5 s
    peaks = energy_peaks_s(xt)
    assert peaks[0] < peaks[-1]
    # It passes the receivers at its speed: 46 m in 2.3 s.
    slope = np.polyfit(RECEIVERS, peaks, 1)[0]
    assert slope == pytest.approx(1 / 20.0, rel=0.25)
    assert energy_peaks_s(vehicle_record(-20.0))[0] > peaks[0]  # the other way, the other end


def test_an_across_vehicle_reaches_the_receivers_nearest_its_crossing_first() -> None:
    # Heading 90: it crosses the line 5 m before its middle (x = 18 m, receiver 9) at 5 s. From
    # there its waves reach the receivers on both sides later, the farther the later: a V, not a
    # sweep. Read by the waveforms' delays around the crossing (not by the energy's peaks, about
    # dx / v wide, c / v times the delays), within 10 m of it: farther, the second's change of
    # the paths' lengths spreads the delay over a range a correlation peak cannot single out.
    xt = vehicle_record(20.0, heading_deg=90.0)
    around = slice(round(4.5 * SAMPLING_HZ), round(5.5 * SAMPLING_HZ))
    lags = np.array([lag_s(xt[i, around], xt[9, around], most_s=0.1) for i in range(4, 15)])
    assert np.all(np.diff(lags[5:]) > 0) and np.all(np.diff(lags[:6]) < 0)
    np.testing.assert_allclose(lags, lags[::-1], atol=1e-4)  # the same at the same distance
    assert 10.0 / 400.0 < lags[0] < 10.0 / 200.0  # 10 m at about the waves' velocity


def test_a_vehicle_s_record_follows_the_true_m0_not_one_speed() -> None:
    # For 6 s the vehicle approaches the line's start from 140 m away (abeam of its middle at
    # 8 s): its waves sweep the spread from its start, and their correlations give the ground's
    # attenuated M0, which falls from 303 to 213 m/s over 10-40 Hz.
    xt = vehicle_record(20.0, duration_s=8.0, pass_s=8.0)
    causal, _ = correlations(xt[:, : 6 * 500], band=(5.0, 40.0))
    fs, picked = ridge(causal, fmin=10.0, fmax=38.0)
    assert off_m0(DEEP_SOIL, fs, picked) < 0.03
    assert np.ptp(picked) > 0.2 * picked.mean()  # dispersive: no flat ridge at one speed


def test_the_vehicle_s_motion_delays_its_waves_from_where_it_was() -> None:
    # A half-space, Q off: waves of 279.75 m/s. Far before its pass, the vehicle's waves come
    # from the line's start and reach the last receiver 46 m later; far after, from its end.
    xt = vehicle_record(30.0, line=uniform(HALF_SPACE), duration_s=20.0, q=1e6)
    early, late = slice(0, 4 * 500), slice(16 * 500, 20 * 500)
    expected = 46.0 / RAYLEIGH  # the vehicle 157 to 277 m away: within 0.1 % of the axis
    assert lag_s(xt[-1, early], xt[0, early], 0.3) == pytest.approx(expected, abs=1e-3)
    assert lag_s(xt[-1, late], xt[0, late], 0.3) == pytest.approx(-expected, abs=1e-3)


def tone_heard_hz(
    line: LineGround, speed_mps: float, q: float, pass_s: float
) -> tuple[float, float]:
    """A vehicle on `line` emitting one tone, the emission's frequency nearest 20 Hz: that
    frequency (Hz), and the one receiver 0 hears over the record's first 4 s."""
    track = passive._track(
        line, RECEIVERS, 2.0, SAMPLING_HZ, 4.0, speed_mps, q, 0.0, 5.0, pass_s, (15.0, 25.0)
    )
    frequencies = np.fft.rfftfreq(track.n_emitted, 1 / SAMPLING_HZ)[track.bins]
    which = int(np.argmin(np.abs(frequencies - 20.0)))
    tone = np.zeros(track.bins.size, dtype=np.complex128)
    tone[which] = 1.0
    trace = passive._vehicle_waves(track, tone)[0]
    padded = np.abs(np.fft.rfft(trace * np.hanning(trace.size), 64 * trace.size))
    heard = np.fft.rfftfreq(64 * trace.size, 1 / SAMPLING_HZ)[np.argmax(padded)]
    return float(frequencies[which]), float(heard)


def test_the_vehicle_s_motion_shifts_its_frequencies_by_doppler() -> None:
    # The vehicle 157 to 277 m before the line (or past it, leaving), emitting a tone f:
    # approaching, receiver 0 hears f' = f / (1 - v / c), leaving f / (1 + v / c), c the phase
    # velocity at the frequency heard. On a half-space with Q off, c = 279.75 m/s.
    m = 30.0 / RAYLEIGH
    f, heard = tone_heard_hz(uniform(HALF_SPACE), 30.0, 1e6, 10.0)
    assert heard == pytest.approx(f / (1 - m), abs=0.01)
    f, heard = tone_heard_hz(uniform(HALF_SPACE), 30.0, 1e6, -10.0)
    assert heard == pytest.approx(f / (1 + m), abs=0.01)
    # On a dispersive ground, with Q: f' solves f' = f / (1 - v / c(f')), c the attenuated M0
    # at the frequency heard (M1, weaker, aside); not the 200 m/s of a vehicle of one speed.
    f, heard = tone_heard_hz(uniform(DEEP_SOIL), 20.0, Q, 10.0)
    candidates = np.linspace(f, 1.2 * f, 2001)
    c = attenuated_phase_velocities(DEEP_SOIL, 0, candidates, Q)
    expected = candidates[np.argmin(np.abs(candidates * (1 - 20.0 / c) - f))]
    assert heard == pytest.approx(expected, abs=0.02)
    assert abs(heard - f / (1 - 20.0 / 200.0)) > 0.2


def slownesses_at(ground: Ground, mode: int, fs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The phase and group slowness (s/m) of `ground`'s mode at the frequencies fs (Hz): 1/c and
    1/U, 1/c where U is not defined; NaN where the mode is missing."""
    c, u = phase_velocities(ground, mode, fs), group_velocities(ground, mode, fs)
    defined = np.isfinite(u) & (u > 0)
    return 1 / c, np.where(defined, 1 / np.where(defined, u, 1.0), 1 / c)


def test_a_vehicle_s_record_is_the_sum_of_its_emissions_through_the_ground() -> None:
    # The definition, summed directly: each sample of the vehicle's noise emitted where the
    # vehicle then is, through each mode's causal Green's function (the Hankel form; its
    # amplitude at the distance floored at 1 m, its phase at the true one) along its path, with
    # Q. The record evaluates that sum slice by slice in frequency.
    line, receiver_x, sampling_hz, duration_s = (
        uniform(SOIL),
        np.array([0.0, 18.0, 46.0]),
        200.0,
        2.0,
    )
    track = passive._track(
        line, receiver_x, 2.0, sampling_hz, duration_s, 20.0, Q, 0.0, 5.0, 1.0, (5.0, 40.0)
    )
    rng = np.random.default_rng(3)
    emitted = rng.standard_normal(track.bins.size) + 1j * rng.standard_normal(track.bins.size)
    fast = passive._vehicle_waves(track, emitted)

    spectrum = np.zeros(track.n_emitted // 2 + 1, dtype=np.complex128)
    spectrum[track.bins] = emitted
    noise = np.fft.irfft(spectrum, track.n_emitted)
    tau = track.t0 + np.arange(track.n_emitted) / sampling_hz
    x, y = track.position(tau)
    n_long = track.n_emitted + round(3.0 * sampling_hz)
    f_long = np.fft.rfftfreq(n_long, 1 / sampling_hz)
    keep = np.flatnonzero((f_long >= GRID[0]) & (f_long <= GRID[-1]))
    f = f_long[keep]
    start = round(-track.t0 * sampling_hz)
    for i, receiver in enumerate(receiver_x.tolist()):
        d = np.hypot(x - receiver, y)
        r = np.maximum(d, 1.0)[:, None]
        received = np.zeros(f_long.size, dtype=np.complex128)
        for mode, strength in ((0, 1.0), (1, passive.M1_STRENGTH)):
            slowness, group = slownesses_at(SOIL, mode, shifted_frequencies(f, Q))
            exists = np.isfinite(slowness)
            k = wavenumbers(slowness[exists], group[exists], f[exists], Q)
            delays = np.exp(-2j * np.pi * f[exists][None, :] * (tau[:, None] - track.t0))
            waves = green(k[None, :], r) * np.exp(1j * k.real[None, :] * (r - d[:, None]))
            summed = (noise[:, None] * delays * waves).sum(axis=0)
            received[keep[exists]] += strength * mode_weights(slowness, f)[exists] * summed
        exact = np.fft.irfft(received, n_long)[start : start + fast.shape[1]]
        assert np.sqrt(np.mean((fast[i] - exact) ** 2) / np.mean(exact**2)) < 0.03, receiver


def test_a_vehicle_s_record_starts_with_what_it_emitted_before() -> None:
    # Far from the line at the record's start, its waves take a second and more to arrive: they
    # were emitted before the record, so its first samples are as full as the next.
    xt = vehicle_record(20.0, duration_s=6.0, pass_s=12.0)
    first, next_ = xt[:, :250], xt[:, 250:500]
    ratio = np.sqrt((first**2).mean() / (next_**2).mean())
    assert 0.5 < ratio < 2.0


def test_a_still_vehicle_gives_its_nearest_receiver_an_rms_of_1() -> None:
    # Held still where it passes closest to the line's middle (x = 23 m, 5 m off), its nearest
    # receivers (22 and 24 m) hear an RMS of 1, which a line scales by the traffic's strength.
    xt = vehicle_record(0.0, duration_s=20.0)
    rms = np.sqrt((xt**2).mean(axis=1))
    assert rms[11] == pytest.approx(1.0, rel=0.1) and rms[12] == pytest.approx(1.0, rel=0.1)
    assert rms[0] < 0.5


def test_every_bin_of_a_vehicle_s_band_is_heard_in_its_slice() -> None:
    # Each bin of the noise is heard in the slice of its nearest GRID frequency, halves rounded as
    # the band's edges are. A band from 5.5 Hz ending a quarter hertz past GRID, with a bin on
    # its top edge (40.25 Hz: 2000 samples emitted, a bin every 0.25 Hz), is made whole.
    band = (5.5, 40.25)

    def track(duration_s: float) -> passive._Track:
        return passive._track(
            uniform(DEEP_SOIL), RECEIVERS, 2.0, SAMPLING_HZ, duration_s, 0.0, Q, 0.0, 5.0, 1.0, band
        )

    lead = track(2.0).n_emitted - round(2.0 * SAMPLING_HZ)  # a still vehicle's: any record's
    duration_s = (2000 - lead) / SAMPLING_HZ
    rng = np.random.default_rng(0)
    xt = synthesize_vehicle(
        uniform(DEEP_SOIL), RECEIVERS, SAMPLING_HZ, duration_s, 0.0, rng, q=Q, band=band
    )
    assert np.isfinite(xt).all() and xt.std() > 0
    whole = track(duration_s)
    assert whole.n_emitted == 2000 and whole.bin_hz[-1] == 40.25
    assert np.all((whole.bin_slice >= 0) & (whole.bin_slice < whole.slices.size))
    apart = np.abs(whole.bin_hz[:, None] - whole.slices[None, :])
    assert np.array_equal(apart[np.arange(apart.shape[0]), whole.bin_slice], apart.min(axis=1))


def test_a_vehicle_on_any_line_makes_finite_records_and_the_same_from_a_seed() -> None:
    fault = LineGround(Lateral.FAULT, DEEP_SOIL, SOIL, 23.4, 23.4)  # SOIL's M1 has a cut-off
    for line in (uniform(SOIL), fault):
        for heading in (0.0, 90.0, 225.0):
            xt = vehicle_record(15.0, line=line, duration_s=4.0, heading_deg=heading)
            assert np.isfinite(xt).all() and xt.std() > 0 and xt.shape == (24, 2000)
    xt = vehicle_record(15.0, line=fault, duration_s=4.0)
    assert np.array_equal(xt, vehicle_record(15.0, line=fault, duration_s=4.0))
    assert not np.array_equal(xt, vehicle_record(15.0, line=fault, duration_s=4.0, seed=1))


def test_a_vehicle_too_fast_for_its_waves_is_refused_before_any_draw() -> None:
    # SOIL's slowest waves travel at 98 m/s: a vehicle past half of it is refused (the delay of
    # its waves, and their Doppler, would grow without bound as it nears them).
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    with pytest.raises(ValueError, match="speed"):
        synthesize_vehicle(uniform(SOIL), RECEIVERS, SAMPLING_HZ, 4.0, 55.0, rng, q=Q)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"speed_mps": np.nan}, "speed", id="no speed"),
        pytest.param({"heading_deg": np.inf}, "heading", id="no heading"),
        pytest.param({"offset_m": -1.0}, "offset", id="a negative offset"),
        pytest.param({"pass_s": np.nan}, "pass_s", id="no pass time"),
        pytest.param({"band": (40.0, 5.0)}, "band", id="a reversed band"),
        pytest.param({"band": (5.0, 150.0)}, "band", id="a band above the modes' grid"),
        pytest.param({"sampling_hz": 80.0}, "Nyquist", id="a band the sampling aliases"),
        pytest.param(
            {"band": (5.0, 118.0), "speed_mps": 30.0}, "Doppler", id="a band shifted past 120 Hz"
        ),
        pytest.param(
            {"band": (10.1, 10.2), "duration_s": 0.5}, "no frequency", id="a band with no frequency"
        ),
        pytest.param({"receiver_x": np.array([5.0])}, "receivers", id="one receiver"),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no record"),
        pytest.param({"q": -1.0}, "q", id="a negative quality factor"),
    ],
)
def test_synthesize_vehicle_refuses_what_it_cannot_make_and_draws_nothing(
    arguments: dict[str, Any], said: str
) -> None:
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    call: dict[str, Any] = {
        "line": uniform(DEEP_SOIL),
        "receiver_x": RECEIVERS,
        "sampling_hz": SAMPLING_HZ,
        "duration_s": 2.0,
        "speed_mps": 10.0,
        "rng": rng,
        "q": Q,
    } | arguments
    with pytest.raises(ValueError, match=said):
        synthesize_vehicle(**call)
    assert rng.bit_generator.state == state
