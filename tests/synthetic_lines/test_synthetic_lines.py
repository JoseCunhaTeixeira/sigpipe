"""The synthetic lines (sigpipe.synthetic.lines): a line's geometry, its records with their noise
and bad traces, its truth, and its profile on disk as PAC reads it."""

import dataclasses
import math
import os
import subprocess
import sys
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from obspy import read as read_obspy

from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.masw.profiles import ProfileKind, load_profile
from sigpipe.masw.workspace import Folders
from sigpipe.synthetic import lines, modes
from sigpipe.synthetic.grounds import WATER_VP, Family, Ground, Lateral
from sigpipe.synthetic.lines import LineSpec, SyntheticLine, Truth, make_line, write_profile
from sigpipe.synthetic.modes import GRID, phase_velocities
from sigpipe.synthetic.passive import NoiseField
from sigpipe.synthetic.shots import ShotContent, ShotTruth, Wavelet, attenuated_phase_velocities

RECEIVERS = 24
SPACING_M = 2.0
LENGTH_M = (RECEIVERS - 1) * SPACING_M
SAMPLING_HZ = 500.0
DURATION_S = 1.5
Q = 30.0
WAVELET = Wavelet(4.0, 80.0)
# M0 and a higher mode, every kind of body wave, the air wave.
CONTENT = ShotContent(
    excitation=((0, 1.0, 1.0, 120.0), (1, 0.6, 12.0, 80.0)),
    direct_p=0.4,
    head_waves=0.3,
    reflections=0.1,
    air_wave=0.2,
    q=Q,
)
M0_ONLY = ShotContent(((0, 1.0, 1.0, 120.0),), 0.0, 0.0, 0.0, 0.0, Q)
FIELD = NoiseField(
    sources=30,
    distance_m=(80.0, 150.0),
    azimuth_spread_deg=360.0,
    azimuth_deg=0.0,
    band=(5.0, 50.0),
)
BASE = LineSpec(
    mode="active",
    family=Family.GRADIENT,
    lateral=Lateral.NONE,
    water_table_m=None,
    receivers=RECEIVERS,
    spacing_m=SPACING_M,
    sampling_hz=SAMPLING_HZ,
    duration_s=DURATION_S,
    shots_every=None,
    content=CONTENT,
    wavelet=WAVELET,
    noise_snr_db=20.0,
    bursts=0,
    spikes=0,
    moving_source=0.0,
    bad_traces=(),
    trigger_error_s=(0.0, 0.0),
    field=None,
    seed=1,
)
# White noise 200 dB under the signal: a record is its truth (surface + body) and what a test adds.
QUIET = dataclasses.replace(BASE, noise_snr_db=200.0)
PASSIVE = dataclasses.replace(BASE, mode="passive", field=FIELD, duration_s=60.0)
# A line small enough for tests that need several of them.
SMALL = dataclasses.replace(BASE, receivers=12, spacing_m=1.0, duration_s=0.5)
QUIET_SMALL = dataclasses.replace(SMALL, noise_snr_db=200.0)


def spec(base: LineSpec = BASE, **changes: Any) -> LineSpec:  # noqa: ANN401
    return dataclasses.replace(base, **changes)


@cache
def built(what: LineSpec) -> SyntheticLine:
    """The line of `what`, made once (a line is read-only, and a spec is a value)."""
    return make_line(what)


def clean(line: SyntheticLine, name: str) -> np.ndarray:
    """A shot's traces before anything is added to them: the truth's surface + body."""
    shot = line.truth.shot(name)
    return shot.surface + shot.body


def level(line: SyntheticLine, name: str) -> float:
    """The level the noise of a shot is set by: the median trace's RMS of its surface waves
    within their window."""
    shot = line.truth.shot(name)
    rms = [
        math.sqrt(
            float(np.mean(trace[round(first * SAMPLING_HZ) : round(last * SAMPLING_HZ) + 1] ** 2))
        )
        for trace, (first, last) in zip(shot.surface, shot.surface_window, strict=True)
        if np.isfinite(first)
    ]
    return float(np.median(rms))


def rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(x**2)))


def workspace(tmp_path: Path) -> Folders:
    return Folders(input_dir=tmp_path / "input", output_dir=tmp_path / "out", workers=1)


# The profile on disk.


def test_a_written_profile_reads_back(tmp_path: Path) -> None:
    line = built(BASE)
    write_profile(line, tmp_path / "input" / "syn")
    profile = load_profile("syn", workspace(tmp_path))

    assert len(profile.receivers) == BASE.receivers and len(profile.records) == len(line.records)
    assert profile.kind is ProfileKind.ACTIVE
    assert [r.x for r in profile.receivers] == line.receiver_x.tolist()
    assert all(r.z == 0.0 for r in profile.receivers)
    assert {r.path.name for r in profile.records} == set(line.records)
    for record in profile.records:
        assert record.source is not None
        assert (record.source.x, record.source.z) == (line.sources[record.path.name], 0.0)
        assert record.n_traces == BASE.receivers and record.sampling_rate_hz == SAMPLING_HZ
        assert record.duration_s == pytest.approx(DURATION_S - 1 / SAMPLING_HZ)
        assert record.trigger_s is None  # MiniSEED has no trigger header


def test_a_written_profile_holds_the_records_as_float32_traces(tmp_path: Path) -> None:
    line = built(BASE)
    write_profile(line, tmp_path / "syn")
    for name, xt in line.records.items():
        stream = read_obspy(str(tmp_path / "syn" / name))
        assert len(stream) == BASE.receivers
        assert stream[0].stats.sampling_rate == SAMPLING_HZ and stream[0].stats.npts == xt.shape[1]
        np.testing.assert_array_equal(np.array([t.data for t in stream]), xt.astype(np.float32))


def test_a_profile_is_written_where_it_is_told_even_in_folders_that_do_not_exist(
    tmp_path: Path,
) -> None:
    write_profile(built(SMALL), tmp_path / "a" / "b" / "c")
    assert {p.name for p in (tmp_path / "a" / "b" / "c").iterdir()} == {
        "1.mseed",
        "2.mseed",
        "receiver_positions.yaml",
        "source_positions.yaml",
    }


def test_a_passive_line_has_no_sources_file(tmp_path: Path) -> None:
    line = built(PASSIVE)
    write_profile(line, tmp_path / "input" / "syn")
    assert not (tmp_path / "input" / "syn" / "source_positions.yaml").exists()
    assert (tmp_path / "input" / "syn" / "receiver_positions.yaml").exists()

    profile = load_profile("syn", workspace(tmp_path))
    assert profile.kind is ProfileKind.PASSIVE and line.sources == {}
    (record,) = profile.records
    assert record.path.name == "1.mseed" and record.source is None
    assert record.n_traces == RECEIVERS and record.sampling_rate_hz == SAMPLING_HZ
    assert record.duration_s == pytest.approx(60.0 - 1 / SAMPLING_HZ)


def test_the_positions_are_written_as_lists_and_maps_of_x_and_z(tmp_path: Path) -> None:
    line = built(SMALL)
    write_profile(line, tmp_path)
    receivers = yaml.safe_load((tmp_path / "receiver_positions.yaml").read_text())
    assert receivers == [{"x": float(x), "z": 0.0} for x in line.receiver_x]
    sources = yaml.safe_load((tmp_path / "source_positions.yaml").read_text())
    assert sources == {name: {"x": x, "z": 0.0} for name, x in line.sources.items()}


# The geometry.


def test_the_end_shots_stand_a_whole_number_of_spacings_one_to_ten_past_the_ends() -> None:
    seen: set[tuple[float, float]] = set()
    for seed in range(16):
        line = built(spec(SMALL, seed=seed))
        left, right = (line.sources[f"{i}.mseed"] for i in (1, 2))
        before = -left / SMALL.spacing_m
        after = (right - line.receiver_x[-1]) / SMALL.spacing_m
        assert before == round(before) and after == round(after)  # on the receivers' lattice
        assert 1 <= before <= 10 and 1 <= after <= 10
        seen.add((before, after))
    assert len({b for b, _ in seen}) > 4 and len({a for _, a in seen}) > 4  # drawn
    assert any(before != after for before, after in seen)  # per end


def test_shots_every_adds_shots_at_the_receivers_inside_the_line() -> None:
    line = built(spec(SMALL, shots_every=4))
    xs = list(line.sources.values())
    assert list(line.sources) == ["1.mseed", "2.mseed", "3.mseed", "4.mseed"]
    assert xs == sorted(xs) and xs[0] < 0 and xs[-1] > line.receiver_x[-1]  # in order of x
    assert xs[1:3] == [4.0, 8.0]  # at receivers 4 and 8 (1 m apart); the 12th is not there
    assert set(line.records) == set(line.sources) and len(line.records) == 4

    assert len(built(spec(SMALL, shots_every=1)).records) == 2 + 10  # one at every receiver inside
    assert len(built(spec(SMALL, shots_every=11)).records) == 2  # the last receiver is the end
    assert len(built(spec(SMALL, shots_every=12)).records) == 2  # none inside: the line is shorter


def test_ten_records_or_more_are_named_so_that_they_sort_in_the_order_of_their_shots(
    tmp_path: Path,
) -> None:
    line = built(spec(SMALL, shots_every=1))  # 12 shots
    names = list(line.records)
    assert names == [f"{i:02d}.mseed" for i in range(1, 13)]
    xs = [line.sources[name] for name in names]
    assert xs == sorted(xs) and names == sorted(names)
    write_profile(line, tmp_path / "input" / "syn")
    profile = load_profile("syn", workspace(tmp_path))  # it sorts the records by name
    assert [record.path.name for record in profile.records] == names
    assert [record.source.x for record in profile.records if record.source] == xs


def test_a_line_without_interior_shots_has_its_two_ends_only() -> None:
    assert len(built(BASE).records) == 2 and len(built(BASE).sources) == 2


def test_a_passive_active_line_has_the_shots_of_an_active_line() -> None:
    active = built(spec(SMALL, shots_every=4))
    both = built(spec(SMALL, shots_every=4, mode="passive-active"))
    assert both.sources == active.sources and both.records.keys() == active.records.keys()
    assert all(np.array_equal(both.records[k], active.records[k]) for k in both.records)


def test_a_passive_line_is_one_record_of_its_duration() -> None:
    line = built(PASSIVE)
    assert list(line.records) == ["1.mseed"] and line.sources == {}
    assert line.records["1.mseed"].shape == (RECEIVERS, round(60.0 * SAMPLING_HZ))
    assert np.isfinite(line.records["1.mseed"]).all()


def test_the_receivers_stand_one_spacing_apart_from_zero() -> None:
    line = built(BASE)
    np.testing.assert_allclose(line.receiver_x, np.arange(RECEIVERS) * SPACING_M)
    assert line.receiver_x.shape == (RECEIVERS,)
    assert all(
        xt.shape == (RECEIVERS, round(DURATION_S * SAMPLING_HZ)) for xt in line.records.values()
    )


@pytest.mark.parametrize(
    ("spacing_m", "step_m"),
    [(0.5, 0.5), (1.0, 1.0), (1.5, 0.75), (2.0, 1.0), (3.0, 1.0), (5.0, 1.0)],
)
def test_the_grounds_along_a_path_are_taken_on_the_lattice_of_the_receivers(
    spacing_m: float, step_m: float
) -> None:
    receivers = math.ceil(max(24, 12 / spacing_m))
    line = built(spec(SMALL, receivers=receivers, spacing_m=spacing_m, shots_every=5))
    assert line.truth.step_m == step_m
    assert all(x / step_m == round(x / step_m) for x in line.sources.values())
    assert all(x / step_m == round(x / step_m) for x in line.receiver_x)


@pytest.mark.parametrize(("spacing_m", "step_m"), [(0.5, 0.5), (1.5, 0.75), (2.0, 1.0)])
def test_the_ground_is_drawn_with_m0_on_grid_at_every_point_of_the_lattice(
    monkeypatch: pytest.MonkeyPatch, spacing_m: float, step_m: float
) -> None:
    real = lines.draw_line_ground
    asked: list[float] = []

    def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        asked.append(kwargs["step_m"])
        return real(*args, **kwargs)

    monkeypatch.setattr(lines, "draw_line_ground", spy)
    receivers = math.ceil(max(24, 12 / spacing_m))
    gradual = spec(
        SMALL, lateral=Lateral.VARYING, receivers=receivers, spacing_m=spacing_m, water_table_m=1.0
    )
    line = make_line(gradual)
    assert asked == [step_m] == [line.truth.step_m]  # the step the paths are taken at
    length = (receivers - 1) * spacing_m
    for x in [*np.arange(0.0, length, step_m).tolist(), length]:
        assert np.isfinite(phase_velocities(line.truth.vs_at(x), 0, GRID)).all()
    assert np.isfinite(line.truth.m0_under(0.0, length, GRID)).all()


@pytest.mark.parametrize(
    ("mode", "spacing_m", "step_m"),
    [("passive", 1.5, 0.75), ("passive", 2.0, 1.0), ("active", 1.5, 0.75)],
)
def test_the_field_and_the_vehicle_take_the_lattice_step_too(
    monkeypatch: pytest.MonkeyPatch, mode: str, spacing_m: float, step_m: float
) -> None:
    asked: dict[str, list[float]] = {"field": [], "vehicle": []}
    field_made, vehicle_made = lines.synthesize_passive, lines.synthesize_vehicle

    def field(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        asked["field"].append(kwargs["step_m"])
        return field_made(*args, **kwargs)

    def vehicle(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        asked["vehicle"].append(kwargs["step_m"])
        return vehicle_made(*args, **kwargs)

    monkeypatch.setattr(lines, "synthesize_passive", field)
    monkeypatch.setattr(lines, "synthesize_vehicle", vehicle)
    base = PASSIVE if mode == "passive" else SMALL
    line = make_line(
        spec(
            base,
            receivers=24,
            spacing_m=spacing_m,
            duration_s=6.0 if mode == "passive" else 0.5,
            moving_source=1.0,
        )
    )
    assert line.truth.step_m == step_m
    assert asked["vehicle"] == [step_m] * (1 if mode == "passive" else 2)  # a vehicle a record
    assert asked["field"] == ([step_m] if mode == "passive" else [])


@pytest.mark.parametrize(("spacing_m", "step_m"), [(1.5, 0.75), (1.2, 0.6)])
def test_a_gradual_line_costs_as_many_curves_as_its_lattice_has_points_not_as_its_paths(
    spacing_m: float, step_m: float
) -> None:
    # Grounds that change at every point: five shots' paths cross a ground for each lattice point,
    # not one for each receiver's own steps; 1.2 m apart too, where k * 1.2 / 0.6 is not always 2k
    # in floats (a path's ends are read at the lattice's points all the same).
    gradual = spec(
        SMALL, lateral=Lateral.VARYING, receivers=24, spacing_m=spacing_m, shots_every=6, seed=3
    )
    modes._curves.cache_clear()  # pyright: ignore[reportPrivateUsage]
    line = make_line(gradual)
    assert len(line.records) == 2 + 3 and line.truth.step_m == step_m
    points = 23 * spacing_m / step_m + 1  # the blended grounds, at most
    modes_used = 2
    computed = modes._curves.cache_info().misses  # pyright: ignore[reportPrivateUsage]
    # M0 on GRID at every point of the lattice, which the drawing checks, then each mode at the
    # records' frequencies at those points and a few past the ends.
    assert computed <= points + modes_used * (points + 2) + 2 * 3
    assert computed > points  # and a curve for each of its points, for each mode


# The truth.


def unvaried(truth: Truth) -> Truth:
    """`truth` on its line's grounds as the change puts them, without the variation."""
    return dataclasses.replace(
        truth, line_ground=dataclasses.replace(truth.line_ground, variation=None)
    )


def test_m0_under_a_window_is_that_of_the_integral_of_1_over_c_under_it() -> None:
    # Across a fault between two grounds, each unchanged on its side.
    line = built(spec(lateral=Lateral.FAULT, family=Family.STEPS, seed=4))
    truth, fs = unvaried(line.truth), np.arange(5.0, 60.0, 2.5)
    on_the_left = truth.m0_under(0.0, 0.15 * LENGTH_M, fs)
    on_the_right = truth.m0_under(0.85 * LENGTH_M, LENGTH_M, fs)
    across = truth.m0_under(0.0, LENGTH_M, fs)

    assert np.isfinite(across).all() and not np.allclose(on_the_left, on_the_right)
    low, high = np.minimum(on_the_left, on_the_right), np.maximum(on_the_left, on_the_right)
    assert np.all((low < across) & (across < high))  # strictly: the window holds both

    # The integral of the slowness: each side's share of the span, the step that holds the fault
    # (1/c linear across it) shared between them. Q's dispersion scales every slowness alike.
    step = truth.step_m
    before = math.floor(truth.line_ground.x0 / step) * step  # the last lattice point before it
    left = (before + step / 2) / LENGTH_M
    expected = left / on_the_left + (1 - left) / on_the_right
    np.testing.assert_allclose(1 / across, expected, rtol=1e-12)


def test_m0_under_a_window_on_one_ground_is_that_ground_s_attenuated_m0() -> None:
    line = built(spec(lateral=Lateral.FAULT, family=Family.STEPS, seed=4))
    truth = unvaried(line.truth)  # one ground under the window
    fs = np.arange(2.0, 100.0, 0.5)
    ground = truth.vs_at(1.0)
    elastic = phase_velocities(ground, 0, fs)
    expected = attenuated_phase_velocities(ground, 0, fs, Q)
    np.testing.assert_allclose(truth.m0_under(0.0, 2.0, fs), expected, rtol=1e-12)
    np.testing.assert_allclose(truth.m0_under(2.0, 0.0, fs), expected, rtol=1e-12)  # either way
    assert not np.allclose(expected, elastic, rtol=1e-3)  # not the elastic one


LIBRARY_SPACINGS_M = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)


def positions(**changes: Any) -> list[float]:  # noqa: ANN401
    """The shots' x (m) `spec(**changes)` draws, from its seed."""
    drawn = spec(**changes)
    return lines._shot_positions(drawn, np.random.default_rng(drawn.seed))  # pyright: ignore[reportPrivateUsage]


def test_shots_between_every_gap_put_one_in_each_gap() -> None:
    xs = positions(receivers=96, spacing_m=1.5, shots_every=1, shots_between=True)
    inside = xs[1:-1]
    assert len(inside) == 95
    np.testing.assert_allclose(inside, 0.75 + 1.5 * np.arange(95))  # 0.75, 2.25 … 141.75
    last = 95 * 1.5
    for out in (-xs[0] / 1.5, (xs[-1] - last) / 1.5):  # the ends: (k - 1/2) spacings out
        assert 0.5 <= out <= 9.5 and math.isclose(out % 1.0, 0.5)


def test_shots_at_receivers_stand_on_receivers() -> None:
    xs = positions(receivers=24, spacing_m=2.0, shots_every=3)
    inside = np.asarray(xs[1:-1]) / 2.0
    np.testing.assert_allclose(inside, [3, 6, 9, 12, 15, 18, 21])
    for out in (-xs[0] / 2.0, (xs[-1] - 23 * 2.0) / 2.0):  # the ends: whole spacings out
        assert 1 <= out <= 10 and math.isclose(out % 1.0, 0.0)


@pytest.mark.parametrize("between", [False, True])
@pytest.mark.parametrize("spacing_m", LIBRARY_SPACINGS_M)
def test_every_shot_and_receiver_stands_on_the_lattice(spacing_m: float, between: bool) -> None:
    step = lines.path_step(spacing_m, between)
    assert 0 < step <= 1.0
    xs = positions(receivers=24, spacing_m=spacing_m, shots_every=2, shots_between=between)
    receivers = np.arange(24) * spacing_m
    for x in (*xs, *receivers.tolist()):
        assert math.isclose(x / step, round(x / step), abs_tol=1e-9), (x, step)


@pytest.mark.parametrize("between", [False, True])
def test_shots_every_at_least_the_receivers_leaves_the_end_shots(between: bool) -> None:
    for every in (24, 30):
        xs = positions(receivers=24, spacing_m=2.0, shots_every=every, shots_between=between)
        assert len(xs) == 2 and xs[0] < 0 < 46.0 < xs[1]
        nearest = min(abs(x - r) for x in xs for r in np.arange(24) * 2.0)
        assert nearest >= 1.0  # half a spacing at least


def test_a_line_shot_between_receivers_images_its_truth() -> None:
    line = built(
        spec(content=M0_ONLY, noise_snr_db=200.0, spacing_m=1.0, shots_every=4, shots_between=True)
    )
    source = line.sources["1.mseed"]  # the first end shot, before the receivers
    assert source < 0 and math.isclose(source % 1.0, 0.5)
    far = slice(12, 24)
    offsets = np.abs(line.receiver_x[far] - source)
    fs, vs, image = phase_shift(
        line.records["1.mseed"][far],
        SAMPLING_HZ,
        offsets,
        fmin=25.0,
        fmax=45.0,
        vmin=50.0,
        vmax=1000.0,
        nv=1901,
    )
    picked = vs[image.argmax(axis=1)]
    true = line.truth.m0_under(line.receiver_x[12], line.receiver_x[23], fs.astype(np.float64))
    assert np.abs(picked / true - 1).max() < 0.01


def test_ninety_seven_records_sort_as_their_shots() -> None:
    line = make_line(
        spec(
            content=M0_ONLY,
            receivers=96,
            spacing_m=0.5,
            shots_every=1,
            shots_between=True,
            duration_s=0.25,
        )
    )
    names = list(line.records)
    assert len(names) == 97 and names[0] == "01.mseed" and names[-1] == "97.mseed"
    assert sorted(names) == names
    xs = [line.sources[name] for name in names]
    assert xs == sorted(xs)


def test_m0_under_needs_positive_increasing_frequencies() -> None:
    truth = built(BASE).truth
    assert np.isfinite(truth.m0_under(0.0, LENGTH_M, GRID)).all()  # M0 is known on GRID
    for fs in (np.array([10.0, 5.0]), np.array([0.0, 5.0]), np.ones((2, 2))):
        with pytest.raises(ValueError, match="frequencies"):
            truth.m0_under(0.0, LENGTH_M, fs)


def test_a_record_s_image_follows_the_true_m0() -> None:
    # The records and the truth are one model: a shot's phase-shift image has its ridge on the
    # M0 the truth gives for the span of the receivers.
    line = built(spec(content=M0_ONLY, noise_snr_db=30.0, seed=2))
    xt = line.records["1.mseed"]
    offsets = np.abs(line.receiver_x - line.sources["1.mseed"])
    fs, vs, image = phase_shift(
        xt, SAMPLING_HZ, offsets, fmin=10.0, fmax=40.0, vmin=50.0, vmax=1000.0, nv=1901
    )
    picked = vs[image.argmax(axis=1)]
    true = line.truth.m0_under(line.receiver_x[0], line.receiver_x[-1], fs.astype(np.float64))
    assert np.median(np.abs(picked / true - 1)) < 0.02


def test_the_truth_gives_each_shot_its_windows_arrivals_time_and_parts() -> None:
    line = built(BASE)
    for name, source in line.sources.items():
        shot = line.truth.shot(name)
        assert isinstance(shot, ShotTruth)
        assert line.truth.surface_window(name).shape == (RECEIVERS, 2)
        assert np.array_equal(line.truth.surface_window(name), shot.surface_window, equal_nan=True)
        arrivals = line.truth.arrivals(name)
        assert {"direct_p", "air", "head_p_1", "reflection_1"} <= set(arrivals)
        offset = np.abs(line.receiver_x - source)
        np.testing.assert_allclose(arrivals["air"], offset / 343.0)
        np.testing.assert_allclose(arrivals["direct_p"], offset / line.truth.vs_at(source).vp[0])
        assert line.truth.shot_time(name) == 0.0
        assert shot.surface.shape == shot.body.shape == line.records[name].shape


def test_vs_at_gives_the_ground_under_a_position() -> None:
    line = built(spec(lateral=Lateral.FAULT, family=Family.STEPS, seed=4))
    truth = line.truth
    assert isinstance(truth.vs_at(10.0), Ground)
    ends = truth.line_ground.at(0.0), truth.line_ground.at(LENGTH_M)
    assert truth.vs_at(-30.0) == truth.vs_at(0.0) == ends[0]  # past the ends: the end's
    assert truth.vs_at(LENGTH_M + 30.0) == truth.vs_at(LENGTH_M) == ends[1]
    assert truth.vs_at(0.0) != truth.vs_at(LENGTH_M)


def test_a_passive_line_has_no_shot_truth_and_says_so() -> None:
    truth = built(PASSIVE).truth
    for method in (truth.shot, truth.surface_window, truth.arrivals, truth.shot_time):
        with pytest.raises(ValueError, match="passive line has no shots"):
            method("1.mseed")
    fs = np.arange(5.0, 60.0, 5.0)  # its M0 is the ground's all the same
    assert np.isfinite(truth.m0_under(0.0, LENGTH_M, fs)).all()
    assert isinstance(truth.vs_at(10.0), Ground)


def test_an_unknown_record_is_refused_with_the_line_s_records() -> None:
    truth = built(BASE).truth
    for method in (truth.shot, truth.surface_window, truth.arrivals, truth.shot_time):
        with pytest.raises(ValueError, match=r"No record named '9.mseed'.*1.mseed"):
            method("9.mseed")


def test_a_shot_with_no_surface_waves_has_no_level_to_set_its_noise_by() -> None:
    body_only = ShotContent((), 0.5, 0.0, 0.0, 0.0, Q)
    with pytest.raises(ValueError, match="no surface waves"):
        make_line(spec(SMALL, content=body_only))


# The trigger.


def test_trigger_error_puts_the_shot_after_zero() -> None:
    line = built(spec(trigger_error_s=(0.01, 0.02)))
    times = [line.truth.shot_time(name) for name in line.records]
    assert all(0.01 <= t <= 0.02 for t in times)
    assert len(set(times)) == len(times)  # drawn from shot to shot
    for name, t in zip(line.records, times, strict=True):
        assert np.nanmin(line.truth.arrivals(name)["direct_p"]) >= t  # arrivals are in record time
        assert np.nanmin(line.truth.arrivals(name)["air"]) >= t


def test_a_constant_trigger_error_and_none() -> None:
    constant = built(spec(trigger_error_s=(0.015, 0.015), shots_every=12))
    assert [constant.truth.shot_time(n) for n in constant.records] == [0.015] * 3
    none = built(spec(shots_every=12))
    assert [none.truth.shot_time(n) for n in none.records] == [0.0] * 3


def test_nothing_of_a_shot_is_in_the_record_before_its_time() -> None:
    delay = 0.04
    line = built(spec(QUIET, trigger_error_s=(delay, delay)))
    for xt in line.records.values():
        before = xt[:, : round(delay * SAMPLING_HZ) - 1]
        assert np.abs(before).max() < 1e-6 * np.abs(xt).max()
        assert np.abs(xt[:, round(delay * SAMPLING_HZ) + 5 :]).max() > 0.1 * np.abs(xt).max()


# The noise.


def test_white_noise_is_set_by_the_surface_waves_level_at_the_spec_s_snr() -> None:
    for snr_db in (10.0, 20.0, 40.0):
        line = built(spec(noise_snr_db=snr_db))
        for name, xt in line.records.items():
            noise = xt - clean(line, name)
            assert rms(noise) == pytest.approx(level(line, name) * 10 ** (-snr_db / 20), rel=1e-9)


def test_white_noise_has_no_band() -> None:
    line = built(spec(noise_snr_db=10.0))
    for name, xt in line.records.items():
        power = np.abs(np.fft.rfft(xt - clean(line, name), axis=1)) ** 2
        f = np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ)
        inside, above = power[:, f < 100.0].mean(), power[:, f > 150.0].mean()
        assert 0.7 < above / inside < 1.4  # flat to the Nyquist frequency (250 Hz)


def test_banded_noise_holds_its_power_inside_the_band_at_the_spec_s_snr() -> None:
    band = (20.0, 60.0)
    line = built(spec(noise_snr_db=10.0, noise_band_hz=band))
    for name, xt in line.records.items():
        noise = xt - clean(line, name)
        assert rms(noise) == pytest.approx(level(line, name) * 10 ** (-10.0 / 20), rel=1e-9)
        power = np.abs(np.fft.rfft(noise, axis=1)) ** 2
        f = np.fft.rfftfreq(xt.shape[1], 1 / SAMPLING_HZ)
        assert power[:, (f < band[0]) | (f > band[1])].sum() < 1e-9 * power.sum()  # none outside
        lower = power[:, (f >= 20.0) & (f < 40.0)].mean()
        upper = power[:, (f >= 40.0) & (f <= 60.0)].mean()
        assert 0.7 < upper / lower < 1.4  # flat inside it


@pytest.mark.parametrize("band", [None, (10.0, 40.0)])
def test_the_spec_s_noise_band_reaches_add_white_with_the_sampling_rate(
    monkeypatch: pytest.MonkeyPatch, band: tuple[float, float] | None
) -> None:
    calls: list[tuple[tuple[float, float] | None, float | None]] = []
    real = lines.add_white

    def spy(
        xt: np.ndarray,
        snr_db: float,
        rng: np.random.Generator,
        band: tuple[float, float] | None = None,
        *,
        level: float | None = None,
        sampling_hz: float | None = None,
    ) -> np.ndarray:
        calls.append((band, sampling_hz))
        return real(xt, snr_db, rng, band, level=level, sampling_hz=sampling_hz)

    monkeypatch.setattr(lines, "add_white", spy)
    for what in (
        spec(SMALL, noise_band_hz=band),
        spec(PASSIVE, duration_s=10.0, noise_band_hz=band),
    ):
        calls.clear()
        line = make_line(what)
        assert calls == [(band, SAMPLING_HZ)] * len(line.records)  # each record's, shots and field


def test_a_banded_line_is_the_same_bits_from_its_seed_and_draws_the_rest_as_a_white_one_does() -> (
    None
):
    quiet = spec(QUIET_SMALL, bursts=1, spikes=2, noise_band_hz=(5.0, 40.0))
    a, b = make_line(quiet), make_line(quiet)
    assert all(np.array_equal(a.records[k], b.records[k]) for k in a.records)
    white = make_line(spec(quiet, noise_band_hz=None))
    for name, xt in a.records.items():  # the same bursts and spikes: only the 200 dB noise differs
        np.testing.assert_allclose(xt, white.records[name], atol=1e-8 * level(a, name))
        assert not np.array_equal(xt, white.records[name])


def test_every_record_gets_its_own_noise() -> None:
    line = built(spec(noise_snr_db=10.0))
    a, b = (xt - clean(line, name) for name, xt in line.records.items())
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.02


def test_bursts_and_spikes_are_short_events_on_a_few_traces_of_each_record() -> None:
    line = built(spec(QUIET, bursts=2, spikes=3, shots_every=12))
    plain = built(spec(QUIET, shots_every=12))
    for name, xt in line.records.items():
        extra = np.abs(xt - clean(line, name)) > 1e-4 * level(line, name)
        assert extra.any()
        assert extra.any(axis=1).sum() <= 5 * (2 + 3)  # 2 to 5 neighbouring traces each
        assert extra.any(axis=0).sum() <= 2 * 32 + 3 * 1  # bursts 32 samples long, spikes 1
        assert not (
            np.abs(plain.records[name] - clean(plain, name)) > 1e-4 * level(plain, name)
        ).any()


def test_spikes_are_one_sample_long() -> None:
    line = built(spec(QUIET, spikes=2))
    for name, xt in line.records.items():
        extra = np.abs(xt - clean(line, name)) > 1e-4 * level(line, name)
        assert 2 <= extra.sum() <= 2 * 5 and extra.any(axis=0).sum() <= 2  # one sample column each


# The bad traces.


BAD = (("dead", 2), ("reversed", 5), ("clipped", 8), ("ringing", 11))


def test_each_kind_of_bad_trace_is_what_its_name_says() -> None:
    line = built(spec(QUIET, bad_traces=BAD))
    others = [i for i in range(RECEIVERS) if i not in {2, 5, 8, 11}]
    for name, xt in line.records.items():
        signal = clean(line, name)
        peak = np.abs(signal).max(axis=1)
        assert not xt[2].any()  # dead: zero
        np.testing.assert_allclose(xt[5], -signal[5], atol=1e-6 * peak[5])  # reversed
        flat = np.abs(xt[8]).max()
        assert 0.1 - 1e-9 <= flat / peak[8] <= 0.5 + 1e-9  # clipped at a share of its peak
        assert np.sum(np.abs(xt[8]) >= flat * (1 - 1e-12)) >= 3  # flat where it was cut
        ring = xt[11] - signal[11]  # ringing: a sine of 10 to 60 Hz, 0.3 to 1 times the peak
        hz = np.fft.rfftfreq(ring.size, 1 / SAMPLING_HZ)[np.abs(np.fft.rfft(ring)).argmax()]
        assert 10.0 - 1.0 <= hz <= 60.0 + 1.0
        assert 0.3 - 1e-6 <= np.abs(ring).max() / peak[11] <= 1.0 + 1e-6
        np.testing.assert_allclose(xt[others], signal[others], atol=1e-6 * peak[others].min())


def test_a_bad_trace_is_the_same_receiver_with_the_same_defect_in_every_record() -> None:
    line = built(spec(QUIET, bad_traces=BAD))
    first, second = line.records.values()
    clips, rings = [], []
    for name, xt in line.records.items():
        signal = clean(line, name)
        clips.append(np.abs(xt[8]).max() / np.abs(signal[8]).max())
        ring = xt[11] - signal[11]
        rings.append(np.abs(np.fft.rfft(ring)).argmax())
    assert clips[0] == pytest.approx(clips[1], rel=1e-9) and rings[0] == rings[1]
    assert not first[2].any() and not second[2].any()


@pytest.mark.parametrize(
    "bad",
    [
        (("dead", 3), ("ringing", 3), ("clipped", 3), ("reversed", 3)),
        (("reversed", 3), ("clipped", 3), ("ringing", 3), ("dead", 3)),
    ],
)
def test_clipping_and_dead_come_last_whatever_the_order_listed(
    bad: tuple[tuple[str, int], ...],
) -> None:
    line = built(spec(QUIET, bad_traces=bad))
    assert all(not xt[3].any() for xt in line.records.values())  # dead is last of all


def test_a_trace_is_clipped_after_it_rings_and_turns_over() -> None:
    line = built(spec(QUIET, bad_traces=(("clipped", 4), ("ringing", 4), ("reversed", 4))))
    for xt in line.records.values():
        top = np.abs(xt[4]).max()
        # Cut flat over its ringing and its reversal: the same level holds on both signs.
        assert np.sum(xt[4] >= top * (1 - 1e-12)) >= 2 and np.sum(xt[4] <= -top * (1 - 1e-12)) >= 2


def test_the_additive_noise_comes_before_the_defects() -> None:
    # Where a trace is dead, nothing of the noise or the bursts is left in it.
    line = built(spec(noise_snr_db=10.0, bursts=3, spikes=3, bad_traces=(("dead", 6), ("dead", 7))))
    assert all(not xt[6:8].any() for xt in line.records.values())


# The moving source.


def test_a_moving_source_adds_traffic_in_proportion_to_its_strength_and_the_level() -> None:
    one = built(spec(QUIET, moving_source=1.0))
    two = built(spec(QUIET, moving_source=2.0))
    for name in one.records:
        a = one.records[name] - clean(one, name)
        b = two.records[name] - clean(two, name)
        lvl = level(one, name)
        assert rms(a) > 0
        np.testing.assert_allclose(b, 2 * a, atol=1e-6 * lvl)  # the same track, twice as strong
        # About the level at its nearest receiver: held still it would give exactly the level.
        assert 0.3 * lvl < np.sqrt(np.mean(a**2, axis=1)).max() < 3.0 * lvl


def test_without_a_moving_source_nothing_of_one_is_in_the_records() -> None:
    plain = built(QUIET)
    for name, xt in plain.records.items():
        assert rms(xt - clean(plain, name)) < 1e-8 * level(plain, name)


def test_traffic_is_heard_in_at_most_three_records_drawn_among_the_shots() -> None:
    line = built(spec(QUIET_SMALL, moving_source=1.0, shots_every=2))
    assert len(line.records) == 7
    heard = [
        name
        for name, xt in line.records.items()
        if rms(xt - clean(line, name)) > 1e-3 * level(line, name)
    ]
    assert len(heard) == 3
    assert [name for name in line.records if name in heard] == heard  # in the records' order
    other = built(spec(QUIET_SMALL, moving_source=1.0, shots_every=2, seed=2))
    others = [
        name
        for name, xt in other.records.items()
        if rms(xt - clean(other, name)) > 1e-3 * level(other, name)
    ]
    assert len(others) == 3 and others != heard  # which ones is drawn
    # The truth says which: the records a vehicle passes during.
    assert line.truth.traffic == frozenset(heard) and other.truth.traffic == frozenset(others)

    few = built(spec(QUIET, moving_source=1.0))  # two shots: both
    assert all(
        rms(xt - clean(few, name)) > 1e-3 * level(few, name) for name, xt in few.records.items()
    )
    assert few.truth.traffic == frozenset(few.records)
    assert built(QUIET).truth.traffic == frozenset()  # no traffic
    passive = built(spec(PASSIVE, duration_s=10.0, moving_source=1.0))
    assert passive.truth.traffic == frozenset({"1.mseed"}) and not built(PASSIVE).truth.traffic


def test_the_shots_are_all_made_before_any_traffic(monkeypatch: pytest.MonkeyPatch) -> None:
    # The vehicles' curves of the modes would push the shots' out of the cache that holds them,
    # and each shot would find its curves gone: a line is cheaper shots first.
    calls: list[str] = []
    shot_made, vehicle_made = lines.synthesize_shot, lines.synthesize_vehicle

    def shot(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.append("shot")
        return shot_made(*args, **kwargs)

    def vehicle(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.append("vehicle")
        return vehicle_made(*args, **kwargs)

    monkeypatch.setattr(lines, "synthesize_shot", shot)
    monkeypatch.setattr(lines, "synthesize_vehicle", vehicle)
    make_line(spec(SMALL, moving_source=1.0, shots_every=4))
    assert calls == ["shot"] * 4 + ["vehicle"] * 3


def test_a_refused_speed_is_halved_until_the_vehicle_can_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = lines.synthesize_vehicle
    calls: list[tuple[float, dict[str, Any]]] = []

    def refusing(*args: Any, **kwargs: Any) -> np.ndarray:  # noqa: ANN401
        rng = args[5]
        calls.append((float(args[4]), rng.bit_generator.state))
        if abs(args[4]) > 4.0:
            raise ValueError(f"The vehicle must be slower than 0.5 of ..., got speed_mps {args[4]}")
        return real(*args, **kwargs)

    monkeypatch.setattr(lines, "synthesize_vehicle", refusing)
    line = make_line(spec(SMALL, moving_source=1.0))
    assert len(line.records) == 2

    runs: list[list[tuple[float, dict[str, Any]]]] = [[]]
    for call in calls:
        runs[-1].append(call)
        if abs(call[0]) <= 4.0:
            runs.append([])
    runs.pop()  # the empty one after the last
    assert len(runs) == 2  # one vehicle for each record
    for run in runs:
        speeds = [speed for speed, _ in run]
        assert len(run) >= 2 and abs(speeds[0]) >= 5.0  # drawn between 5 and 25 m/s: refused
        assert all(b == a / 2 for a, b in pairwise(speeds))
        assert all(state == run[0][1] for _, state in run)  # a refusal draws nothing


def test_a_speed_no_halving_saves_is_refused_with_the_vehicle_s_own_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refusing(*args: Any, **kwargs: Any) -> np.ndarray:  # noqa: ANN401, ARG001
        raise ValueError("The vehicle's band is outside the grid")

    monkeypatch.setattr(lines, "synthesize_vehicle", refusing)
    with pytest.raises(ValueError, match="band is outside the grid"):
        make_line(spec(SMALL, moving_source=1.0))


def test_traffic_on_a_long_record_is_made_over_a_window_around_its_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lines, "_VEHICLE_WINDOW_S", 4.0)
    base = spec(PASSIVE, duration_s=12.0, noise_snr_db=200.0)
    extra = built(spec(base, moving_source=2.0)).records["1.mseed"] - built(base).records["1.mseed"]
    active = np.flatnonzero(np.abs(extra).max(axis=0) > 1e-6)
    assert active.size > 0 and active[-1] - active[0] + 1 <= round(4.0 * SAMPLING_HZ)
    assert np.abs(extra).max() > 0.2  # traffic at twice the field's level at its nearest receiver
    window = extra[:, active[0] : active[-1] + 1]
    edge = round(0.25 * SAMPLING_HZ)  # tapered: faint at both its ends
    assert np.abs(window[:, :edge]).max() < 0.5 * np.abs(window).max()
    assert np.abs(window[:, -edge:]).max() < 0.5 * np.abs(window).max()


def test_traffic_on_a_short_record_is_made_over_all_of_it() -> None:
    line = built(spec(QUIET, moving_source=2.0))
    for name, xt in line.records.items():
        extra = np.abs(xt - clean(line, name)).max(axis=0) > 1e-6
        assert extra.sum() > 0.5 * extra.size  # a vehicle heard throughout a 1.5 s record


# Determinism.


FULL = spec(
    SMALL,
    shots_every=6,
    bursts=2,
    spikes=1,
    moving_source=1.0,
    bad_traces=(("clipped", 2), ("ringing", 6), ("dead", 9), ("reversed", 10)),
    trigger_error_s=(0.0, 0.01),
    water_table_m=2.0,
    lateral=Lateral.VARYING,
)


def test_same_spec_same_arrays() -> None:
    a, b = make_line(FULL), make_line(FULL)  # every part of the recipe, twice
    assert a.records.keys() == b.records.keys() and len(a.records) == 3
    assert all(np.array_equal(a.records[k], b.records[k]) for k in a.records)
    assert np.array_equal(a.receiver_x, b.receiver_x) and a.sources == b.sources
    for name in a.records:
        assert np.array_equal(
            a.truth.surface_window(name), b.truth.surface_window(name), equal_nan=True
        )
        assert a.truth.shot_time(name) == b.truth.shot_time(name)
    assert a.truth.vs_at(5.0) == b.truth.vs_at(5.0)
    other = make_line(spec(FULL, seed=FULL.seed + 1))
    assert not np.array_equal(other.records["1.mseed"], a.records["1.mseed"])


def test_a_passive_line_is_the_same_bits_from_its_seed() -> None:
    small = spec(
        PASSIVE, duration_s=10.0, moving_source=1.0, bursts=1, spikes=1, bad_traces=(("dead", 3),)
    )
    a, b = make_line(small), make_line(small)
    assert np.array_equal(a.records["1.mseed"], b.records["1.mseed"])


# The smoke line that hears traffic made in a process of its own: its records' digest.
_DIGEST_SCRIPT = """
import hashlib
from sigpipe.synthetic.library import smoke
from sigpipe.synthetic.lines import make_line
line = make_line(next(spec for spec in smoke() if spec.moving_source > 0))
digest = hashlib.sha256()
for name, xt in line.records.items():
    digest.update(name.encode() + xt.tobytes())
print(digest.hexdigest())
"""


def test_a_line_is_the_same_bits_at_any_blas_thread_count() -> None:
    # BLAS splits a sum among its threads in an order that depends on how many: nothing that
    # feeds a record is a BLAS sum (numpy's own instead), so a spec gives the same bits under 1
    # thread and under 4: noise, traffic and all.
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", _DIGEST_SCRIPT],
            env=os.environ | {"OPENBLAS_NUM_THREADS": str(n), "OMP_NUM_THREADS": str(n)},
            stdout=subprocess.PIPE,
            text=True,
        )
        for n in (1, 4)
    ]
    digests = [run.communicate(timeout=120)[0].strip() for run in runs]
    assert all(run.returncode == 0 for run in runs)
    assert len(digests[0]) == 64 and digests[0] == digests[1]


# The water table.


def test_a_water_table_reaches_the_ground_the_records_and_the_arrivals() -> None:
    dry, wet = built(spec(seed=3)), built(spec(seed=3, water_table_m=1.5))
    x = 20.0
    assert dry.truth.vs_at(x).vs[0] == wet.truth.vs_at(x).vs[0]
    ground = wet.truth.vs_at(x)
    tops = np.concatenate(([0.0], np.cumsum(ground.thickness[:-1])))
    assert all(vp >= WATER_VP for vp, top in zip(ground.vp, tops, strict=True) if top >= 1.5 - 1e-9)
    assert dry.truth.vs_at(x).vp != ground.vp
    name = "1.mseed"
    heads = [k for k in dry.truth.arrivals(name) if k.startswith("head_p")]
    assert any(
        not np.array_equal(dry.truth.arrivals(name)[k], wet.truth.arrivals(name)[k], equal_nan=True)
        for k in heads
    )
    assert not np.array_equal(dry.records[name], wet.records[name])


@pytest.mark.parametrize("lateral", [Lateral.VARYING, Lateral.CHANNEL, Lateral.FAULT])
def test_a_saturated_line_has_m0_on_the_whole_grid_everywhere(lateral: Lateral) -> None:
    line = built(spec(SMALL, lateral=lateral, water_table_m=1.0, seed=5))
    for x in np.arange(0.0, 12.0, 1.0):
        assert np.isfinite(line.truth.m0_under(x, x + 1.0, GRID)).all()
    assert np.isfinite(line.truth.m0_under(0.0, 11.0, GRID)).all()


# The spec.


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        pytest.param({"mode": "ambient"}, "mode", id="a mode that does not exist"),
        pytest.param({"mode": "passive"}, "field", id="passive without a field"),
        pytest.param({"field": FIELD}, "field", id="a field on an active line"),
        pytest.param({"mode": "passive-active", "field": FIELD}, "field", id="and passive-active"),
        pytest.param({"receivers": 1}, "receivers", id="one receiver"),
        pytest.param({"spacing_m": 0.0}, "spacing_m", id="no spacing"),
        pytest.param({"spacing_m": math.nan}, "spacing_m", id="NaN spacing"),
        pytest.param({"receivers": 5, "spacing_m": 1.0}, "long", id="a line under 10 m"),
        pytest.param({"sampling_hz": 0.0}, "sampling_hz", id="no sampling"),
        pytest.param({"duration_s": 0.0}, "duration_s", id="no duration"),
        pytest.param({"shots_every": 0}, "shots_every", id="shots every 0"),
        pytest.param({"noise_snr_db": math.inf}, "noise_snr_db", id="infinite SNR"),
        pytest.param({"noise_band_hz": (math.nan, 40.0)}, "noise_band_hz", id="a NaN band edge"),
        pytest.param({"noise_band_hz": (10.0, math.inf)}, "noise_band_hz", id="an infinite edge"),
        pytest.param({"noise_band_hz": (0.0, 40.0)}, "noise_band_hz", id="a band from 0 Hz"),
        pytest.param({"noise_band_hz": (-5.0, 40.0)}, "noise_band_hz", id="a negative edge"),
        pytest.param({"noise_band_hz": (40.0, 10.0)}, "noise_band_hz", id="a reversed band"),
        pytest.param({"noise_band_hz": (10.0, 10.0)}, "noise_band_hz", id="an empty band"),
        pytest.param({"noise_band_hz": (10.0, 250.0)}, "noise_band_hz", id="up to the Nyquist"),
        pytest.param({"noise_band_hz": (10.0, 300.0)}, "noise_band_hz", id="over the Nyquist"),
        pytest.param({"bursts": -1}, "bursts", id="negative bursts"),
        pytest.param({"spikes": -1}, "spikes", id="negative spikes"),
        pytest.param({"moving_source": -1.0}, "moving_source", id="negative traffic"),
        pytest.param({"moving_source": math.nan}, "moving_source", id="NaN traffic"),
        pytest.param({"bad_traces": (("burnt", 3),)}, "kind", id="a kind that does not exist"),
        pytest.param({"bad_traces": (("dead", 24),)}, "receiver", id="a receiver past the last"),
        pytest.param({"bad_traces": (("dead", -1),)}, "receiver", id="a negative receiver"),
        pytest.param({"trigger_error_s": (0.02, 0.01)}, "trigger_error_s", id="a reversed range"),
        pytest.param({"trigger_error_s": (-0.01, 0.01)}, "trigger_error_s", id="a negative error"),
        pytest.param({"trigger_error_s": (0.0, 2.0)}, "trigger_error_s", id="past the record"),
        pytest.param({"water_table_m": -1.0}, "depth", id="a table above the surface"),
        pytest.param({"seed": -1}, "seed", id="a negative seed"),
    ],
)
def test_a_spec_refuses_what_makes_no_line(changes: dict[str, Any], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        spec(**changes)


def test_a_spec_has_white_noise_or_a_band_under_the_nyquist_frequency() -> None:
    assert BASE.noise_band_hz is None  # white, flat to the Nyquist frequency (250 Hz)
    assert spec(noise_band_hz=(10.0, 249.9)).noise_band_hz == (10.0, 249.9)
    assert spec(noise_band_hz=(10.0, 40.0)) != BASE


def test_a_passive_spec_is_valid_with_its_field_only() -> None:
    assert PASSIVE.field is FIELD and PASSIVE.mode == "passive"
    assert spec(PASSIVE, field=dataclasses.replace(FIELD, sources=50)).field is not FIELD


def test_a_spec_is_a_hashable_value() -> None:
    twin = dataclasses.replace(PASSIVE)
    assert twin == PASSIVE and hash(twin) == hash(PASSIVE)
    assert len({PASSIVE, twin, BASE, dataclasses.replace(BASE)}) == 2
    assert spec(PASSIVE, seed=2) != PASSIVE and spec(BASE, water_table_m=1.0) != BASE
    with pytest.raises(dataclasses.FrozenInstanceError):
        BASE.seed = 3  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]


def test_a_line_is_read_only() -> None:
    line = built(SMALL)
    xt = line.records["1.mseed"]
    with pytest.raises(ValueError, match="read-only"):
        xt[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        line.receiver_x[0] = 1.0


# The clean twin: a line's ground and shots without what the line adds to its waves.

# Every disturbance a shot line can carry: noise, bursts, spikes, traffic, bad traces and trigger
# errors, on a varying ground.
NOISY = spec(
    BASE,
    lateral=Lateral.VARYING,
    bursts=2,
    spikes=3,
    moving_source=0.6,
    bad_traces=(("dead", 5), ("clipped", 9)),
    trigger_error_s=(0.002, 0.02),
)


def test_a_clean_twin_has_its_lines_ground_and_shots() -> None:
    for line_spec in (NOISY, spec(PASSIVE, bursts=1, spikes=2, bad_traces=(("dead", 5),))):
        line, twin = built(line_spec), built(lines.clean_twin(line_spec))
        assert twin.spec.clean and not line.spec.clean
        assert twin.spec == dataclasses.replace(line_spec, clean=True)
        assert twin.truth.line_ground == line.truth.line_ground
        assert twin.sources == line.sources and set(twin.records) == set(line.records)
        np.testing.assert_array_equal(twin.receiver_x, line.receiver_x)


def test_a_clean_twin_holds_only_its_waves() -> None:
    line, twin = built(NOISY), built(lines.clean_twin(NOISY))
    assert any(line.truth.shot_time(name) != 0.0 for name in line.records)
    assert line.truth.traffic and not twin.truth.traffic
    for name, xt in twin.records.items():
        assert twin.truth.shot_time(name) == 0.0
        waves = clean(twin, name)
        np.testing.assert_allclose(xt, waves, rtol=0.0, atol=1e-12 * np.abs(waves).max())
    # A passive twin keeps its field, its signal, whatever the line adds to it.
    quiet, loud = (
        built(lines.clean_twin(spec(PASSIVE, noise_snr_db=db, bursts=b, spikes=k, bad_traces=bad)))
        for db, b, k, bad in ((60.0, 0, 0, ()), (10.0, 2, 3, (("dead", 5),)))
    )
    np.testing.assert_array_equal(quiet.records["1.mseed"], loud.records["1.mseed"])
