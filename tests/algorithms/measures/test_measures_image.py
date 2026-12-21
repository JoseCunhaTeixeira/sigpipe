"""The measures of a dispersion image and of a mode 0 pick and its curve on synthetic images."""

import math

import numpy as np
import pytest
from scipy.signal import find_peaks

from sigpipe.algorithms.dispersion.picking.box import pick_box
from sigpipe.algorithms.dispersion.picking.lasso import pick_lasso
from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.dispersion.resolution import noise_floor, shortest_picked_wavelength
from sigpipe.algorithms.measures.curve import jump_steps, measure_curve, slide_of
from sigpipe.algorithms.measures.image import (
    background,
    coherent_columns,
    competing_ridges,
    edge_peaks,
    measure_image,
)
from sigpipe.algorithms.measures.pick import half_widths, measure_pick, strong_band
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import Box, Picking
from sigpipe.objects.measures.limits import CurveLimits, ImageLimits
from sigpipe.objects.measures.report import Measure

ACQUISITION = LinearAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(24)),
)
FREQUENCIES_HZ = np.arange(5.0, 60.5, 0.5)
VELOCITIES_M_PER_S = np.arange(10.0, 1_001.0, 1.0)
FLOOR = 1 / math.sqrt(24)


def _ridge(
    velocities_m_per_s: np.ndarray, height: float | np.ndarray = 0.8, width: float = 0.05
) -> np.ndarray:
    """A ridge along `velocities_m_per_s`, of `height` (one, or a column of one by frequency),
    its spread `width` times its velocity."""
    centers_m_per_s = velocities_m_per_s[:, None]
    return height * np.exp(
        -0.5 * ((VELOCITIES_M_PER_S - centers_m_per_s) / (width * centers_m_per_s)) ** 2
    )


def _image(fv_map: np.ndarray) -> DispersionImage:
    return DispersionImage(
        energies=FLOOR + fv_map,
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


MODE_0 = 150 + 250 * np.exp(-FREQUENCIES_HZ / 15)


def _mode_0(image: DispersionImage) -> DispersionCurve:
    """Mode 0's curve as the tracker picks it on `image`."""
    picked = pick_modes(image, Picking())
    assert picked is not None
    (mode_0,) = picked.curves
    return mode_0


def test_a_ridge_is_coherent_where_it_rises_above_the_noise_floor() -> None:
    heights = np.where(FREQUENCIES_HZ < 30, 0.8, 0.05)
    image = _image(_ridge(MODE_0) * heights[:, None])

    assert noise_floor(image) == FLOOR
    coherent = coherent_columns(image, level=0.3)
    np.testing.assert_array_equal(coherent, FREQUENCIES_HZ < 30)


def test_peaks_on_the_grids_top_count_only_where_the_window_resolves_velocity() -> None:
    # From 40 Hz the ridge sits just past the grid's top: its energy peaks on the edge. The
    # window (23 m) tells 1000 m/s from infinity only above 1000 / 23 = 43.5 Hz.
    image = _image(_ridge(np.where(FREQUENCIES_HZ >= 40, 1_010.0, MODE_0)))
    coherent = coherent_columns(image, level=0.3)

    low, high = edge_peaks(image, coherent, edge_fraction=0.02)

    assert low == 0
    assert high == int(((FREQUENCIES_HZ >= 40) & (FREQUENCIES_HZ * 23 > 1_000)).sum())


def test_a_second_ridge_competes() -> None:
    image = _image(np.maximum(_ridge(MODE_0), _ridge(1.6 * MODE_0)))
    coherent = coherent_columns(image, level=0.3)

    competing = competing_ridges(image, coherent, ratio=0.7, separation=0.15)

    assert competing[coherent].all()
    assert not competing_ridges(_image(_ridge(MODE_0)), coherent, ratio=0.7, separation=0.15).any()


def test_a_ridges_alias_does_not_compete() -> None:
    # Receivers 1 m apart alias the ridge to 1 / (1 / v + 1 / f), under one spacing in
    # wavelength, as bright as the ridge: here brighter, from 20 Hz (below, it lies within a step
    # of the grid of one spacing). The picker never searches there: it picks the ridge.
    alias = _ridge(1 / (1 / MODE_0 + 1 / FREQUENCIES_HZ), 0.85) * (FREQUENCIES_HZ >= 20)[:, None]
    image = _image(np.maximum(_ridge(MODE_0), alias))
    coherent = coherent_columns(image, level=0.3)

    assert not competing_ridges(image, coherent, ratio=0.7, separation=0.15).any()
    curve = _mode_0(image)
    assert np.allclose(
        curve.velocities_m_per_s, np.interp(curve.frequencies_hz, FREQUENCIES_HZ, MODE_0), rtol=0.02
    )


def test_a_clean_ridges_pick_scores_as_a_plane_wave() -> None:
    image = _image(_ridge(MODE_0))
    curve = _mode_0(image)

    measures = measure_pick(image, curve)

    assert measures.point_count > 10
    assert measures.band_hz is not None
    assert measures.on_data_fraction is not None and measures.on_data_fraction > 0.9
    assert (
        measures.constant_wavelength_fraction is not None
        and measures.constant_wavelength_fraction < 0.2
    )
    assert measure_pick(image, None).point_count == 0
    assert measure_pick(image, None).sharpness is None


def test_a_pick_under_a_brighter_ridge_is_off_its_data_on_its_own_ridge() -> None:
    # Under 30 Hz a ridge 1.6 times faster than mode 0 and brighter (0.8 against 0.5): mode 0's pick
    # lies off its columns' brightest value there, 45 % of it, but on its own crest.
    lower = _ridge(1.6 * MODE_0) * (FREQUENCIES_HZ < 30)[:, None]
    image = _image(np.maximum(_ridge(MODE_0, height=0.5), lower))

    measures = measure_pick(image, _mode_0(image))

    assert (measures.on_data_fraction or 0.0) < 0.6
    assert (measures.on_ridge_fraction or 0.0) > 0.9


def test_a_picks_strong_band_is_where_it_lies_on_its_data() -> None:
    # From 30 Hz a ridge 1.6 times faster than mode 0 and brighter: mode 0's curve lies on its
    # data below 30 Hz alone; with no brighter ridge, over its whole band.
    curve = DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=MODE_0,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )
    upper = _ridge(1.6 * MODE_0) * (FREQUENCIES_HZ >= 30)[:, None]
    competed = _image(np.maximum(_ridge(MODE_0, height=0.5), upper))
    alone = _image(_ridge(MODE_0, height=0.5))

    def band(image: DispersionImage) -> tuple[float, float] | None:
        return strong_band(
            image, curve, min_prominence=0.5, min_on_data_fraction=0.7, min_point_count=5
        )

    assert band(competed) == (5.0, 29.5)
    assert band(alone) == (5.0, 60.0)


def test_a_pick_is_on_its_data_as_far_as_the_window_resolves_its_velocity() -> None:
    # A curve 15 % faster than its ridge: on the data where its wavelengths are long (a quarter of
    # the wavelength over the window's 23 m, up to 25 %, resolves no better), off it where they
    # are short (10 %).
    image = _image(_ridge(MODE_0))
    long, short = (
        DispersionCurve(
            frequencies_hz=FREQUENCIES_HZ[band],
            velocities_m_per_s=1.15 * MODE_0[band],
            wave_type="rayleigh",
            velocity_type="phase",
            mode=0,
            acquisition=ACQUISITION,
            position=ACQUISITION.mid_position_m,
        )
        for band in (FREQUENCIES_HZ <= 10, FREQUENCIES_HZ >= 35)
    )

    assert measure_pick(image, long).on_data_fraction == 1.0
    assert measure_pick(image, short).on_data_fraction == 0.0


def test_a_pick_on_the_grids_top_is_measured_on_its_last_row() -> None:
    # Under 15 Hz the pick sits on the grid's top velocity, a hair above it once rounded (a
    # column peaking on the grid's edge, as a passive profile's low frequencies do): measured on the
    # grid's last row, never past its end (a settings search failed there).
    image = _image(_ridge(MODE_0))
    curve = _mode_0(image)
    top = curve.replace(
        velocities_m_per_s=np.where(
            curve.frequencies_hz < 15, VELOCITIES_M_PER_S[-1] + 1e-3, curve.velocities_m_per_s
        )
    )

    measures = measure_pick(image, top)

    assert measures.sharpness is not None and math.isfinite(measures.sharpness)
    assert measures.prominence is not None and math.isfinite(measures.prominence)


def test_the_background_off_the_ridge_and_its_stripes() -> None:
    # A clean ridge over the noise floor; noise all over it; every other column noisier.
    clean = _image(_ridge(MODE_0))
    noisy = _image(
        _ridge(MODE_0)
        + np.random.default_rng(0).uniform(0.0, 0.3, (FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size))
    )
    striped = _image(
        _ridge(MODE_0) + np.where(np.arange(FREQUENCIES_HZ.size) % 2 == 0, 0.3, 0.0)[:, None]
    )

    levels = background(clean, coherent_columns(clean, 0.3), separation=0.25)

    # Off the ridge a clean image holds its floor alone, over the ridge's peak.
    assert abs(float(np.nanmedian(levels)) - FLOOR / (FLOOR + 0.8)) < 0.01

    def measured(image: DispersionImage) -> dict[str, float | None]:
        return {one.name: one.value for one in measure_image(image, ImageLimits()).measures}

    quiet, loud, banded = measured(clean), measured(noisy), measured(striped)
    # Each says its kind: a page reads it, never a list of the measures by name.
    kinds = {one.name: one.kind for one in measure_image(clean, ImageLimits()).measures}
    assert {name: kind for name, kind in kinds.items() if kind != "number"} == {
        "coherent_columns": "fraction",
        "ridge_at_min_velocity_fraction": "fraction",
        "ridge_at_max_velocity_fraction": "fraction",
        "band_at_min_frequency": "boolean",
        "band_at_max_frequency": "boolean",
        "competing_ridges": "fraction",
    }
    assert quiet["background"] is not None and loud["background"] is not None
    assert quiet["background"] < loud["background"]
    assert quiet["stripes"] is not None and banded["stripes"] is not None
    assert quiet["stripes"] < 0.01 < banded["stripes"]


def _noisy_images(count: int) -> list[DispersionImage]:
    """Two ridges over a random floor, every 17th column rounded to a tenth: equal neighbours,
    flat tops and steps."""
    generator = np.random.default_rng(7)
    images: list[DispersionImage] = []
    for _ in range(count):
        second = np.full(FREQUENCIES_HZ.size, 400 + 300 * generator.random())
        fv_map = _ridge(MODE_0) + _ridge(second, 0.4 + 0.4 * generator.random())
        fv_map += 0.3 * generator.random(fv_map.shape)
        fv_map[::17] = fv_map[::17].round(1)
        images.append(_image(fv_map))
    return images


def test_the_background_and_the_competing_ridges_are_each_columns_alone() -> None:
    # Column by column, as their definitions read; the image at once gives the same.
    for image in _noisy_images(6):
        coherent = coherent_columns(image, level=0.3)
        velocities_m_per_s = np.asarray(image.velocities_m_per_s, dtype=float)
        shortest = shortest_picked_wavelength(image.acquisition) or 0.0
        searched = (velocities_m_per_s[None, :] >= 30.0) & (
            velocities_m_per_s[None, :] >= shortest * FREQUENCIES_HZ[:, None]
        )
        above = np.where(searched, image.energies, 0.0)
        levels = np.full(FREQUENCIES_HZ.size, np.nan)
        competing = np.zeros(FREQUENCIES_HZ.size, dtype=bool)
        for row in np.flatnonzero(coherent):
            best = int(above[row].argmax())
            away = searched[row] & (
                np.abs(velocities_m_per_s - velocities_m_per_s[best])
                > 0.25 * velocities_m_per_s[best]
            )
            if above[row][best] > 0 and away.any():
                levels[row] = np.median(image.energies[row][away]) / above[row][best]
            peaks, _ = find_peaks(image.energies[row], height=0.7 * above[row][best])
            competing[row] = any(
                searched[row][peak]
                and abs(velocities_m_per_s[peak] - velocities_m_per_s[best])
                >= 0.15 * velocities_m_per_s[best]
                for peak in peaks
            )

        np.testing.assert_array_equal(background(image, coherent, 0.25, 30.0), levels)
        np.testing.assert_array_equal(competing_ridges(image, coherent, 0.7, 0.15, 30.0), competing)


def test_the_half_widths_are_each_peaks_alone() -> None:
    # Each peak's width at half its height, walked out from it; on the grid's ends, flat
    # columns and peaks below their neighbours too.
    generator = np.random.default_rng(3)
    columns = generator.random((60, VELOCITIES_M_PER_S.size)) ** 4
    columns[:5] = 0.0
    columns[5:10] = 1.0
    peaks = generator.integers(0, VELOCITIES_M_PER_S.size, 60)
    peaks[10:13] = (0, VELOCITIES_M_PER_S.size - 1, VELOCITIES_M_PER_S.size // 2)
    expected = []
    for column, peak in zip(columns, peaks, strict=True):
        low = high = int(peak)
        while low > 0 and column[low - 1] >= column[peak] / 2:
            low -= 1
        while high < VELOCITIES_M_PER_S.size - 1 and column[high + 1] >= column[peak] / 2:
            high += 1
        expected.append(VELOCITIES_M_PER_S[high] - VELOCITIES_M_PER_S[low])

    np.testing.assert_array_equal(half_widths(columns, peaks, VELOCITIES_M_PER_S), expected)


def test_an_images_measures_say_what_they_cover() -> None:
    # Coherent below 30 Hz: under half the image's columns, from its lowest frequency, and over
    # under half the usable band within the image (10 to 29.5 Hz of 10 to 60, of 10 to 80).
    heights = np.where(FREQUENCIES_HZ < 30, 0.8, 0.05)
    report = measure_image(_image(_ridge(MODE_0) * heights[:, None]), ImageLimits(), (10.0, 80.0))
    measures = {measure.name: measure for measure in report.measures}

    assert report.coherent_band_hz == (5.0, 29.5) and report.usable_band_hz == (10.0, 60.0)
    assert not measures["coherent_columns"].passed
    assert not measures["band_at_min_frequency"].passed and measures["band_at_max_frequency"].passed
    assert measures["band_fraction_of_usable"].value == 0.39
    assert not measures["band_fraction_of_usable"].passed
    assert all(measure.of == "image" and measure.over for measure in report.measures)


def test_an_images_coherent_fraction_of_the_usable_band_is_at_most_all_of_it() -> None:
    # Coherent over the whole image, its records usable from 10 to 40 Hz: all of that band, never
    # more, however far beyond it the image is coherent.
    report = measure_image(_image(_ridge(MODE_0) * 0.8), ImageLimits(), (10.0, 40.0))
    measures = {measure.name: measure for measure in report.measures}

    assert report.coherent_band_hz is not None
    low_hz, high_hz = report.coherent_band_hz
    assert high_hz - low_hz > 30.0
    assert measures["band_fraction_of_usable"].value == 1.0
    assert report.coherent_band_fraction == 1.0


def test_an_image_without_a_coherent_column_leaves_its_edges_unknown() -> None:
    # No coherent column: no peak to count on the grid's edges (None), never a count of 0.
    report = measure_image(
        _image(np.zeros((FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size))), ImageLimits()
    )

    assert not report.coherent_columns.any()
    assert report.low_edge_column_count is None and report.high_edge_column_count is None


def test_the_usable_band_counts_within_the_images_frequencies() -> None:
    # Usable to 120 Hz, the image to 60: a ridge coherent over all of it uses all it can.
    report = measure_image(_image(_ridge(MODE_0)), ImageLimits(), usable_band_hz=(5.0, 120.0))

    assert report.coherent_band_fraction == 1.0 and report.usable_band_hz == (5.0, 60.0)
    # Nothing coherent: nothing else to measure.
    (only,) = measure_image(_image(0 * _ridge(MODE_0)), ImageLimits()).measures
    assert only.name == "coherent_columns" and only.value == 0 and not only.passed


def test_a_curve_is_measured_on_its_images_rows_within_its_band() -> None:
    image = _image(_ridge(MODE_0))
    curve = _mode_0(image)

    report = measure_curve(image, curve, CurveLimits(), nearest_offset_m=40.0)

    # One point on each of the image's rows within the curve's band, each on its column's
    # brightest value: resampled over wavelength, a curve crowds its points into the long
    # wavelengths, where the ridge is broadest.
    within = (curve.frequencies_hz.min() <= FREQUENCIES_HZ) & (
        curve.frequencies_hz.max() >= FREQUENCIES_HZ
    )
    assert report.pick.point_count == np.count_nonzero(within)
    assert report.pick.on_data_fraction == 1.0
    assert report.pick.band_hz is not None and report.pick.band_hz[1] < 60
    assert all(one.of == "curve" and one.over for one in report.measures)


def test_a_pick_as_made_is_measured_on_its_own_points() -> None:
    # The tracker's points as picked (kept with its curve), on the image's rows, with 5 Hz of
    # them left out: the pick's measures read those points, not the rows of the gap.
    image = _image(_ridge(MODE_0))
    curve = _mode_0(image)
    assert curve.picked_frequencies_hz is not None and curve.picked_velocities_m_per_s is not None
    kept = (curve.picked_frequencies_hz < 20) | (curve.picked_frequencies_hz > 25)
    gapped = curve.replace(
        frequencies_hz=curve.picked_frequencies_hz[kept],
        velocities_m_per_s=curve.picked_velocities_m_per_s[kept],
        velocity_stds_m_per_s=None,
    )

    assert np.isin(gapped.frequencies_hz, FREQUENCIES_HZ).all()
    assert measure_pick(image, gapped).point_count == np.count_nonzero(kept)


def test_a_lasso_curve_s_image_measures_leave_out_the_gap_between_its_runs() -> None:
    # A ridge the image holds at 5-18 and 40-60 Hz only, one lasso along it: the curve has no
    # point between its two runs, and its pick's measures read no row there.
    held = ((FREQUENCIES_HZ <= 18) | (FREQUENCIES_HZ >= 40))[:, None]
    image = _image(np.where(held, _ridge(MODE_0), 0.0))
    upper = [(float(f), float(v) * 1.2) for f, v in zip(FREQUENCIES_HZ, MODE_0, strict=True)]
    lower = [(float(f), float(v) * 0.8) for f, v in zip(FREQUENCIES_HZ, MODE_0, strict=True)]
    curve = pick_lasso(image, upper + lower[::-1], 0)
    assert not ((curve.frequencies_hz > 18) & (curve.frequencies_hz < 40)).any()

    report = measure_curve(image, curve, CurveLimits())

    assert report.pick.band_hz is not None
    in_gap = (FREQUENCIES_HZ > 18.5) & (FREQUENCIES_HZ < 39.5)
    within = (curve.frequencies_hz.min() <= FREQUENCIES_HZ) & (
        curve.frequencies_hz.max() >= FREQUENCIES_HZ
    )
    assert report.pick.point_count <= np.count_nonzero(within & ~in_gap)
    assert report.pick.on_data_fraction == 1.0


@pytest.mark.parametrize(
    ("frequencies_hz", "velocities_m_per_s", "jump"),
    [
        # A steep branch's own fall between two 1 Hz columns; a gentle rise.
        ((8.0, 9.0), (332.0, 220.0), 0.0),
        ((20.0, 26.0), (200.0, 215.0), 0.0),
        # A rise no mode's wavelength makes, between two 1 Hz columns; a fall steeper than a
        # steep branch's.
        ((12.0, 13.0), (200.0, 300.0), 0.5),
        ((20.0, 20.5), (300.0, 180.0), 0.4),
    ],
)
def test_a_step_between_two_picks_is_a_jump_where_no_one_mode_steps_so(
    frequencies_hz: tuple[float, float], velocities_m_per_s: tuple[float, float], jump: float
) -> None:
    steps = jump_steps(np.array(frequencies_hz), np.array(velocities_m_per_s))

    np.testing.assert_allclose(steps, [jump])


def test_a_box_over_picks_standing_alone_is_refused() -> None:
    # The ridge only every tenth column (5 Hz apart): each pick a run of its own, none kept, and
    # no curve made up across the gaps between them.
    held = np.arange(FREQUENCIES_HZ.size) % 10 == 0
    image = _image(np.where(held[:, None], _ridge(MODE_0), 0.0))

    with pytest.raises(ValueError, match="the bounds keep 0 of the curve's points, too few"):
        pick_box(image, [Box(mode=0)], resample_over_wavelength=True)


def test_a_lasso_curve_s_narrow_gaps_are_read_from_its_picks() -> None:
    # A ridge the image holds to 20 Hz, then 2 Hz on and 4 Hz off: picks more than two columns
    # apart are a gap the lasso's curve does not cross, however narrow beside its points' spacing.
    # Every pick is on the data: so is the curve, its gaps' rows not read.
    held = (FREQUENCIES_HZ <= 20) | ((FREQUENCIES_HZ - 20) % 6 > 4)
    image = _image(np.where(held[:, None], _ridge(MODE_0), 0.0))
    upper = [(float(f), float(v) * 1.2) for f, v in zip(FREQUENCIES_HZ, MODE_0, strict=True)]
    lower = [(float(f), float(v) * 0.8) for f, v in zip(FREQUENCIES_HZ, MODE_0, strict=True)]
    curve = pick_lasso(image, upper + lower[::-1], 0)

    report = measure_curve(image, curve, CurveLimits())

    assert report.pick.on_data_fraction == 1.0


def test_the_nearest_shot_is_reported() -> None:
    image = _image(_ridge(MODE_0))
    report = measure_curve(image, _mode_0(image), CurveLimits(), 1.0)
    near = {one.name: one for one in report.measures}

    # Reported, never judged: no limit, whatever its distance.
    assert (near["near_offset_m"].value, near["near_offset_m"].unit) == (1.0, "m")
    assert near["near_offset_m"].threshold is None and near["near_offset_m"].passed
    # The uncertainty is reported: no limit.
    assert near["uncertainty"].threshold is None and near["uncertainty"].passed
    # Each says its kind: a page reads it, never a list of the measures by name.
    assert {name: one.kind for name, one in near.items() if one.kind != "number"} == {
        "on_data_fraction": "fraction",
        "constant_wavelength_fraction": "fraction",
        "aliased_fraction": "fraction",
        "beyond_reach_fraction": "fraction",
        "max_jump": "fraction",
        "air_wave_fraction": "fraction",
        "uncertainty": "fraction",
    }
    # No pick: the pick's measures only, none of its points.
    missing = {one.name: one for one in measure_curve(image, None, CurveLimits()).measures}
    assert list(missing) == [
        "sharpness",
        "prominence",
        "on_data_fraction",
        "constant_wavelength_fraction",
        "point_count",
    ]
    assert not missing["point_count"].passed


def test_a_curve_is_flagged_not_a_wave_only_under_0_6_times_a_plane_waves_width() -> None:
    # Ridges narrower and narrower than a plane wave's through the window: the sharpness measure
    # passes down to 0.6, fails under it (0.8 flagged clear mode 0 curves on field profiles).
    measured = []
    for width in (0.05, 0.08, 0.1):
        image = _image(_ridge(MODE_0, width=width))
        report = measure_curve(image, _mode_0(image), CurveLimits())
        (sharpness,) = [one for one in report.measures if one.name == "sharpness"]
        assert sharpness.value is not None
        measured.append((sharpness.value, sharpness.passed))

    assert [passed for _, passed in measured] == [False, True, True]
    assert 0.6 <= measured[1][0] < 0.8


def test_a_curve_report_leaves_unknown_what_it_could_not_measure() -> None:
    # No pick: none of the curve's own measures is known (None), none made up as 0.
    image = _image(_ridge(MODE_0))
    missing = measure_curve(image, None, CurveLimits())
    unknown = (
        missing.frequencies_hz,
        missing.velocities_m_per_s,
        missing.wavelengths_m,
        missing.aliased_fraction,
        missing.beyond_reach_fraction,
        missing.wavelength_ratio,
        missing.largest_jump,
        missing.air_wave_fraction,
        missing.wavelength_trend_ratio,
    )
    assert all(value is None for value in unknown)
    # Two points: no trend to rank (three needed), not NaN; their step measured.
    two = measure_curve(
        image, _curve(np.array([10.0, 20.0]), np.array([300.0, 250.0])), CurveLimits()
    )
    assert two.wavelength_trend_ratio is None and two.largest_jump is not None
    # A flat curve, its velocities apart by float noise alone: no trend either, never one ranked
    # on the noise (which falls here with the wavelength: a trend of -1, failing).
    frequencies_hz = np.arange(10.0, 15.0)
    flat = _curve(frequencies_hz, 300.0 * (1 + 1e-15 * np.arange(5.0)))
    assert np.ptp(flat.velocities_m_per_s) > 0
    trend = next(
        one for one in measure_curve(image, flat, CurveLimits()).measures if one.name == "trend"
    )
    assert trend.value is None and trend.passed


def _curve(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> DispersionCurve:
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def test_a_box_pick_stepping_onto_a_faster_ridge_is_a_jump_however_smoothed() -> None:
    # A box over two ridges: a mode 60 % faster the brighter under 20 Hz, mode 0 above. The pick
    # steps between two columns; smoothed and resampled, the curve spreads the step over its
    # points, each step under the limit, but the jump is read on the picks as made.
    faster = (FREQUENCIES_HZ < 20)[:, None]
    image = _image(
        _ridge(1.6 * MODE_0, np.where(faster, 0.8, 0.2))
        + _ridge(MODE_0, np.where(faster, 0.2, 0.8))
    )
    picked = pick_box(
        image,
        [Box(mode=0, min_frequency_hz=8.0, max_frequency_hz=40.0)],
        resample_over_wavelength=True,
    )
    assert picked is not None
    (curve,) = picked.curves
    in_order = curve.velocities_m_per_s[np.argsort(curve.frequencies_hz)]
    limit = CurveLimits().max_jump
    assert np.max(np.abs(np.diff(in_order)) / in_order[:-1]) < limit

    jump = next(
        one for one in measure_curve(image, curve, CurveLimits()).measures if one.name == "max_jump"
    )

    assert jump.value is not None and jump.value > limit and not jump.passed


def test_a_box_pick_stepping_up_onto_a_faster_ridge_is_a_jump() -> None:
    # A box over mode 0 and a mode 60 % faster, the brighter from 20 Hz up: the pick steps up
    # between two columns, against mode 0's fall. Its picks keep the step whole.
    faster = (FREQUENCIES_HZ >= 20)[:, None]
    image = _image(
        _ridge(1.6 * MODE_0, np.where(faster, 0.8, 0.2))
        + _ridge(MODE_0, np.where(faster, 0.2, 0.8))
    )
    picked = pick_box(
        image,
        [Box(mode=0, min_frequency_hz=8.0, max_frequency_hz=45.0)],
        resample_over_wavelength=True,
    )
    assert picked is not None
    (curve,) = picked.curves

    jump = next(
        one for one in measure_curve(image, curve, CurveLimits()).measures if one.name == "max_jump"
    )

    assert jump.value is not None and jump.value > CurveLimits().max_jump and not jump.passed


def test_a_steep_branch_of_mode_0_picked_across_dark_columns_is_no_jump() -> None:
    # Mode 0 rising at low frequency at a log-log slope of 2.5 from 18 down to 14 Hz, as a ridge
    # turns (the tracker links steps up to its break slope), its columns 15.5 to 17 Hz dark: the
    # tracker bridges them, its picks beside them 32 % apart over a sixth in frequency, the
    # ridge's own fall over that span, not a jump onto another mode.
    velocities_m_per_s = np.where(
        FREQUENCIES_HZ >= 18,
        200 * (18 / FREQUENCIES_HZ) ** 0.2,
        np.where(
            FREQUENCIES_HZ >= 14,
            200 * (18 / FREQUENCIES_HZ) ** 2.5,
            200 * (18 / 14) ** 2.5 * (14 / FREQUENCIES_HZ) ** 0.2,
        ),
    )
    dark = ((FREQUENCIES_HZ >= 15.5) & (FREQUENCIES_HZ <= 17.0))[:, None]
    image = _image(_ridge(velocities_m_per_s, np.where(dark, 0.0, 0.8)))
    curve = _mode_0(image)
    assert curve.frequencies_hz.min() < 14 and curve.frequencies_hz.max() > 40

    jump = next(
        one for one in measure_curve(image, curve, CurveLimits()).measures if one.name == "max_jump"
    )

    assert jump.passed


def _jump(frequencies_hz: np.ndarray, velocities_m_per_s: np.ndarray) -> float:
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )
    image = _image(_ridge(MODE_0))
    measures = measure_curve(image, curve, CurveLimits()).measures
    value = next(one for one in measures if one.name == "max_jump").value
    assert value is not None
    return float(value)


def test_a_jump_is_a_step_or_a_slide_onto_a_faster_mode_not_a_bump_of_the_ridge() -> None:
    frequencies_hz = np.arange(8.0, 40.0, 0.5)
    mode_0 = 150 + 250 * np.exp(-frequencies_hz / 15)
    limit = CurveLimits().max_jump

    # A step onto a mode 60 % faster at 25 Hz, from one point to the next.
    assert _jump(frequencies_hz, np.where(frequencies_hz >= 25, 1.6 * mode_0, mode_0)) > limit
    # The same mode reached over 3 Hz, under 10 % a point, then held: a slide.
    slide = mode_0 * (1 + 0.6 * np.clip((frequencies_hz - 20) / 3, 0, 1))
    assert np.max(np.abs(np.diff(slide)) / slide[:-1]) < 0.1
    assert _jump(frequencies_hz, slide) > limit
    # The ridge's bump, 50 % up from 15 to 19 Hz and back down: by wavelength its two sides
    # interleave, 34 % apart, as a jump's would, but it falls back.
    bump = mode_0 * (1 + 0.5 * np.exp(-0.5 * ((frequencies_hz - 19) / 1.5) ** 2))
    by_wavelength = bump[np.argsort(bump / frequencies_hz)]
    assert np.max(np.abs(np.diff(by_wavelength)) / by_wavelength[:-1]) > limit
    assert _jump(frequencies_hz, bump) <= limit
    # A steeper curve with a gap in its picks from 8 to 16 Hz (a lasso's, around a streak): the
    # ridge's own dispersion changes the velocity 31 % across it, at a slope of 0.5, no steeper
    # than a ridge turns: no jump.
    steep = 150 + 400 * np.exp(-frequencies_hz / 8)
    gap = (frequencies_hz > 8) & (frequencies_hz < 16)
    assert np.abs(steep[frequencies_hz == 16][0] / steep[frequencies_hz == 8][0] - 1) > limit
    assert _jump(frequencies_hz[~gap], steep[~gap]) <= limit


def test_a_slide_does_not_turn_on_rounding_where_the_wavelength_is_held() -> None:
    # Two stretches where the wavelength grows (the velocity rising faster than the frequency),
    # 4 % each, held between them at one wavelength: a hair up or down by rounding, the same slide.
    frequencies_hz = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0])
    wavelengths_m = np.array([20.0, 20.4, 20.8, 20.8, 21.2, 21.6, 21.6, 21.6, 21.6])
    held = wavelengths_m.copy()
    up, down = held.copy(), held.copy()
    up[3] *= 1 + 1e-12
    down[3] *= 1 - 1e-12

    slides = [slide_of(frequencies_hz, one * frequencies_hz) for one in (held, up, down)]

    assert all(one is not None for one in slides)
    assert len({(one.rise, one.start_frequency_hz) for one in slides if one is not None}) == 1


def test_a_curves_points_past_the_images_lines_are_measured() -> None:
    # Under λmin (two spacings, 2 m) the aliasing zone, over λmax (three window lengths, 15 m)
    # beyond the window's reach: measured on the curve. A point on each, a hair past it in float32,
    # is within it.
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(6)),
    )
    curve = DispersionCurve(
        # 15.000001 m, 18 m, 8 m, 3.2 m, 1.9999998 m, 1.5 m
        frequencies_hz=np.array(
            [9.999999046325684, 15, 20, 50, 75.00000762939453, 100], dtype=np.float32
        ),
        velocities_m_per_s=np.array([150.0, 270, 160, 160, 150, 150], dtype=np.float32),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )
    frequencies_hz, velocities_m_per_s = np.arange(1.0, 101.0), np.arange(50.0, 301.0)
    image = DispersionImage(
        energies=np.full((frequencies_hz.size, velocities_m_per_s.size), 0.5),
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )

    report = measure_curve(image, curve, CurveLimits())

    measures = {one.name: one for one in report.measures}
    # Each point weighs the metres of wavelength it covers along the curve: 3, 6.5, 7.4, 3, 0.85
    # and 0.5 m, 21.25 m in all; the aliased point's 0.5 m, the one beyond the reach 6.5 m.
    assert measures["aliased_fraction"].value == pytest.approx(0.5 / 21.25, abs=ROUNDING)
    assert measures["beyond_reach_fraction"].value == pytest.approx(6.5 / 21.25, abs=ROUNDING)
    for name in ("aliased_fraction", "beyond_reach_fraction"):
        over = measures[name].over
        assert measures[name].of == "curve" and over is not None
        assert over.startswith("the curve's 6 points")
    # The aliased points judged; those beyond the reach measured only: a pick following its ridge
    # there is fine, its uncertainties growing with the wavelength.
    assert not measures["aliased_fraction"].passed
    beyond = measures["beyond_reach_fraction"]
    assert beyond.passed and beyond.threshold is None and beyond.bound is None


def test_a_curves_fractions_weigh_the_metres_of_wavelength_each_point_covers() -> None:
    # Points doubling in wavelength, 64 m down to 2 m, the two longest on the air wave: each covers
    # half the way to each neighbour, an end one as far out as in (32, 24, 12, 6, 3 and 2 m, 79 m
    # in all). The air wave holds 56 of the 79 m, over the limit, though 2 of the 6 points.
    wavelengths_m = 2.0 ** np.arange(6, 0, -1)
    velocities_m_per_s = np.array([340.0, 340.0, 250.0, 200.0, 160.0, 150.0])

    air_wave = _measured(_curve_of(wavelengths_m, velocities_m_per_s))["air_wave_fraction"]

    assert air_wave.value == pytest.approx(56 / 79, abs=ROUNDING)
    assert not air_wave.passed


def test_the_metres_between_two_runs_of_a_pick_count_for_neither() -> None:
    # A lasso's two runs on the 10 % grid, 5 to 6.655 m and 20 to 24.2 m (the long one on the air
    # wave), nothing picked between them: each run's points cover their own metres, an end beside
    # the gap as far out as in (2.2025 and 6.3 m), none of the 13.3 m gap.
    wavelengths_m = np.array([24.2, 22.0, 20.0, 6.655, 6.05, 5.5, 5.0])
    velocities_m_per_s = np.array([340.0, 340.0, 340.0, 200.0, 200.0, 200.0, 200.0])

    air_wave = _measured(_curve_of(wavelengths_m, velocities_m_per_s))["air_wave_fraction"]

    assert air_wave.value == pytest.approx(6.3 / (6.3 + 2.2025), abs=ROUNDING)


def test_a_curve_picked_every_metre_has_its_fractions_counted_by_its_points() -> None:
    # Every metre of wavelength, as picks were: each point covers 1 m, so 6 of the 18 points on the
    # air wave hold a third of the curve, as counted then.
    wavelengths_m = np.arange(20.0, 2.0, -1.0)
    velocities_m_per_s = np.where(wavelengths_m >= 15, 340.0, 320.0 * np.sqrt(wavelengths_m / 14))

    air_wave = _measured(_curve_of(wavelengths_m, velocities_m_per_s))["air_wave_fraction"]

    assert air_wave.value == pytest.approx(6 / 18, abs=ROUNDING)


# The rounding of a saved fraction, to the thousandth.
ROUNDING = 5e-4


def _curve_of(wavelengths_m: np.ndarray, velocities_m_per_s: np.ndarray) -> DispersionCurve:
    """Mode 0 at `velocities_m_per_s` and `wavelengths_m`, under ACQUISITION."""
    return DispersionCurve(
        frequencies_hz=velocities_m_per_s / wavelengths_m,
        velocities_m_per_s=velocities_m_per_s,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )


def _measured(curve: DispersionCurve) -> dict[str, Measure]:
    """`curve`'s measures by name, on a flat image from 1 to 100 Hz."""
    frequencies_hz = np.arange(1.0, 101.0)
    image = DispersionImage(
        energies=np.full((frequencies_hz.size, VELOCITIES_M_PER_S.size), 0.5),
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )
    return {one.name: one for one in measure_curve(image, curve, CurveLimits()).measures}


def test_a_curve_is_measured_only_on_an_image_of_its_kind() -> None:
    image = _image(_ridge(MODE_0))
    frequencies_hz = FREQUENCIES_HZ[10:60]
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=150 + 250 * np.exp(-frequencies_hz / 15),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
        position=ACQUISITION.mid_position_m,
    )
    assert measure_pick(image, curve).point_count == frequencies_hz.size

    for other, named in (
        (curve.replace(wave_type="love"), r"rayleigh.*love"),
        (curve.replace(velocity_type="group"), r"phase.*group"),
    ):
        with pytest.raises(ValueError, match=named):
            measure_pick(image, other)
