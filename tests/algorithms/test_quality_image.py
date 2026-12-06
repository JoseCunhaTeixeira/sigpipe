"""The measures of a dispersion image and of a mode 0 pick and its curve on synthetic images."""

import math

import numpy as np
import pytest
from scipy.signal import find_peaks

from sigpipe.algorithms.picking.dispersion.curve import shortest_picked_wavelength
from sigpipe.algorithms.picking.dispersion.tracking import pick_modes
from sigpipe.algorithms.quality.curve import CurveLimits, measure_curve, pick_of
from sigpipe.algorithms.quality.image import (
    ImageLimits,
    background,
    coherent_columns,
    competing_ridges,
    edge_peaks,
    measure_image,
    noise_floor,
)
from sigpipe.algorithms.quality.pick import half_widths, measure_pick, strong_band
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve, DispersionImage

ACQUISITION = LinearAcquisition(
    source=Coordinate(x=0.0, y=0.0, z=0.0),
    receivers=tuple(Coordinate(x=2.0 + k, y=0.0, z=0.0) for k in range(24)),
)
FS = np.arange(5.0, 60.5, 0.5)
VS = np.arange(10.0, 1_001.0, 1.0)
FLOOR = 1 / math.sqrt(24)


def _ridge(velocities: np.ndarray, height: float = 0.8) -> np.ndarray:
    centres = velocities[:, None]
    return height * np.exp(-0.5 * ((VS - centres) / (0.05 * centres)) ** 2)


def _image(fv_map: np.ndarray) -> DispersionImage:
    return DispersionImage(
        energies=FLOOR + fv_map,
        frequencies=FS,
        velocities=VS,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )


MODE_0 = 150 + 250 * np.exp(-FS / 15)


def test_a_ridge_is_coherent_where_it_rises_above_the_noise_floor() -> None:
    heights = np.where(FS < 30, 0.8, 0.05)
    image = _image(_ridge(MODE_0) * heights[:, None])

    assert noise_floor(image) == FLOOR
    coherent = coherent_columns(image, level=0.3)
    np.testing.assert_array_equal(coherent, FS < 30)


def test_peaks_on_the_grids_top_count_only_where_the_window_resolves_velocity() -> None:
    # From 40 Hz the ridge sits just past the grid's top: its energy peaks on the edge. The
    # window (23 m) tells 1000 m/s from infinity only above 1000 / 23 = 43.5 Hz.
    image = _image(_ridge(np.where(FS >= 40, 1_010.0, MODE_0)))
    coherent = coherent_columns(image, level=0.3)

    low, high = edge_peaks(image, coherent, edge_share=0.02)

    assert low == 0
    assert high == int(((FS >= 40) & (FS * 23 > 1_000)).sum())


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
    alias = _ridge(1 / (1 / MODE_0 + 1 / FS), 0.85) * (FS >= 20)[:, None]
    image = _image(np.maximum(_ridge(MODE_0), alias))
    coherent = coherent_columns(image, level=0.3)

    assert not competing_ridges(image, coherent, ratio=0.7, separation=0.15).any()
    (mode_0,) = pick_modes(image)
    kept = mode_0.kept
    assert np.allclose(
        mode_0.velocities[kept], MODE_0[np.isin(FS, mode_0.frequencies[kept])], rtol=0.02
    )


def test_a_clean_ridges_pick_scores_as_a_plane_wave() -> None:
    image = _image(_ridge(MODE_0))
    (mode_0,) = pick_modes(image)

    measures = measure_pick(image, mode_0)

    assert measures.n_points > 10
    assert measures.band_hz is not None
    assert measures.on_data is not None and measures.on_data > 0.9
    assert measures.constant_wavelength is not None and measures.constant_wavelength < 0.2
    assert measure_pick(image, None).n_points == 0
    assert measure_pick(image, None).sharpness is None


def test_the_band_where_a_pick_stands_out_on_its_data() -> None:
    # Under 30 Hz a ridge 1.6 times faster than mode 0 and brighter (0.8 against 0.5): mode 0's pick
    # lies off its columns' brightest value there, 45 % of it. From 30 Hz up it is the brightest:
    # the band to pick, the bad points under it left out though the share would allow some.
    lower = _ridge(1.6 * MODE_0) * (FS < 30)[:, None]
    image = _image(np.maximum(_ridge(MODE_0, height=0.5), lower))
    (mode_0,) = pick_modes(image)
    limits = {"min_prominence": 0.5, "min_on_data": 0.6, "min_points": 5}

    assert (measure_pick(image, mode_0).on_data or 0.0) < 0.6
    assert strong_band(image, mode_0, **limits) == (30.0, 60.0)  # pyright: ignore[reportArgumentType]
    # Under a brighter ridge throughout: no band to pick.
    over = _image(np.maximum(_ridge(MODE_0, height=0.5), _ridge(1.6 * MODE_0)))
    (under,) = pick_modes(over)
    assert strong_band(over, under, **limits) is None  # pyright: ignore[reportArgumentType]


def test_a_pick_on_the_grids_top_is_measured_on_its_last_row() -> None:
    # Under 15 Hz the pick sits on the grid's top velocity, a hair above it once rounded (a
    # column peaking on the grid's edge, as a passive line's low frequencies do): measured on the
    # grid's last row, never past its end (a settings search failed there).
    image = _image(_ridge(MODE_0))
    (mode_0,) = pick_modes(image)
    top = mode_0.replace(
        velocities=np.where(mode_0.frequencies < 15, VS[-1] + 1e-3, mode_0.velocities)
    )

    measures = measure_pick(image, top)

    assert measures.sharpness is not None and math.isfinite(measures.sharpness)
    assert measures.prominence is not None and math.isfinite(measures.prominence)
    strong_band(image, top, min_prominence=0.5, min_on_data=0.6, min_points=5)


def test_the_background_off_the_ridge_and_its_stripes() -> None:
    # A clean ridge over the noise floor; noise all over it; every other column noisier.
    clean = _image(_ridge(MODE_0))
    noisy = _image(_ridge(MODE_0) + np.random.default_rng(0).uniform(0.0, 0.3, (FS.size, VS.size)))
    striped = _image(_ridge(MODE_0) + np.where(np.arange(FS.size) % 2 == 0, 0.3, 0.0)[:, None])

    levels = background(clean, coherent_columns(clean, 0.3), separation=0.25)

    # Off the ridge a clean image holds its floor alone, over the ridge's peak.
    assert abs(float(np.nanmedian(levels)) - FLOOR / (FLOOR + 0.8)) < 0.01

    def measured(image: DispersionImage) -> dict[str, float | None]:
        return {one.name: one.value for one in measure_image(image, ImageLimits()).measures}

    quiet, loud, banded = measured(clean), measured(noisy), measured(striped)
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
        second = np.full(FS.size, 400 + 300 * generator.random())
        fv_map = _ridge(MODE_0) + _ridge(second, 0.4 + 0.4 * generator.random())
        fv_map += 0.3 * generator.random(fv_map.shape)
        fv_map[::17] = fv_map[::17].round(1)
        images.append(_image(fv_map))
    return images


def test_the_background_and_the_competing_ridges_are_each_columns_alone() -> None:
    # Column by column, as their definitions read; the image at once gives the same.
    for image in _noisy_images(6):
        coherent = coherent_columns(image, level=0.3)
        vs = np.asarray(image.velocities, dtype=float)
        shortest = shortest_picked_wavelength(image.acquisition) or 0.0
        searched = (vs[None, :] >= 30.0) & (vs[None, :] >= shortest * FS[:, None])
        above = np.where(searched, image.energies, 0.0)
        levels = np.full(FS.size, np.nan)
        competing = np.zeros(FS.size, dtype=bool)
        for row in np.flatnonzero(coherent):
            best = int(above[row].argmax())
            away = searched[row] & (np.abs(vs - vs[best]) > 0.25 * vs[best])
            if above[row][best] > 0 and away.any():
                levels[row] = np.median(image.energies[row][away]) / above[row][best]
            peaks, _ = find_peaks(image.energies[row], height=0.7 * above[row][best])
            competing[row] = any(
                searched[row][peak] and abs(vs[peak] - vs[best]) >= 0.15 * vs[best]
                for peak in peaks
            )

        np.testing.assert_array_equal(background(image, coherent, 0.25, 30.0), levels)
        np.testing.assert_array_equal(competing_ridges(image, coherent, 0.7, 0.15, 30.0), competing)


def test_the_half_widths_are_each_peaks_alone() -> None:
    # Each peak's width at half its height, walked out from it; on the grid's ends, flat
    # columns and peaks below their neighbours too.
    generator = np.random.default_rng(3)
    columns = generator.random((60, VS.size)) ** 4
    columns[:5] = 0.0
    columns[5:10] = 1.0
    peaks = generator.integers(0, VS.size, 60)
    peaks[10:13] = (0, VS.size - 1, VS.size // 2)
    expected = []
    for column, peak in zip(columns, peaks, strict=True):
        low = high = int(peak)
        while low > 0 and column[low - 1] >= column[peak] / 2:
            low -= 1
        while high < VS.size - 1 and column[high + 1] >= column[peak] / 2:
            high += 1
        expected.append(VS[high] - VS[low])

    np.testing.assert_array_equal(half_widths(columns, peaks, VS), expected)


def test_an_images_measures_say_what_they_cover() -> None:
    # Coherent below 30 Hz: under half the image's columns, from its lowest frequency, and under
    # half the usable band within the image (10 to 60 Hz of 10 to 80).
    heights = np.where(FS < 30, 0.8, 0.05)
    report = measure_image(_image(_ridge(MODE_0) * heights[:, None]), ImageLimits(), (10.0, 80.0))
    measures = {measure.name: measure for measure in report.measures}

    assert report.band == (5.0, 29.5) and report.usable == (10.0, 60.0)
    assert not measures["coherent_columns"].passed
    assert not measures["band_at_fmin"].passed and measures["band_at_fmax"].passed
    assert measures["band_share_of_usable"].value == 0.49
    assert not measures["band_share_of_usable"].passed
    assert all(measure.of == "image" and measure.over for measure in report.measures)


def test_the_usable_band_counts_within_the_images_frequencies() -> None:
    # Usable to 120 Hz, the image to 60: a ridge coherent over all of it uses all it can.
    report = measure_image(_image(_ridge(MODE_0)), ImageLimits(), usable_band=(5.0, 120.0))

    assert report.band_share == 1.0 and report.usable == (5.0, 60.0)
    # Nothing coherent: nothing else to measure.
    (only,) = measure_image(_image(0 * _ridge(MODE_0)), ImageLimits()).measures
    assert only.name == "coherent_columns" and only.value == 0 and not only.passed


def test_a_saved_curve_measures_as_the_pickers_own() -> None:
    image = _image(_ridge(MODE_0))
    (mode_0,) = pick_modes(image)
    assert mode_0.curve is not None

    own = measure_curve(image, mode_0, CurveLimits(), nearest_offset=40.0)
    saved = measure_curve(image, pick_of(mode_0.curve, image), CurveLimits(), nearest_offset=40.0)
    picked = {"sharpness", "prominence", "on_data", "constant_wavelength", "n_points"}

    # The curve's measures alike; the pick's, on the image's rows within the curve's band, on
    # the data as the picker's own.
    assert [one.name for one in own.measures] == [one.name for one in saved.measures]
    for one, other in zip(own.measures, saved.measures, strict=True):
        assert one.of == other.of == "curve" and one.over and other.over
        if one.name not in picked:
            assert one == other
    assert saved.pick.on_data == own.pick.on_data == 1.0
    assert saved.pick.band_hz is not None and saved.pick.band_hz[1] < 60


def test_the_nearest_shot_is_reported() -> None:
    image = _image(_ridge(MODE_0))
    (mode_0,) = pick_modes(image)

    near = {one.name: one for one in measure_curve(image, mode_0, CurveLimits(), 1.0).measures}

    # Reported, never judged: no limit, whatever its distance.
    assert (near["near_offset"].value, near["near_offset"].unit) == (1.0, "m")
    assert near["near_offset"].threshold is None and near["near_offset"].passed
    # The uncertainty is reported: no limit.
    assert near["uncertainty"].threshold is None and near["uncertainty"].passed
    # No pick: the pick's measures only, none of its points.
    missing = {one.name: one for one in measure_curve(image, None, CurveLimits()).measures}
    assert list(missing) == [
        "sharpness",
        "prominence",
        "on_data",
        "constant_wavelength",
        "n_points",
    ]
    assert not missing["n_points"].passed


def _jump(fs: np.ndarray, vs: np.ndarray) -> float:
    curve = DispersionCurve(
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
    )
    image = _image(_ridge(MODE_0))
    measures = measure_curve(image, pick_of(curve, image), CurveLimits()).measures
    value = next(one for one in measures if one.name == "max_jump").value
    assert value is not None
    return float(value)


def test_a_jump_is_a_step_or_a_slide_onto_a_faster_mode_not_a_bump_of_the_ridge() -> None:
    fs = np.arange(8.0, 40.0, 0.5)
    mode_0 = 150 + 250 * np.exp(-fs / 15)
    limit = CurveLimits().max_jump

    # A step onto a mode 60 % faster at 25 Hz, from one point to the next.
    assert _jump(fs, np.where(fs >= 25, 1.6 * mode_0, mode_0)) > limit
    # The same mode reached over 3 Hz, under 10 % a point, then held: a slide.
    slide = mode_0 * (1 + 0.6 * np.clip((fs - 20) / 3, 0, 1))
    assert np.max(np.abs(np.diff(slide)) / slide[:-1]) < 0.1
    assert _jump(fs, slide) > limit
    # The ridge's bump, 50 % up from 15 to 19 Hz and back down: by wavelength its two sides
    # interleave, 34 % apart, as a jump's would, but it falls back.
    bump = mode_0 * (1 + 0.5 * np.exp(-0.5 * ((fs - 19) / 1.5) ** 2))
    by_wavelength = bump[np.argsort(bump / fs)]
    assert np.max(np.abs(np.diff(by_wavelength)) / by_wavelength[:-1]) > limit
    assert _jump(fs, bump) <= limit
    # A steeper curve with a gap in its picks from 8 to 16 Hz (a lasso's, around a streak): the
    # ridge's own dispersion changes the velocity 31 % across it, at a slope of 0.5, no steeper
    # than a ridge turns: no jump.
    steep = 150 + 400 * np.exp(-fs / 8)
    gap = (fs > 8) & (fs < 16)
    assert np.abs(steep[fs == 16][0] / steep[fs == 8][0] - 1) > limit
    assert _jump(fs[~gap], steep[~gap]) <= limit


def test_a_curves_points_past_the_images_lines_are_measured() -> None:
    # Under λmin (two spacings, 2 m) the aliasing zone, over λmax (three window lengths, 15 m)
    # beyond the window's reach: measured on the curve. A point on each, a hair past it in
    # float32, is within it.
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=2.0 + k, y=0.0, z=0.0) for k in range(6)),
    )
    curve = DispersionCurve(
        # 200 m, 15.0000004 m, 12 m, 3.2 m, 1.9999998 m, 1.5 m
        frequencies=np.array(
            [1.0, 6.666666507720947, 10, 50, 75.00000762939453, 100], dtype=np.float32
        ),
        velocities=np.array([200.0, 100, 120, 160, 150, 150], dtype=np.float32),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=acquisition,
    )
    fs, vs = np.arange(1.0, 101.0), np.arange(50.0, 301.0)
    image = DispersionImage(
        energies=np.full((fs.size, vs.size), 0.5),
        frequencies=fs,
        velocities=vs,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
    )

    report = measure_curve(image, pick_of(curve, image), CurveLimits())

    measures = {one.name: one for one in report.measures}
    for name in ("aliased_points", "beyond_reach_points"):
        assert measures[name].value == 0.167 and not measures[name].passed
        assert measures[name].of == "curve" and measures[name].over.startswith(
            "the curve's 6 points"
        )


def test_a_curve_is_measured_only_on_an_image_of_its_kind() -> None:
    image = _image(_ridge(MODE_0))
    fs = FS[10:60]
    curve = DispersionCurve(
        frequencies=fs,
        velocities=150 + 250 * np.exp(-fs / 15),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=ACQUISITION,
    )
    assert pick_of(curve, image).curve is not None

    for other, named in (
        (curve.replace(wave_type="love"), r"rayleigh.*love"),
        (curve.replace(velocity_type="group"), r"phase.*group"),
    ):
        with pytest.raises(ValueError, match=named):
            pick_of(other, image)
