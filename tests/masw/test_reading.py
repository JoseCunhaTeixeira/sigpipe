"""The workflow's reading of an image without the truth (sigpipe.masw.reading): the slowest ridge
followed from its low-frequency lobe up, clean when continuous, rising into the lobe and free of
big jumps; and the line's window length, the one clean at the most xmids."""

import numpy as np

from sigpipe.masw.images import WindowImage
from sigpipe.masw.quality.signal import snr_reach
from sigpipe.masw.reading import (
    RidgeReading,
    choose_line_length,
    farthest_shot,
    nearest_shot,
    read_ridge,
)

FS = np.linspace(8.0, 60.0, 53)
VS = np.linspace(80.0, 800.0, 721)
M0 = 180.0 + 2400.0 / FS  # m/s: rising into its lobe at the low frequencies
TRACES = 16  # a noise floor of 0.5


def image(*ridges: tuple[np.ndarray, float, np.ndarray | None]) -> WindowImage:
    """An image of `ridges` (velocities by frequency, height, the frequencies held: None, all),
    6 m/s wide, over a level of 0.05."""
    values = np.full((FS.size, VS.size), 0.05)
    for velocity, height, where in ridges:
        held = np.ones(FS.size, bool) if where is None else where
        bump = height * np.exp(-(((VS[None, :] - velocity[:, None]) / 6.0) ** 2))
        values = np.where(held[:, None], np.maximum(values, bump), values)
    return WindowImage(FS, VS, values, TRACES)


def test_a_continuous_ridge_rising_into_its_lobe_is_clean() -> None:
    reading = read_ridge(image((M0, 0.8, None)))
    assert reading.clean and reading.rises and reading.jumps == 0 and reading.covered == 1.0
    np.testing.assert_allclose(reading.vs, M0, atol=1.0)


def test_a_ridge_that_leaps_onto_a_brighter_blob_and_back_is_not_clean() -> None:
    gap = (FS > 30.0) & (FS < 36.0)
    reading = read_ridge(image((M0, 0.8, ~gap), (M0 * 1.6, 0.9, gap)))
    assert reading.jumps >= 1 and not reading.clean


def test_a_small_smooth_bump_stays_clean() -> None:
    bump = 1 + 0.05 * np.exp(-(((FS - 35.0) / 4.0) ** 2))
    assert read_ridge(image((M0 * bump, 0.8, None))).clean


def test_the_slowest_ridge_is_read_not_the_brightest() -> None:
    reading = read_ridge(image((M0, 0.6, None), (M0 * 1.7, 0.95, None)))
    np.testing.assert_allclose(reading.vs, M0, atol=1.0)


def test_an_image_without_energy_reads_no_ridge() -> None:
    quiet = read_ridge(image((M0, 0.3, None)))  # under the floor
    assert not quiet.clean and quiet.covered == 0.0 and np.isnan(quiet.vs).all()
    nothing = read_ridge(None)
    assert not nothing.clean and nothing.covered == 0.0


def _reading(velocity: np.ndarray, clean: bool) -> RidgeReading:
    return RidgeReading(FS, velocity, 1.0, 0, True, clean)


def test_the_length_clean_at_most_xmids_is_chosen() -> None:
    readings = {
        5: [_reading(M0, True), _reading(M0, True), _reading(M0, False)],
        9: [_reading(M0, True), _reading(M0, True), _reading(M0, True)],
        13: [_reading(M0, False), _reading(M0, True), _reading(M0, True)],
    }
    assert choose_line_length(readings) == 9


def test_a_tie_goes_to_the_most_consistent_length() -> None:
    readings = {
        5: [_reading(M0, True), _reading(M0 * 1.3, True)],
        9: [_reading(M0, True), _reading(M0 * 1.02, True)],
        13: [_reading(M0, True), _reading(M0 * 1.02, True)],
    }
    assert choose_line_length(readings) == 9  # as consistent as 13, and shorter


# The shot range per xmid.


def test_the_nearest_shot_is_half_the_longest_wavelength_read() -> None:
    reading = RidgeReading(
        np.array([10.0, 20.0, 40.0]), np.array([400.0, 300.0, 250.0]), 1.0, 0, True, True
    )
    assert nearest_shot(reading) == 20.0  # 400 m/s at 10 Hz: 40 m


def test_without_a_ridge_no_nearest_shot_is_asked() -> None:
    assert nearest_shot(RidgeReading(FS, np.full(FS.size, np.nan), 0.0, 0, False, False)) is None
    assert nearest_shot(read_ridge(None)) is None


def test_the_farthest_shot_is_where_the_signal_falls_under_the_threshold() -> None:
    # Two records' traces, their SNR falling from 20 dB at the shot by 0.4 dB a metre: under
    # 2 dB past 45 m.
    offsets = np.arange(1.0, 100.0, 1.0)
    measured = [(offsets, 20.0 - 0.4 * offsets), (offsets + 0.5, 20.0 - 0.4 * (offsets + 0.5))]
    reach = farthest_shot(measured, 2.0, 5.0)
    assert reach == snr_reach(measured, 2.0, 5.0)
    assert reach is not None and 40.0 <= reach <= 50.0
