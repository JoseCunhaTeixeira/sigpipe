"""The bundled Silex models, and the range each takes, read without keras."""

import numpy as np
import pytest

from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    CARD_FILE,
    bundled_silex_model_dir,
    list_bundled_silex_models,
    range_gaps,
    resampled_velocities,
)
from sigpipe.objects.acquisition.acquisition import UNKNOWN_ACQUISITION
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.silex import SilexCard

GRAND_EST = "grand_est_15-50hz_193-415mps"


def _curve(f_start: float, f_end: float, v_high: float, v_low: float) -> DispersionCurve:
    frequencies_hz = np.linspace(f_start, f_end, 30)
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=np.linspace(v_high, v_low, 30),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=UNKNOWN_ACQUISITION,
    )


def _card() -> SilexCard:
    return SilexCard.load(bundled_silex_model_dir(GRAND_EST) / CARD_FILE)


def test_each_bundled_model_is_named_by_its_card() -> None:
    names = list_bundled_silex_models()

    assert GRAND_EST in names
    for name in names:
        assert SilexCard.load(bundled_silex_model_dir(name) / CARD_FILE).name == name
    with pytest.raises(ValueError, match="Unknown bundled Silex model 'nowhere'"):
        bundled_silex_model_dir("nowhere")


def test_a_curve_is_checked_against_the_trained_range() -> None:
    card = _card()

    covered = resampled_velocities(card, _curve(14.0, 48.0, 400.0, 220.0))

    assert covered.shape == card.frequencies_hz.shape
    # 20% of the 35 Hz band on each end: a curve must reach 43 Hz. Each refusal names the band
    # and the velocities the model was trained on.
    with pytest.raises(
        ValueError,
        match=r"frequency range \[14, 40\] Hz does not cover Silex model "
        rf"{GRAND_EST}'s trained range \[15, 50\] Hz",
    ):
        resampled_velocities(card, _curve(14.0, 40.0, 400.0, 220.0))
    with pytest.raises(ValueError, match=r"velocity range .* trained range \[193, 415\] m/s"):
        resampled_velocities(card, _curve(14.0, 48.0, 900.0, 600.0))


def test_the_gaps_say_how_a_curve_falls_outside() -> None:
    card = _card()

    assert card.band_needed == (22.0, 43.0)
    assert range_gaps(card, _curve(14.0, 48.0, 400.0, 220.0)) == ()
    assert range_gaps(card, _curve(25.0, 37.0, 400.0, 220.0)) == ("starts_late", "ends_early")
    assert range_gaps(card, _curve(14.0, 48.0, 300.0, 120.0)) == ("too_slow",)
    assert range_gaps(card, _curve(14.0, 48.0, 700.0, 300.0)) == ("too_fast",)
