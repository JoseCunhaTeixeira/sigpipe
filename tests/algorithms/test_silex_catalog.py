"""The bundled Silex models, and the range each takes, read without keras."""

import json
from pathlib import Path

import numpy as np
import pytest

from sigpipe.algorithms.inversion.petro.silex_catalog import (
    bundled_silex_model_dir,
    list_bundled_silex_models,
    load_silex_card,
    range_gaps,
    resampled_velocities,
)
from sigpipe.objects.acquisition import UNKNOWN_ACQUISITION
from sigpipe.objects.dispersion import DispersionCurve
from sigpipe.objects.rock_physics import RockPhysics

GRAND_EST = "grand_est_15-50hz_193-415mps"


def _curve(f_start: float, f_end: float, v_high: float, v_low: float) -> DispersionCurve:
    fs = np.linspace(f_start, f_end, 30)
    return DispersionCurve(
        frequencies=fs,
        velocities=np.linspace(v_high, v_low, 30),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=UNKNOWN_ACQUISITION,
    )


def test_a_model_says_what_it_was_trained_on() -> None:
    assert GRAND_EST in list_bundled_silex_models()

    card = load_silex_card(bundled_silex_model_dir(GRAND_EST))

    assert (card.name, card.min_freq, card.max_freq) == (GRAND_EST, 15.0, 50.0)
    assert card.min_vel == pytest.approx(192.854) and card.max_vel == pytest.approx(414.835)
    assert card.soils == ("clay", "loam", "silt", "sand")
    assert (card.max_layers, card.max_depth, card.water_table) == (4, 20.0, (0.5, 10.0))
    # The substratum under every soil column it was trained on, its half-space not drawn.
    assert card.substratum.thicknesses.tolist() == [5.0, 0.0]
    assert card.substratum.shear_velocities.tolist() == [1_000, 2_000]
    assert card.frac == 0.3


def test_a_card_holds_how_its_training_curves_were_computed(tmp_path: Path) -> None:
    # silex_params.json's names and units (the grains' moduli in GPa, the effective pressure by
    # its number), as sigpipe's rock physics takes them.
    params = json.loads(
        (bundled_silex_model_dir(GRAND_EST) / "silex_params.json").read_text(encoding="utf-8")
    )
    generation = params["generation_config"]
    generation |= {"dz": 0.05, "min_dz": 0.0005}
    generation["rock_physics"] |= {"mu_clay": 7.5, "k_sand": 36.0, "pressure_model": 2}
    (tmp_path / "silex_params.json").write_text(json.dumps(params), encoding="utf-8")

    bundled = load_silex_card(bundled_silex_model_dir(GRAND_EST))
    card = load_silex_card(tmp_path)

    # The bundled model's constants are sigpipe's.
    assert (bundled.dz, bundled.min_dz, bundled.rock_physics) == (0.1, 0.001, RockPhysics())
    assert (card.dz, card.min_dz) == (0.05, 0.0005)
    assert card.rock_physics == RockPhysics(
        clay_shear_modulus=7.5e9, sand_bulk_modulus=36e9, effective_pressure="overburden"
    )


def test_a_curve_is_checked_against_the_trained_range() -> None:
    card = load_silex_card(bundled_silex_model_dir(GRAND_EST))

    covered = resampled_velocities(card, _curve(14.0, 48.0, 400.0, 220.0))

    assert covered.shape == (card.n_freqs,)
    # 20% of the 35 Hz band on each end: a curve must reach 43 Hz.
    with pytest.raises(ValueError, match=r"frequency range \[14, 40\] Hz does not cover"):
        resampled_velocities(card, _curve(14.0, 40.0, 400.0, 220.0))
    with pytest.raises(ValueError, match="velocity range"):
        resampled_velocities(card, _curve(14.0, 48.0, 900.0, 600.0))
    with pytest.raises(ValueError, match="Unknown bundled Silex model 'nowhere'"):
        bundled_silex_model_dir("nowhere")


def test_the_gaps_say_how_a_curve_falls_outside() -> None:
    card = load_silex_card(bundled_silex_model_dir(GRAND_EST))

    assert card.band_needed == (22.0, 43.0)
    assert range_gaps(card, _curve(14.0, 48.0, 400.0, 220.0)) == ()
    assert range_gaps(card, _curve(25.0, 37.0, 400.0, 220.0)) == ("starts_late", "ends_early")
    assert range_gaps(card, _curve(14.0, 48.0, 300.0, 120.0)) == ("too_slow",)
    assert range_gaps(card, _curve(14.0, 48.0, 700.0, 300.0)) == ("too_fast",)
