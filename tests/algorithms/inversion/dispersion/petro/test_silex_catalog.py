"""The bundled Silex models, copied from silex's, the range each takes, and a site's own model
checked (a folder of its network, card and vocabulary), read without keras."""

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import sigpipe
from sigpipe import silex as silex_command
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    BUNDLED_FROM_SILEX,
    BUNDLED_MODELS_VARIABLE,
    CARD_FILE,
    NETWORK_FILE,
    VOCABULARY_FILE,
    bundle_silex_models,
    bundled_models_root,
    bundled_silex_model_folder,
    check_silex_model,
    list_bundled_silex_models,
    range_gaps,
    range_gaps_text,
    resampled_velocities,
)
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.inversion.silex import SilexCard

GRAND_EST = "grand_est_15-50hz_193-415mps"


def _silex(folder: Path) -> Path:
    """A silex checkout in `folder`: the Grand Est model in its models, its card named as its
    folder is there."""
    model = folder / "models" / BUNDLED_FROM_SILEX[GRAND_EST]
    shutil.copytree(bundled_silex_model_folder(GRAND_EST), model)
    card = json.loads((model / CARD_FILE).read_text())
    (model / CARD_FILE).write_text(json.dumps({**card, "name": model.name}))
    return folder


def test_the_bundled_models_are_copied_from_silex_under_their_bundled_names(
    tmp_path: Path,
) -> None:
    silex = _silex(tmp_path / "silex")
    source = silex / "models" / "[202407170928]"

    assert bundle_silex_models(silex, tmp_path / "bundled") == (GRAND_EST,)

    folder = tmp_path / "bundled" / GRAND_EST
    assert check_silex_model(folder).name == GRAND_EST
    for file in (NETWORK_FILE, VOCABULARY_FILE):
        assert (folder / file).read_bytes() == (source / file).read_bytes()
    card = SilexCard.load(source / CARD_FILE)
    assert SilexCard.load(folder / CARD_FILE) == card.replace(name=GRAND_EST)
    # Copied again over what is there, whole.
    assert bundle_silex_models(silex, tmp_path / "bundled") == (GRAND_EST,)
    assert sorted(path.name for path in (tmp_path / "bundled").iterdir()) == [GRAND_EST]


def test_a_silex_folder_without_the_model_is_refused_naming_where_it_looked(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=re.escape(str(tmp_path / "models" / "[202407170928]"))):
        bundle_silex_models(tmp_path, tmp_path / "bundled")
    assert not (tmp_path / "bundled").exists()


def test_the_bundled_models_are_kept_outside_the_package_where_the_variable_names_else_in_the_users_share_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outside the package: a copy of sigpipe installed again (a venv synced) keeps finding them.
    monkeypatch.delenv(BUNDLED_MODELS_VARIABLE, raising=False)
    assert bundled_models_root() == Path.home() / ".local" / "share" / "sigpipe" / "silex"
    assert not bundled_models_root().is_relative_to(Path(sigpipe.__file__).parent)
    monkeypatch.setenv(BUNDLED_MODELS_VARIABLE, str(tmp_path))
    assert bundled_models_root() == tmp_path


def test_a_bundled_model_not_copied_in_says_how_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BUNDLED_MODELS_VARIABLE, str(tmp_path))

    assert list_bundled_silex_models() == []
    with pytest.raises(ValueError, match=r"python -m sigpipe\.silex bundle"):
        bundled_silex_model_folder(GRAND_EST)


def test_the_command_bundles_the_models_and_says_which(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    silex = _silex(tmp_path / "silex")
    monkeypatch.setenv(BUNDLED_MODELS_VARIABLE, str(tmp_path / "bundled"))

    assert silex_command.main(["bundle", str(silex)]) == 0
    said = capsys.readouterr().out
    assert GRAND_EST in said and str(tmp_path / "bundled") in said
    assert (tmp_path / "bundled" / GRAND_EST / NETWORK_FILE).is_file()
    # Where silex's folder holds no model: why, on the standard error.
    assert silex_command.main(["bundle", str(tmp_path / "nowhere")]) == 1
    assert "[202407170928]" in capsys.readouterr().err


def _curve(f_start: float, f_end: float, v_high: float, v_low: float) -> DispersionCurve:
    frequencies_hz = np.linspace(f_start, f_end, 30)
    return DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=np.linspace(v_high, v_low, 30),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )


def _card() -> SilexCard:
    return SilexCard.load(bundled_silex_model_folder(GRAND_EST) / CARD_FILE)


def test_each_bundled_model_is_named_by_its_card() -> None:
    # Each model sigpipe bundles is there (one not copied in: how to get it), each one there named
    # by its card.
    for name in (*BUNDLED_FROM_SILEX, *list_bundled_silex_models()):
        assert SilexCard.load(bundled_silex_model_folder(name) / CARD_FILE).name == name
    with pytest.raises(ValueError, match="Unknown bundled Silex model 'nowhere'"):
        bundled_silex_model_folder("nowhere")


def test_a_curve_is_checked_against_the_trained_range() -> None:
    card = _card()

    covered = resampled_velocities(card, _curve(14.0, 48.0, 400.0, 220.0))

    assert covered.shape == card.frequencies_hz.shape
    # 20% of the 35 Hz band on each end: a curve must reach 43 Hz. Each refusal says how the
    # curve falls outside the model's range, in words with the range's ends (range_gaps_text).
    with pytest.raises(
        ValueError, match=rf"^Outside Silex model {GRAND_EST}'s range: ending below 43 Hz\.$"
    ):
        resampled_velocities(card, _curve(14.0, 40.0, 400.0, 220.0))
    with pytest.raises(
        ValueError, match=rf"^Outside Silex model {GRAND_EST}'s range: faster than 459 m/s\.$"
    ):
        resampled_velocities(card, _curve(14.0, 48.0, 900.0, 600.0))
    assert range_gaps_text(card, ("starts_late", "ends_early")) == (
        "starting above 22 Hz and ending below 43 Hz"
    )
    assert range_gaps_text(card, ("too_slow",)) == "slower than 148 m/s"


def test_the_gaps_say_how_a_curve_falls_outside() -> None:
    card = _card()

    assert card.band_needed_hz == (22.0, 43.0)
    assert range_gaps(card, _curve(14.0, 48.0, 400.0, 220.0)) == ()
    assert range_gaps(card, _curve(25.0, 37.0, 400.0, 220.0)) == ("starts_late", "ends_early")
    assert range_gaps(card, _curve(14.0, 48.0, 300.0, 120.0)) == ("too_slow",)
    assert range_gaps(card, _curve(14.0, 48.0, 700.0, 300.0)) == ("too_fast",)


def _rewritten(file: Path, change: dict[str, object]) -> None:
    file.write_text(json.dumps({**json.loads(file.read_text()), **change}))


def test_a_models_folder_is_checked_and_its_card_given() -> None:
    folder = bundled_silex_model_folder(GRAND_EST)

    assert check_silex_model(folder) == SilexCard.load(folder / CARD_FILE)


def test_a_model_without_its_network_is_refused_saying_so(site_model: Path) -> None:
    (site_model / NETWORK_FILE).unlink()

    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        check_silex_model(site_model)


def test_a_network_that_is_no_keras_archive_is_refused(site_model: Path) -> None:
    (site_model / NETWORK_FILE).write_bytes(b"not an archive")

    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is not a Keras archive"):
        check_silex_model(site_model)


def test_a_card_that_does_not_read_is_refused_naming_what_is_wrong(site_model: Path) -> None:
    card = json.loads((site_model / CARD_FILE).read_text())
    del card["generation"]["soils"]
    (site_model / CARD_FILE).write_text(json.dumps(card))

    with pytest.raises(ValueError, match=rf"{CARD_FILE} does not read: .*generation\.soils"):
        check_silex_model(site_model)
    (site_model / CARD_FILE).write_text("{not json")
    with pytest.raises(ValueError, match=rf"{CARD_FILE} does not read"):
        check_silex_model(site_model)


def test_each_thing_wrong_in_a_card_is_a_line_of_its_own(site_model: Path) -> None:
    card = json.loads((site_model / CARD_FILE).read_text())
    del card["generation"]["soils"], card["generation"]["substratum"]
    (site_model / CARD_FILE).write_text(json.dumps(card))

    with pytest.raises(ValueError) as refused:
        check_silex_model(site_model)

    assert str(refused.value).splitlines() == [
        f"{CARD_FILE} does not read: generation.soils: required.",
        f"{CARD_FILE} does not read: generation.substratum: required.",
    ]


def test_a_vocabulary_that_does_not_read_is_refused(site_model: Path) -> None:
    _rewritten(site_model / VOCABULARY_FILE, {"words": ["[PAD]", "[PAD]"]})

    with pytest.raises(ValueError, match=rf"{VOCABULARY_FILE} does not read: .*Written twice"):
        check_silex_model(site_model)


def test_every_problem_of_a_model_is_said_a_sentence_each(site_model: Path) -> None:
    (site_model / NETWORK_FILE).unlink()
    (site_model / VOCABULARY_FILE).write_text("[]")

    with pytest.raises(ValueError) as refused:
        check_silex_model(site_model)

    sentences = str(refused.value).splitlines()
    assert len(sentences) == 2 and all(one.endswith(".") for one in sentences)
    assert NETWORK_FILE in sentences[0] and VOCABULARY_FILE in sentences[1]


def test_a_card_and_a_vocabulary_of_different_models_are_refused(site_model: Path) -> None:
    vocabulary = json.loads((site_model / VOCABULARY_FILE).read_text())
    words = [word for word in vocabulary["words"] if word != "silt"]
    forbidden = [[i for i in step if i < len(words)] for step in vocabulary["forbidden_indices"]]
    _rewritten(site_model / VOCABULARY_FILE, {"words": words, "forbidden_indices": forbidden})

    with pytest.raises(ValueError, match="no word for the card's soil silt"):
        check_silex_model(site_model)


def test_a_card_named_as_no_folder_is_refused(site_model: Path) -> None:
    _rewritten(site_model / CARD_FILE, {"name": "../elsewhere"})

    with pytest.raises(ValueError, match=re.escape("name '../elsewhere' is no folder's name")):
        check_silex_model(site_model)


def test_a_path_that_is_no_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a folder"):
        check_silex_model(tmp_path / "nowhere")
