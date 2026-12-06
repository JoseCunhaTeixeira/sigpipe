"""A window's stage done again: nothing older of it left in place, kept aside in its replaced/
folder, and the other windows' and stages' history kept."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from sigpipe.dataio.run.history import (
    ATTEMPTS_FOLDER,
    CHANGES_FILE,
    REPLACED_FOLDER,
    Change,
    forget,
    read_changes,
    record_change,
    set_aside,
)
from sigpipe.runs.stopping import commit, staging


def _run(tmp_path: Path) -> Path:
    """A run whose window xmid_5.00 was picked, inverted twice (the first attempt archived) and
    given a soil column; and a neighbour, xmid_6.50, inverted."""
    run = tmp_path / "run"
    for unit in ("xmid_5.00", "xmid_6.50"):
        window = run / unit
        window.mkdir(parents=True)
        (window / "DispersionImage_0000.hdf5").write_text("image", encoding="utf-8")
        (window / "DispersionCurves_0000.json").write_text("picks", encoding="utf-8")
        (window / "DispersionCurves_Report_0000.json").write_text("{}", encoding="utf-8")
        (window / "SeismicInversion_Samples_0000.npz").write_text("models", encoding="utf-8")
        (window / "SeismicInversion_Model_0000_best.json").write_text("best", encoding="utf-8")
    window = run / "xmid_5.00"
    (window / "PetroInversion_Model_0000.json").write_text("soil", encoding="utf-8")
    archive = window / ATTEMPTS_FOLDER / "1_inversion"
    archive.mkdir(parents=True)
    (archive / "SeismicInversion_Samples_0000.npz").write_text("first models", encoding="utf-8")
    (run / "SeismicInversion_VelocitySection_0000.png").write_text("section", encoding="utf-8")
    (run / "seismic_inversion_config.json").write_text("{}", encoding="utf-8")
    return run


def _replaced(window: Path) -> Path:
    """The one folder `forget` set the window's replaced files aside in."""
    (folder,) = (window / REPLACED_FOLDER).iterdir()
    return folder


def test_an_inversion_done_again_forgets_the_windows_earlier_ones(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"

    # The inversion alone: the petrophysical inversion reads the picks, not the models.
    assert forget(run, "xmid_5.00", "inversion", results=False) == ("inversion",)

    # Its archived attempt forgotten; its picks, soil column and its neighbour's untouched.
    assert not (window / ATTEMPTS_FOLDER).exists()
    assert (window / "PetroInversion_Model_0000.json").exists()
    assert (window / "SeismicInversion_Samples_0000.npz").exists()
    assert (run / "SeismicInversion_VelocitySection_0000.png").exists()
    # Kept all the same: the archive set aside.
    archived = _replaced(window) / ATTEMPTS_FOLDER / "1_inversion"
    assert (archived / "SeismicInversion_Samples_0000.npz").read_text(
        encoding="utf-8"
    ) == "first models"


def test_picks_changed_by_hand_erase_what_was_made_of_the_old_ones(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"

    # The picks just saved kept; the picking's other results, and every later stage's.
    forgotten = forget(run, "xmid_5.00", "picking", keep=("DispersionCurves_0000.json",))

    assert forgotten == ("picking", "inversion", "petro_inversion")
    assert (window / "DispersionCurves_0000.json").exists()
    assert (window / "DispersionImage_0000.hdf5").exists()
    left = {path.name for path in window.iterdir()}
    assert left == {"DispersionImage_0000.hdf5", "DispersionCurves_0000.json", REPLACED_FOLDER}
    # What was made of the old picks, set aside.
    assert {path.name for path in _replaced(window).iterdir()} == {
        ATTEMPTS_FOLDER,
        "DispersionCurves_Report_0000.json",
        "SeismicInversion_Samples_0000.npz",
        "SeismicInversion_Model_0000_best.json",
        "PetroInversion_Model_0000.json",
    }
    # The line's files left to whoever saves the line again (sigpipe.runs.line: its products
    # record what they were made of); the run's configuration kept.
    assert (run / "SeismicInversion_VelocitySection_0000.png").exists()
    assert (run / "seismic_inversion_config.json").exists()
    assert (run / "xmid_6.50" / "SeismicInversion_Samples_0000.npz").exists()


def test_new_results_replace_every_old_file_of_their_kind(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    output = staging(window)
    (output / "SeismicInversion_Samples_0000.npz").write_text("new models", encoding="utf-8")

    commit(window, replacing=("SeismicInversion_*",))

    # The old best model, which the new run did not write, gone with the rest.
    assert (window / "SeismicInversion_Samples_0000.npz").read_text(
        encoding="utf-8"
    ) == "new models"
    assert not (window / "SeismicInversion_Model_0000_best.json").exists()
    assert (window / "DispersionCurves_0000.json").exists()


def test_a_change_sets_aside_what_it_replaces(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"

    # A curve picked again: the curves file copied aside (it holds every mode), still in place.
    curves = set_aside(window, "picking", copy=True)
    assert curves is not None and curves.startswith(f"{REPLACED_FOLDER}/")
    assert curves.endswith("_picking")
    assert (window / curves / "DispersionCurves_0000.json").read_text(encoding="utf-8") == "picks"
    assert (window / curves / "DispersionCurves_Report_0000.json").exists()
    assert (window / "DispersionCurves_0000.json").exists()
    # A window inverted again: its models moved aside, the archived attempts left to forget.
    models = set_aside(window, "inversion")
    assert models is not None and models.endswith("_inversion")
    assert {path.name for path in (window / models).iterdir()} == {
        "SeismicInversion_Samples_0000.npz",
        "SeismicInversion_Model_0000_best.json",
    }
    assert not any(window.glob("SeismicInversion_*"))
    assert (window / ATTEMPTS_FOLDER / "1_inversion").is_dir()
    # Nothing to set aside: none.
    assert set_aside(window, "inversion") is None


def test_each_windows_changes_are_its_own_record(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    lasso = Change(
        at=datetime(2026, 10, 24, 12, 4, tzinfo=UTC),
        stage="picking",
        how="lasso",
        mode=0,
        inputs={"polygon": [[5.0, 300.0], [30.0, 300.0], [30.0, 200.0]]},
        result={"n_points": 12, "band_hz": [5.0, 30.0]},
        aside="replaced/x_picking",
        later=("inversion",),
    )
    inverted = Change(
        at=datetime(2026, 10, 24, 12, 9, tzinfo=UTC), stage="inversion", how="inversion"
    )
    record_change(window, lasso)
    record_change(window, inverted)
    with (window / CHANGES_FILE).open("a", encoding="utf-8") as file:
        file.write('{"at": "2026-10-24T12:10')  # the last line, while written

    assert read_changes(window) == (lasso, inverted)
    assert read_changes(run / "xmid_6.50") == ()
    assert read_changes(window)[0].actor == "user"


def test_a_changes_mode_is_a_number() -> None:
    at = datetime(2026, 10, 24, 12, 4, tzinfo=UTC)
    assert Change(at=at, stage="picking", how="lasso", mode=1).mode == 1
    for refused in ("M0", -1):
        with pytest.raises(ValidationError):
            Change(at=at, stage="picking", how="lasso", mode=refused)  # pyright: ignore[reportArgumentType]


def test_new_results_can_set_aside_the_old_ones(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    output = staging(window)
    (output / "SeismicInversion_Samples_0000.npz").write_text("new models", encoding="utf-8")

    kept = commit(window, replacing=("SeismicInversion_*",), aside="inversion")

    assert (window / "SeismicInversion_Samples_0000.npz").read_text(
        encoding="utf-8"
    ) == "new models"
    assert not (window / "SeismicInversion_Model_0000_best.json").exists()
    # The old models, kept where the history says.
    assert kept is not None and kept.endswith("_inversion")
    assert (window / kept / "SeismicInversion_Samples_0000.npz").read_text(
        encoding="utf-8"
    ) == "models"
    assert (window / kept / "SeismicInversion_Model_0000_best.json").exists()
    # Nothing to commit: nothing set aside.
    assert commit(window, aside="inversion") is None
