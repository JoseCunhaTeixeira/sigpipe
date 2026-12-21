"""A stage's results set aside before new ones replace them (sigpipe.applications.profile.folder):
moved, or copied, into the window's replaced/<time>_<stage>/, nothing else touched; a unit's
failure written in its folder's error log."""

from pathlib import Path

import pytest
from synthetic import profile_processing, run_synthetic_profile

from sigpipe.applications.profile.folder import (
    ERROR_LOG_FILE,
    REPLACED_FOLDER,
    STAGE_FILES,
    WINDOW_FILE,
    XMID_MARGIN_M,
    find_run,
    set_aside,
    window_folder,
    window_folders,
    write_error_log,
    xmid_of,
)
from sigpipe.running.stopping import STAGING, commit, staging

# A folder the set-aside leaves alone, whatever it holds.
LEFT_ALONE = "left_alone"


def _run(tmp_path: Path) -> Path:
    """A run whose window xmid_5.00 was picked, inverted and given a soil column, a folder of
    its own beside them."""
    run = tmp_path / "run"
    window = run / "xmid_5.00"
    window.mkdir(parents=True)
    (window / "DispersionImage_0000.hdf5").write_text("image", encoding="utf-8")
    (window / "DispersionCurves_0000.json").write_text("picks", encoding="utf-8")
    (window / "DispersionCurves_Report_0000.json").write_text("{}", encoding="utf-8")
    (window / "SeismicInversion_Result_0000.hdf5").write_text("models", encoding="utf-8")
    (window / "SeismicInversion_Chains_0000.json").write_text("best", encoding="utf-8")
    (window / "PetroInversion_Model_0000.json").write_text("soil", encoding="utf-8")
    archive = window / LEFT_ALONE / "1_inversion"
    archive.mkdir(parents=True)
    (archive / "SeismicInversion_Result_0000.hdf5").write_text("first models", encoding="utf-8")
    return run


def test_a_stages_results_are_set_aside_moved_or_copied(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"

    # A curve picked again: the curves file copied aside (it holds every mode), still in place.
    curves = set_aside(window, "picking", copy=True)
    assert curves is not None and curves.startswith(f"{REPLACED_FOLDER}/")
    assert curves.endswith("_picking")
    assert (window / curves / "DispersionCurves_0000.json").read_text(encoding="utf-8") == "picks"
    assert (window / curves / "DispersionCurves_Report_0000.json").exists()
    assert (window / "DispersionCurves_0000.json").exists()
    # A window inverted again: its models moved aside, the folders beside it left alone.
    models = set_aside(window, "inversion")
    assert models is not None and models.endswith("_inversion")
    assert {path.name for path in (window / models).iterdir()} == {
        "SeismicInversion_Result_0000.hdf5",
        "SeismicInversion_Chains_0000.json",
    }
    assert not any(window.glob("SeismicInversion_*"))
    assert (window / LEFT_ALONE / "1_inversion").is_dir()
    # Nothing to set aside: none.
    assert set_aside(window, "inversion") is None


def test_new_results_set_the_old_ones_aside(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    output = staging(window)
    (output / "SeismicInversion_Result_0000.hdf5").write_text("new models", encoding="utf-8")

    kept = set_aside(window, "inversion")
    commit(window, replacing=STAGE_FILES["inversion"])

    assert (window / "SeismicInversion_Result_0000.hdf5").read_text(
        encoding="utf-8"
    ) == "new models"
    assert not (window / "SeismicInversion_Chains_0000.json").exists()
    # The old models, kept where set_aside says.
    assert kept is not None and kept.endswith("_inversion")
    assert (window / kept / "SeismicInversion_Result_0000.hdf5").read_text(
        encoding="utf-8"
    ) == "models"
    assert (window / kept / "SeismicInversion_Chains_0000.json").exists()


def test_a_windows_folder_says_its_xmid_within_the_xmid_margin() -> None:
    # To the centimetre: an xmid read back from its folder is the window's within half of it, the
    # margin two xmids are told apart by.
    for xmid_m in (0.0, 0.004_999, 5.0, 12.345, 0.1 + 0.2, -3.125, 1_234.567_8):
        assert abs(xmid_of(window_folder(xmid_m)) - xmid_m) <= XMID_MARGIN_M
    assert pytest.approx(0.005) == XMID_MARGIN_M


def test_a_failure_is_said_as_an_outcome_says_it_its_traceback_in_its_folders_error_log(
    tmp_path: Path,
) -> None:
    def write_run() -> None:
        raise OSError("No space left on device")

    with pytest.raises(OSError) as raised:
        write_run()

    said = write_error_log(raised.value, tmp_path)

    assert said == "OSError: No space left on device"
    log = (tmp_path / ERROR_LOG_FILE).read_text(encoding="utf-8")
    assert log.startswith("Traceback (most recent call last):")
    assert "in write_run" in log and log.endswith("OSError: No space left on device\n")


def test_a_runs_windows_are_those_its_manifest_lists(
    records_folder: Path, processing_folder: Path
) -> None:
    manifest = run_synthetic_profile(
        records_folder, processing_folder, "shots", profile_processing("active")
    )
    run_folder = find_run(manifest.run_id, processing_folder)
    # A window its process was computing when it was killed: its window.json and staging folder.
    killed = run_folder / window_folder(99.0)
    (killed / STAGING).mkdir(parents=True)
    (killed / WINDOW_FILE).write_text("{}", encoding="utf-8")

    assert window_folders(run_folder) == [outcome.folder for outcome in manifest.windows]


def test_an_xmid_read_back_from_its_folder_is_its_window_s() -> None:
    # Receivers every 0.25 m, windows of 24: middles on the half-centimetre (2.875, 3.125, ... m),
    # their folders rounded to the centimetre, each read back within the margin of its window's.
    for xmid_m in (2.875 + 0.25 * k for k in range(48)):
        assert abs(xmid_of(window_folder(xmid_m)) - xmid_m) <= XMID_MARGIN_M
