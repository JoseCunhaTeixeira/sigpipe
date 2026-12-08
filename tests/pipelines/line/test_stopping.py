"""A unit's results replaced by new ones (sigpipe.pipelines.line.stopping): the old files of their
kind gone from its folder, or set aside in its replaced/ folder, nothing else touched."""

from pathlib import Path

from sigpipe.pipelines.line.stopping import REPLACED_FOLDER, commit, set_aside, staging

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


def test_new_results_replace_every_old_file_of_their_kind(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    output = staging(window)
    (output / "SeismicInversion_Result_0000.hdf5").write_text("new models", encoding="utf-8")

    commit(window, replacing=("SeismicInversion_*",))

    # The old best model, which the new run did not write, gone with the rest.
    assert (window / "SeismicInversion_Result_0000.hdf5").read_text(
        encoding="utf-8"
    ) == "new models"
    assert not (window / "SeismicInversion_Chains_0000.json").exists()
    assert (window / "DispersionCurves_0000.json").exists()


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


def test_new_results_can_set_aside_the_old_ones(tmp_path: Path) -> None:
    run = _run(tmp_path)
    window = run / "xmid_5.00"
    output = staging(window)
    (output / "SeismicInversion_Result_0000.hdf5").write_text("new models", encoding="utf-8")

    kept = commit(window, replacing=("SeismicInversion_*",), aside="inversion")

    assert (window / "SeismicInversion_Result_0000.hdf5").read_text(
        encoding="utf-8"
    ) == "new models"
    assert not (window / "SeismicInversion_Chains_0000.json").exists()
    # The old models, kept where the commit says.
    assert kept is not None and kept.endswith("_inversion")
    assert (window / kept / "SeismicInversion_Result_0000.hdf5").read_text(
        encoding="utf-8"
    ) == "models"
    assert (window / kept / "SeismicInversion_Chains_0000.json").exists()
    # Nothing to commit: nothing set aside.
    assert commit(window, aside="inversion") is None
