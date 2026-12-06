"""convert_grounds.py on copies of P2's passive run and of a synthlines truth folder, as the code
before plan 1a left them (~/tmp/p3/pre-1a: inverted, Silex's soil columns, the line saved, the
units measured by their jobs). Deleted with the script.

    UV_NO_SYNC=1 uv run --no-sync pytest scripts/test_convert_grounds.py --no-cov
"""

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import (
    bundled_silex_model_dir,
    load_silex_card,
)
from sigpipe.dataio.inversion.files import model_path
from sigpipe.dataio.inversion.line import is_inverted
from sigpipe.dataio.petro_model.files import load_petro_model, load_rock_physics
from sigpipe.dataio.run.finding import window_folders
from sigpipe.objects.velocity_model import VelocityModel, VelocitySection
from sigpipe.runs.line import unsaved
from sigpipe.runs.measuring import unmeasured

PRE = Path.home() / "tmp/p3/pre-1a"
RUN = PRE / "output/passive_p2/20261130-211032-319f"
TRUTH = PRE / "sl/layers/truth"
SILEX = "grand_est_15-50hz_193-415mps"
EXPORTS = (
    "SeismicInversion_VelocitySection_0000.hdf5",
    "PetroInversion_Section_0000.hdf5",
    "PetroInversion_ShearModulusSection_0000.hdf5",
    "PetroInversion_VsSection_0000.hdf5",
)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "convert_grounds", Path(__file__).parent / "convert_grounds.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy(source: Path, target: Path) -> Path:
    subprocess.run(["cp", "-a", "--reflink=always", source, target], check=True)
    return target


def _old_files(run: Path) -> list[Path]:
    return [
        *run.rglob("SeismicInversion_Model_0000_*.csv"),
        *run.rglob("PetroInversion_Model_0000.csv"),
        *run.rglob("PetroInversion_Vs_0000.csv"),
        *run.rglob("PetroInversion_ShearModulus_0000.csv"),
        *(run / name for name in EXPORTS if (run / name).exists()),
    ]


def test_a_run_converted_reads_as_it_did(tmp_path: Path) -> None:
    run = _copy(RUN, tmp_path / RUN.name)
    windows = [run / unit for unit in window_folders(run)]
    inverted = [w for w in windows if (w / "SeismicInversion_Model_0000_median.csv").exists()]
    soils = [w for w in windows if (w / "PetroInversion_Model_0000.csv").exists()]
    assert inverted and soils and _old_files(run)
    stale = set(unmeasured(run))
    first = inverted[0] / "SeismicInversion_Model_0000_smooth_median.csv"
    written = np.loadtxt(first, delimiter=",", skiprows=2, ndmin=2)

    _script().convert_run(run)

    assert _old_files(run) == []
    assert all(is_inverted(window) for window in inverted)
    card = load_silex_card(bundled_silex_model_dir(SILEX))
    for window in soils:
        column = load_petro_model(window)
        assert column is not None and load_rock_physics(window) is not None
        assert column.frac.tolist() == [card.frac] * column.n_layers
        assert column.under is not None
        assert column.under.model_dump_json() == card.under.model_dump_json()
    # The values as the CSV wrote them: thickness, Vp, Vs, density, Vs's spread.
    model = VelocityModel.load(model_path(inverted[0], "smooth_median"))
    assert model.vs_std is not None
    for column, values in zip(written.T, ("thickness", "vp", "vs", "rho", "vs_std"), strict=True):
        assert getattr(model, values).tolist() == column.tolist()
    assert unsaved(run) == ()
    assert set(unmeasured(run)) <= stale


def test_a_run_whose_rock_physics_differs_is_left_as_it_was(tmp_path: Path) -> None:
    run = _copy(RUN, tmp_path / RUN.name)
    window = next(w for w in run.glob("xmid_*") if (w / "PetroInversion_Vs_0000.csv").exists())
    profile = window / "PetroInversion_Vs_0000.csv"
    lines = profile.read_text(encoding="utf-8").splitlines()
    thickness, vs = lines[5].split(",")
    lines[5] = f"{thickness},{float(vs) * 1.001:.6f}"
    profile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = sorted(str(path.relative_to(run)) for path in run.rglob("*"))

    with pytest.raises(ValueError, match=f"{window.name}.*vs"):
        _script().convert_run(run)

    assert sorted(str(path.relative_to(run)) for path in run.rglob("*")) == before


def test_a_truth_folder_holds_its_columns_as_a_velocity_section(tmp_path: Path) -> None:
    truth = _copy(TRUTH, tmp_path / "truth")
    blocks = (truth / "columns.csv").read_text(encoding="utf-8").split("---")
    count = sum(1 for block in blocks if block.strip())

    _script().convert_truth(truth)

    assert not (truth / "columns.csv").exists()
    section = VelocitySection.load(truth / "columns.json")
    assert len(section.models) == count
    assert np.all(np.diff(section.xs) > 0)
