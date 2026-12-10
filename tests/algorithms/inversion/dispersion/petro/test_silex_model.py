"""A Silex model saved and loaded as a folder (its network, card and vocabulary), predicting the
same soil column; what importing it changes in a program. Needs the silex extra."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# Found, not imported: keras needs the backend silex.py sets before its import.
if not all(importlib.util.find_spec(name) for name in ("keras", "keras_nlp")):
    pytest.skip("needs sigpipe's silex extra", allow_module_level=True)

from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    MODEL_FILES,
    NETWORK_FILE,
    bundled_silex_model_folder,
)
from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel, inversion_silex
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.grounds.petro_model import SoilType
from sigpipe.pipelines.steps.inversion import InversionSilex


def test_a_silex_model_is_saved_and_loaded(tmp_path: Path) -> None:
    bundled = SilexModel.load(bundled_silex_model_folder("grand_est_15-50hz_193-415mps"))
    bundled.save(tmp_path / "copy")
    copy = SilexModel.load(tmp_path / "copy")
    curve = DispersionCurve(
        frequencies_hz=np.linspace(14.0, 48.0, 30),
        velocities_m_per_s=np.linspace(400.0, 220.0, 30),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=None,
        position=None,
    )
    here = Coordinate(x_m=6.0, y_m=0.0, z_m=0.0)

    assert sorted(path.name for path in (tmp_path / "copy").iterdir()) == sorted(MODEL_FILES)
    for model in (bundled, copy):
        column = model.predict(curve, here)
        # As the bundled model predicted on this curve before plan 1d.
        assert column.thicknesses_m.tolist() == [2.0, 1.0, 1.0, 16.0]
        assert column.soils == (SoilType.CLAY, SoilType.SAND, SoilType.SILT, SoilType.SAND)
        assert column.coordination_numbers.tolist() == [6.0, 9.0, 10.0, 10.0]
        assert column.non_slipping_fractions.tolist() == [0.3] * 4
        assert (column.water_table_depth_m, column.position) == (1.0, here)


def test_a_folder_that_is_no_model_is_refused_saying_what_is_missing(site_model: Path) -> None:
    (site_model / NETWORK_FILE).unlink()
    here = Coordinate(x_m=6.0, y_m=0.0, z_m=0.0)
    curve = DispersionCurve(
        frequencies_hz=np.linspace(14.0, 48.0, 30),
        velocities_m_per_s=np.linspace(400.0, 220.0, 30),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=LinearAcquisition(source=here, receivers=(here,)),
        position=here,
    )

    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        SilexModel.load(site_model)
    # Whoever inverts on a folder, by the function or by the step, is told the same.
    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        inversion_silex([curve], here, site_model)
    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        InversionSilex(model_folder=site_model)(DispersionCurves(curves=(curve,)))


def _imported(folder: Path) -> list[str]:
    """What a program finds after importing sigpipe's Silex, in an interpreter of its own (keras
    reads its settings once, at its first import), `folder` on its path: the device keras is told
    to run on, and the TensorFlow it imports."""
    script = (
        "import os, sys\n"
        "import sigpipe.algorithms.inversion.dispersion.petro.silex\n"
        "print(os.environ.get('KERAS_TORCH_DEVICE'))\n"
        "print(getattr(sys.modules.get('tensorflow'), 'INSTALLED', None))\n"
    )
    environment = {
        name: value for name, value in os.environ.items() if name != "KERAS_TORCH_DEVICE"
    }
    environment["PYTHONPATH"] = str(folder)
    ran = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True, check=True
    )
    return ran.stdout.split()


def test_importing_silex_chooses_no_device_and_keeps_an_installed_tensorflow(
    tmp_path: Path,
) -> None:
    # A TensorFlow installed (one of the names keras-hub reaches), which no stub may stand in for.
    (tmp_path / "tensorflow").mkdir()
    (tmp_path / "tensorflow" / "__init__.py").write_text(
        "INSTALLED = True\n"
        "TensorShape = DType = TypeSpec = type('Stand', (), {})\n"
        "dtypes = object()\n"
    )

    # The device is the program's to choose (PAC: the CPU; silex: a GPU torch finds).
    assert _imported(tmp_path) == ["None", "True"]


def test_keras_is_prepared_by_one_function_its_backend_torch_and_tensorflow_stood_in_for() -> None:
    # What sigpipe's Silex and silex both call before keras's first import (prepare_keras), in an
    # interpreter of its own with no TensorFlow: a stub of the names keras and keras-hub reach.
    script = (
        "import os, sys\n"
        "from sigpipe.algorithms.inversion.dispersion.petro.keras_backend import prepare_keras\n"
        "prepare_keras()\n"
        "print(os.environ['KERAS_BACKEND'])\n"
        "stub = sys.modules['tensorflow']\n"
        "print(all(hasattr(stub, name) for name in ('TensorShape', 'DType', 'TypeSpec', 'dtypes')))\n"
    )
    environment = {name: value for name, value in os.environ.items() if name != "KERAS_BACKEND"}
    ran = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True, check=True
    )

    assert ran.stdout.split() == ["torch", "True"]
