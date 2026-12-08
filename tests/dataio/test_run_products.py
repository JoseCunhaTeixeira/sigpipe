"""A line product at a run's root, read only while the run's windows hold the files it was made of
(sigpipe.dataio.run.products)."""

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.dataio.dispersion.picks import PseudoSections
from sigpipe.dataio.inversion.line import (
    ComparisonGrids,
    InversionComparisons,
    InversionSection,
    LineSection,
    SectionWindow,
)
from sigpipe.dataio.run.history import Stage
from sigpipe.dataio.run.products import (
    LineProduct,
    load_product,
    product_inputs,
    save_product,
    saved_product,
)
from sigpipe.objects.dispersion import PseudoSection, WaveType
from sigpipe.objects.model import Array
from sigpipe.objects.velocity_model import VelocityGrid
from sigpipe.pipelines.line.products import unsaved

PICK = "DispersionCurves_0000.json"
MODEL = "SeismicInversion_Model_0000_ensemble.json"


class Toy(LineProduct):
    FILE: ClassVar[str] = "Toy_Line_0000.hdf5"
    STAGE: ClassVar[Stage] = "inversion"
    INPUTS: ClassVar[tuple[Stage, ...]] = ("picking", "inversion")

    values: Array | None = None


def _run(tmp_path: Path, inverted: bool = True) -> Path:
    """Two windows picked, the first inverted when `inverted`; a figure beside them that no
    product is made of."""
    run = tmp_path / "run"
    for unit in ("xmid_1.00", "xmid_2.00"):
        (run / unit).mkdir(parents=True)
        (run / unit / PICK).write_text("picked\n", encoding="utf-8")
        (run / unit / "DispersionImage_0000.png").write_text("figure\n", encoding="utf-8")
    if inverted:
        (run / "xmid_1.00" / MODEL).write_text("model\n", encoding="utf-8")
    return run


def _saved(run: Path) -> Toy:
    product = Toy(values=np.array([1.0, np.nan]), made_of=product_inputs(run, Toy))
    save_product(run, product)
    return product


def test_a_product_reads_back_while_its_windows_hold_the_same_files(tmp_path: Path) -> None:
    run = _run(tmp_path)
    product = _saved(run)

    assert set(product.made_of) == {f"xmid_1.00/{PICK}", f"xmid_1.00/{MODEL}", f"xmid_2.00/{PICK}"}
    loaded = load_product(run, Toy)
    assert loaded is not None and loaded.made_of == product.made_of
    np.testing.assert_array_equal(loaded.values, product.values)  # NaN kept


def _rewritten(run: Path) -> None:
    path = run / "xmid_2.00" / PICK
    path.write_text("picked again\n", encoding="utf-8")
    later = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(later, later))


def _removed(run: Path) -> None:
    (run / "xmid_2.00" / PICK).unlink()


def _restored_older(run: Path) -> None:
    """An older file put back in its place, its own time kept (as a result set aside and put
    back is)."""
    path = run / "xmid_1.00" / MODEL
    earlier = path.stat().st_mtime_ns - 1_000_000_000
    os.utime(path, ns=(earlier, earlier))


def _new_window(run: Path) -> None:
    (run / "xmid_3.00").mkdir()
    (run / "xmid_3.00" / MODEL).write_text("model\n", encoding="utf-8")


def _reported(run: Path) -> None:
    (run / "xmid_1.00" / "DispersionCurves_Report_0000.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("change", [_rewritten, _removed, _restored_older, _new_window, _reported])
def test_a_product_whose_windows_changed_reads_as_not_saved(
    tmp_path: Path, change: Callable[[Path], None]
) -> None:
    run = _run(tmp_path)
    _saved(run)

    change(run)

    assert load_product(run, Toy) is None


def test_a_product_saved_in_a_form_this_sigpipe_cannot_read_reads_as_not_saved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = _run(tmp_path)
    _saved(run)
    # As another sigpipe would have saved it: a field this one does not know.
    with h5py.File(run / Toy.FILE, "a") as file:
        file.attrs["gone"] = json.dumps(1)

    with caplog.at_level(logging.WARNING):
        assert load_product(run, Toy) is None

    assert Toy.FILE in caplog.text


def test_a_figure_beside_the_files_changes_nothing(tmp_path: Path) -> None:
    run = _run(tmp_path)
    _saved(run)

    (run / "xmid_1.00" / "DispersionImage_0000.png").write_text("drawn again\n", encoding="utf-8")

    assert load_product(run, Toy) is not None


def test_a_stage_whose_windows_hold_nothing_reads_as_its_empty_product(tmp_path: Path) -> None:
    run = _run(tmp_path, inverted=False)

    # Picks alone, none inverted, nothing saved: nothing to show.
    assert load_product(run, Toy) == Toy()
    # Saved once, it reads back as saved, though no window holds an inversion.
    product = _saved(run)
    loaded = load_product(run, Toy)
    assert loaded is not None and loaded.made_of == product.made_of


def test_a_stage_whose_windows_hold_files_but_no_product_reads_as_not_saved(
    tmp_path: Path,
) -> None:
    assert load_product(_run(tmp_path), Toy) is None


def _pseudo(mode: int, wave_type: WaveType = "rayleigh") -> PseudoSection:
    return PseudoSection(
        wave_type=wave_type,
        mode=mode,
        positions=np.array([1.0, 2.0]),
        frequencies=np.array([5.0, 10.0, 20.0]),
        phase_velocities_by_frequency=np.array([[300.0, 250.0, np.nan], [310.0, 260.0, 200.0]]),
        wavelengths=np.array([10.0, 60.0]),
        phase_velocities_by_wavelength=np.array([[np.nan, 300.0], [200.0, 310.0]]),
    )


def _comparison(mode: int, wave_type: WaveType = "rayleigh") -> ComparisonGrids:
    velocities = np.array([[300.0, 250.0], [310.0, 260.0]])
    return ComparisonGrids(
        wave_type=wave_type,
        mode=mode,
        positions=np.array([1.0, 2.0]),
        frequencies=np.array([5.0, 10.0]),
        wavelengths=np.array([10.0, 60.0]),
        observed_phase_velocities_by_frequency=velocities,
        predicted_phase_velocities_by_frequency=velocities,
        phase_velocity_residuals_by_frequency=np.zeros((2, 2)),
        observed_phase_velocities_by_wavelength=velocities,
        predicted_phase_velocities_by_wavelength=velocities,
        phase_velocity_residuals_by_wavelength=np.zeros((2, 2)),
    )


def test_a_lines_products_hold_one_wave_each_section_under_its_modes_name() -> None:
    PseudoSections(sections={"rayleigh_0": _pseudo(0), "rayleigh_2": _pseudo(2)})
    InversionComparisons(comparisons={"rayleigh_0": _comparison(0), "rayleigh_2": _comparison(2)})

    # Under another mode's name, or a name from before (M0): refused.
    for name in ("rayleigh_1", "love_0", "M0"):
        with pytest.raises(ValidationError, match=name):
            PseudoSections(sections={name: _pseudo(0)})
        with pytest.raises(ValidationError, match=name):
            InversionComparisons(comparisons={name: _comparison(0)})
    with pytest.raises(ValidationError, match="rayleigh and love"):
        PseudoSections(sections={"rayleigh_0": _pseudo(0), "love_1": _pseudo(1, "love")})
    with pytest.raises(ValidationError, match="rayleigh and love"):
        InversionComparisons(
            comparisons={"rayleigh_0": _comparison(0), "love_1": _comparison(1, "love")}
        )


def test_a_product_is_saved_as_its_hdf5(tmp_path: Path) -> None:
    run = _run(tmp_path)
    product = PseudoSections(
        sections={"rayleigh_0": _pseudo(0), "rayleigh_1": _pseudo(1)},
        made_of=product_inputs(run, PseudoSections),
    )

    path = save_product(run, product)

    assert path.suffix == ".hdf5" and h5py.is_hdf5(path)
    loaded = saved_product(run, PseudoSections)
    assert loaded is not None and loaded.model_dump_json() == product.model_dump_json()


def test_a_product_file_that_does_not_read_is_not_saved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = _run(tmp_path)
    (run / Toy.FILE).write_bytes(b"not an HDF5 file")

    with caplog.at_level(logging.WARNING):
        assert saved_product(run, Toy) is None

    assert Toy.FILE in caplog.text


def test_a_section_of_old_names_reads_as_not_saved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = _run(tmp_path)
    grid = VelocityGrid(
        positions=np.array([1.0, 2.0], dtype=np.float32),
        elevations=np.array([0.0, -1.0], dtype=np.float32),
        shear_velocities=np.full((2, 2), 200.0, dtype=np.float32),
        ground_elevations=np.zeros(2, dtype=np.float32),
        floor_elevations=np.full(2, -1.0, dtype=np.float32),
    )
    section = LineSection(
        grid=grid,
        windows=[
            SectionWindow(position=1.0, ground_elevation=0.0, max_depth=1.0, informed_depth=None)
        ],
        informed_elevations=np.full(2, np.nan),
        interface_shares=np.full((2, 2), np.nan),
        shear_velocity_uncertainties=np.full((2, 2), np.nan),
    )
    save_product(
        run, InversionSection(plain=section, made_of=product_inputs(run, InversionSection))
    )
    assert saved_product(run, InversionSection) is not None
    assert InversionSection not in unsaved(run)
    # As plan 1b's sigpipe saved it: the grid's shear velocities under their old name.
    with h5py.File(run / InversionSection.FILE, "a") as file:
        file.move("plain/grid/shear_velocities", "plain/grid/vs")
        file.attrs["plain"] = str(file.attrs["plain"]).replace('"shear_velocities"', '"vs"')

    with caplog.at_level(logging.WARNING):
        assert saved_product(run, InversionSection) is None

    assert InversionSection.FILE in caplog.text
    assert InversionSection in unsaved(run)
