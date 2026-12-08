"""A window's picked curves in PAC's layout, whichever picker made them, of its image's wave and
velocity type; and PAC's lasso."""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from matplotlib.path import Path as PolygonPath

from sigpipe.algorithms.measures.curve import measure_curve
from sigpipe.algorithms.picking.lasso import pick_lasso
from sigpipe.dataio.dispersion.picks import (
    CURVES_FILE,
    FIGURE_FILE,
    load_curves,
    remove_pick,
    save_curves,
    save_pick,
)
from sigpipe.dataio.run.reports import report_path, reported
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    VelocityType,
    WaveType,
)
from sigpipe.objects.limits import CurveLimits
from sigpipe.objects.report import CurveReport
from sigpipe.objects.window import Window
from sigpipe.transformers import Pick

ACQUISITION = LinearAcquisition(
    source=Coordinate(x=0.0, y=0.0, z=0.0),
    receivers=tuple(Coordinate(x=2.0 + k, y=0.0, z=0.0) for k in range(24)),
)
FS = np.arange(5.0, 50.5, 0.5, dtype=np.float32)
VS = np.arange(50.0, 801.0, 1.0, dtype=np.float32)
TRUE_VS = 150.0 + 300.0 * np.exp(-(FS - 5.0) / 10.0)


@pytest.fixture
def image() -> DispersionImage:
    fv_map = np.exp(-(((VS[None, :] - TRUE_VS[:, None]) / 15.0) ** 2))
    return DispersionImage(
        energies=fv_map.astype(np.float32),
        frequencies=FS,
        velocities=VS,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )


def _curve(
    mode: int,
    scale: float = 1.0,
    wave_type: WaveType = "rayleigh",
    velocity_type: VelocityType = "phase",
) -> DispersionCurve:
    return DispersionCurve(
        frequencies=FS[10:40],
        velocities=TRUE_VS[10:40] * scale,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode=mode,
        acquisition=ACQUISITION,
    )


def test_a_pick_replaces_its_modes_curve_and_keeps_the_others(
    image: DispersionImage, tmp_path: Path
) -> None:
    assert load_curves(tmp_path) == ()

    assert not save_pick(tmp_path, image, _curve(0))
    assert not save_pick(tmp_path, image, _curve(1, scale=1.5))
    assert save_pick(tmp_path, image, _curve(0, scale=1.1))

    mode_0, mode_1 = load_curves(tmp_path)
    assert (mode_0.mode, mode_1.mode) == (0, 1)
    np.testing.assert_allclose(mode_0.velocities, TRUE_VS[10:40] * 1.1, rtol=1e-5)
    # Mode 1 kept as it was.
    expected = _curve(1, scale=1.5)
    assert mode_1.model_dump_json() == expected.model_dump_json()
    assert (tmp_path / CURVES_FILE).exists() and (tmp_path / FIGURE_FILE).exists()


def test_a_window_of_a_run_from_before_has_no_picks(tmp_path: Path) -> None:
    """Its picks a CSV, their form before: none read, until the run is converted."""
    (tmp_path / "DispersionCurves_0000.csv").write_text("type:phase\n", encoding="utf-8")

    assert load_curves(tmp_path) == ()


def test_removing_the_last_curve_removes_the_file(image: DispersionImage, tmp_path: Path) -> None:
    save_pick(tmp_path, image, _curve(0))
    save_pick(tmp_path, image, _curve(1, scale=1.5))

    left = remove_pick(tmp_path, image, 1)
    assert [curve.mode for curve in left] == [0]
    assert remove_pick(tmp_path, image, 0) == ()
    assert not (tmp_path / CURVES_FILE).exists()
    with pytest.raises(ValueError, match="No curve of rayleigh_0"):
        remove_pick(tmp_path, image, 0)


def test_the_lasso_picks_the_ridge_inside_it(image: DispersionImage) -> None:
    # Around the ridge from 10 to 40 Hz, 60 m/s on either side.
    upper = [(float(f), float(v) + 60) for f, v in zip(FS[10:61], TRUE_VS[10:61], strict=True)]
    lower = [(float(f), float(v) - 60) for f, v in zip(FS[10:61], TRUE_VS[10:61], strict=True)]
    polygon = [*lower, *reversed(upper)]

    curve = pick_lasso(image, polygon, 0)

    assert curve.mode == 0
    expected = np.interp(curve.frequencies, FS, TRUE_VS)
    np.testing.assert_allclose(curve.velocities, expected, rtol=0.05)


def test_the_lassos_curve_stays_inside_it() -> None:
    # A ridge above the lasso's top edge from 16 to 24 Hz: its picks hug the edge, and the
    # smoothing would carry some of them past it.
    ridge = np.select([FS < 16, FS < 24, FS < 32], [285.0, 430.0, 365.0], 385.0)
    image = DispersionImage(
        energies=np.exp(-(((VS[None, :] - ridge[:, None]) / 15.0) ** 2)).astype(np.float32),
        frequencies=FS,
        velocities=VS,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=ACQUISITION,
    )
    polygon = [(10.0, 230.0), (10.0, 420.0), (40.0, 400.0), (40.0, 230.0)]

    curve = pick_lasso(image, polygon, 0)

    assert len(curve.frequencies) > 2
    points = np.column_stack([curve.frequencies, curve.velocities])
    assert PolygonPath(polygon).contains_points(points).all()


def test_a_lasso_too_small_is_refused(image: DispersionImage) -> None:
    with pytest.raises(ValueError, match="at least 3 points"):
        pick_lasso(image, [(10.0, 200.0), (20.0, 300.0)], 0)
    with pytest.raises(ValueError, match="too small"):
        pick_lasso(image, [(10.0, 200.0), (10.0, 300.0), (10.0, 250.0)], 0)


def test_every_picker_runs_as_a_pick_method(image: DispersionImage) -> None:
    upper = [(float(f), float(v) + 60) for f, v in zip(FS[10:61], TRUE_VS[10:61], strict=True)]
    lower = [(float(f), float(v) - 60) for f, v in zip(FS[10:61], TRUE_VS[10:61], strict=True)]

    cases: list[tuple[Literal["maximum", "lasso", "tracking"], dict[str, object]]] = [
        ("maximum", {"min_frequencies": [10.0], "max_frequencies": [40.0], "modes": [0]}),
        ("lasso", {"polygon": [*lower, *reversed(upper)], "mode": 0}),
        ("tracking", {}),
    ]
    for method, params in cases:
        (picked,) = Pick(method=method, params=params).transform([image])
        assert isinstance(picked, DispersionCurves), method
        (curve,) = [one for one in picked.curves if one.mode == 0]
        expected = np.interp(curve.frequencies, FS, TRUE_VS)
        np.testing.assert_allclose(curve.velocities, expected, rtol=0.1, err_msg=method)
    # "none" picks none.
    assert Pick(method="none").transform([image]) == []


def test_a_windows_mode_0_is_measured_as_it_is_saved(
    image: DispersionImage, tmp_path: Path
) -> None:
    # A window folder of a run: its window, its nearest shot 2 m from its receivers.
    window = Window(
        xmid=13.5,
        records=("1.mseed",),
        receiver_indices=tuple(range(24)),
        acquisitions=(ACQUISITION,),
    )
    (tmp_path / "window.json").write_text(window.model_dump_json(), encoding="utf-8")

    save_pick(tmp_path, image, _curve(1, scale=1.5))
    assert not reported(tmp_path / CURVES_FILE)  # no mode 0, no report
    # Its frequencies a hair off the grid: its file keeps them as they are.
    picked = _curve(0)
    picked = picked.replace(frequencies=picked.frequencies * np.float32(1.001))
    save_pick(tmp_path, image, picked)

    # Mode 0 as it was saved, measured on its image against the window's nearest shot.
    mode_0 = next(curve for curve in load_curves(tmp_path) if curve.mode == 0)
    assert mode_0.model_dump_json() == picked.model_dump_json()
    expected = measure_curve(image, mode_0, CurveLimits(), 2.0)
    assert reported(tmp_path / CURVES_FILE)
    report = CurveReport.load(report_path(tmp_path / CURVES_FILE))
    assert report.model_dump_json() == expected.model_dump_json()
    # Mode 0 removed, its report with it.
    remove_pick(tmp_path, image, 0)
    assert not report_path(tmp_path / CURVES_FILE).exists()


def test_a_windows_curves_are_saved_only_of_its_images_kind(
    image: DispersionImage, tmp_path: Path
) -> None:
    save_curves(tmp_path, image, [_curve(0)])
    saved = (tmp_path / CURVES_FILE).read_bytes()

    for curve, named in (
        (_curve(0, wave_type="love"), r"rayleigh.*love"),
        (_curve(0, velocity_type="group"), r"phase.*group"),
    ):
        with pytest.raises(ValueError, match=named):
            save_curves(tmp_path, image, [curve])
        with pytest.raises(ValueError, match=named):
            save_pick(tmp_path, image, curve.replace(mode=1))
        assert (tmp_path / CURVES_FILE).read_bytes() == saved
