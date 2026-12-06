"""A dispersion curve: the phase velocities of one mode at its frequencies, their spread when
known, under its acquisition; a window's curves, a mode each (DispersionCurves), saved as their
JSON; a mode's curves along a line (DispersionSection) and on grids (PseudoSection)."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionSection,
    Mode,
    PseudoSection,
    pseudo_section,
)

M0, M1 = Mode(wave="M", number=0), Mode(wave="M", number=1)


def _acquisition(xmid: float) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=xmid - 3.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=xmid - 1.5 + i, y=0.0, z=0.0) for i in range(4)),
    )


def _curve(
    mode: Mode = M0, xmid: float = 10.0, velocity: float = 300.0, stds: bool = False
) -> DispersionCurve:
    return DispersionCurve(
        frequencies=np.array([10.0, 20.0, 30.0]),
        phase_velocities=np.full(3, velocity),
        phase_velocity_stds=np.full(3, 5.0) if stds else None,
        mode=mode,
        acquisition=_acquisition(xmid),
    )


def test_mode_sorts_and_hashes_as_its_tuple_did() -> None:
    m0, m1, r0 = Mode(wave="M", number=0), Mode(wave="M", number=1), Mode(wave="R", number=0)
    assert sorted([r0, m1, m0]) == [m0, m1, r0]
    assert {m0: "fundamental"}[Mode(wave="M", number=0)] == "fundamental"  # pyright: ignore[reportUnhashable]
    assert len({m0, Mode(wave="M", number=0), m1}) == 2  # pyright: ignore[reportUnhashable]


def test_a_windows_curves_file_is_their_json(tmp_path: Path) -> None:
    curves = DispersionCurves(curves=(_curve(M1, velocity=450.0), _curve(M0, stds=True)))

    curves.save(tmp_path / "DispersionCurves_0000.json")

    loaded = DispersionCurves.load(tmp_path / "DispersionCurves_0000.json")
    assert [curve.mode for curve in loaded.curves] == [M0, M1]
    assert loaded.model_dump_json() == curves.model_dump_json()
    m0 = loaded.curves[0]
    assert type(m0.acquisition) is LinearAcquisition
    assert m0.frequencies.dtype == np.float32
    assert m0.phase_velocity_stds is not None and m0.phase_velocity_stds.dtype == np.float32


def test_a_window_holds_one_curve_a_mode() -> None:
    with pytest.raises(ValidationError, match="M0"):
        DispersionCurves(curves=(_curve(M0), _curve(M0, velocity=310.0)))
    with pytest.raises(ValidationError):
        DispersionCurves(curves=())


def test_a_curves_spread_is_as_long_as_its_frequencies() -> None:
    with pytest.raises(ValidationError, match="phase_velocity_stds"):
        DispersionCurve(
            frequencies=np.array([10.0, 20.0, 30.0]),
            phase_velocities=np.array([300.0, 250.0, 200.0]),
            phase_velocity_stds=np.array([5.0, 5.0]),
            mode=M0,
            acquisition=_acquisition(10.0),
        )


def test_a_section_holds_one_mode_along_the_line() -> None:
    section = DispersionSection(
        curves=(_curve(xmid=10.0, velocity=300.0), _curve(xmid=5.0, velocity=200.0))
    )

    grid = section.to_grid(points=5)

    assert section.positions.tolist() == [5.0, 10.0]
    assert list(PseudoSection.model_fields) == [
        "positions",
        "frequencies",
        "phase_velocities_by_frequency",
        "wavelengths",
        "phase_velocities_by_wavelength",
    ]
    expected = pseudo_section(
        [5.0, 10.0], [_curve(xmid=5.0, velocity=200.0), _curve(xmid=10.0, velocity=300.0)], 5
    )
    for name in PseudoSection.model_fields:
        assert np.array_equal(getattr(grid, name), getattr(expected, name), equal_nan=True), name
    assert np.array_equal(grid.phase_velocities_by_frequency[:, 2], [200.0, 300.0])
    with pytest.raises(ValidationError, match="one mode"):
        DispersionSection(curves=(_curve(M0), _curve(M1, xmid=5.0)))
