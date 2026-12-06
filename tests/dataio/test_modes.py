"""A run's modes picked along its whole line (sigpipe.dataio.dispersion.modes): its windows' images labelled
together, each window's automatic curves built and saved beside the curves a person picked."""

import math
from pathlib import Path

import numpy as np

from sigpipe.algorithms.picking.dispersion.lines import LineRules
from sigpipe.base.dispersion_image import DispersionImage
from sigpipe.dataio.dispersion.modes import (
    hand_curves,
    label_run,
    labels_said,
    mode_curves,
    save_modes,
)
from sigpipe.dataio.dispersion.picks import load_curves, save_curves
from sigpipe.dataio.run.origin import curve_origin, mark_edited
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion import DispersionCurve, Mode, VelocityType
from sigpipe.transformers import Save

M0, M1 = Mode(wave="M", number=0), Mode(wave="M", number=1)
N = 24
FS = np.arange(2.0, 60.0, 0.5)
VS = np.linspace(1.0, 1_000.0, 1_000)


def m0(fs: np.ndarray) -> np.ndarray:
    return 150 + 250 * np.exp(-fs / 15)


def m1(fs: np.ndarray) -> np.ndarray:
    return 1.8 * m0(fs)


def _image(m0_to: float = 60.0) -> DispersionImage:
    floor = 1 / math.sqrt(N)
    values = np.zeros((FS.size, VS.size))
    held = np.where(m0_to < FS, 0.0, 1.0)  # M0 up to `m0_to`, M1 from 15 Hz
    for velocity, amplitude in ((m0, held), (m1, np.where(FS < 15, 0.0, 1.0))):
        v = velocity(FS)[:, None]
        values = np.maximum(
            values, amplitude[:, None] * np.exp(-0.5 * ((VS[None, :] - v) / (0.04 * v)) ** 2)
        )
    acquisition = LinearAcquisition(
        source=Coordinate(x=0.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=2.0 + k, y=0.0, z=0.0) for k in range(N)),
    )
    return DispersionImage(
        fv_map=floor + (1 - floor) * values, fs=FS, vs=VS, type=VelocityType.PHASE,
        acquisition=acquisition,
    )  # fmt: skip


def _run(tmp_path: Path, windows: int = 5, m0_to: float = 60.0) -> list[Path]:
    folders = []
    for i in range(windows):
        folder = tmp_path / f"xmid_{10.0 + i:.2f}"
        Save(folder_path=folder).transform([_image(m0_to)])
        folders.append(folder)
    return folders


def test_a_runs_windows_are_labelled_together_and_each_gets_its_modes_curves(
    tmp_path: Path,
) -> None:
    folders = _run(tmp_path)
    labels = label_run(folders, LineRules())
    curves = mode_curves(folders[2], labels[folders[2].name], wavelength_step=1.0)

    assert sorted(curve.mode for curve in curves) == [M0, M1]
    fundamental = next(curve for curve in curves if curve.mode == M0)
    assert np.allclose(fundamental.phase_velocities, m0(fundamental.frequencies), rtol=0.03)
    assert fundamental.phase_velocity_stds is not None and np.all(
        fundamental.phase_velocity_stds > 0
    )


def test_a_higher_mode_is_saved_within_a_slower_ones_band(tmp_path: Path) -> None:
    # M0 fades at 30 Hz, M1 goes on to 60: past M0, nothing tells its mode; a person's to pick.
    folders = _run(tmp_path, m0_to=30.0)
    labels = label_run(folders, LineRules())
    curves = {one.mode: one for one in mode_curves(folders[2], labels[folders[2].name], 1.0)}

    assert set(curves) == {M0, M1}  # pyright: ignore[reportUnhashable]
    assert float(np.max(curves[M1].frequencies)) <= 30.5
    assert float(np.min(curves[M1].frequencies)) <= 16.0


def test_a_reviews_low_end_cuts_its_mode_below_it(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    labels = label_run(folders, LineRules())
    cut = mode_curves(folders[2], labels[folders[2].name], 1.0, low_ends={0: 20.0})
    fundamental = next(curve for curve in cut if curve.mode == M0)
    assert float(np.min(fundamental.frequencies)) >= 20.0


def test_a_curve_picked_by_hand_is_an_anchor_and_stays_as_it_is(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    image = _image()
    fs = FS[FS >= 20]
    hand = DispersionCurve(
        frequencies=fs, phase_velocities=m1(fs), mode=M1, acquisition=image.acquisition
    )
    save_curves(folders[2], image, (hand,))
    mark_edited(folders[2], M1)

    assert set(hand_curves(folders[2], None)) == {1}
    labels = label_run(folders, LineRules())
    said = labels_said(labels[folders[2].name])
    assert said["hand"] == ["M1"] and "M0" in said["modes"]
    m0_said = said["modes"]["M0"]
    assert FS[0] <= m0_said["fmin"] < m0_said["fmax"] <= FS[-1] and m0_said["margin"] > 0
    curves = mode_curves(folders[2], labels[folders[2].name], wavelength_step=1.0)
    save_modes(folders[2], curves, hand={M1})  # pyright: ignore[reportUnhashable]

    by_mode = {curve.mode: curve for curve in load_curves(folders[2])}
    assert set(by_mode) == {M0, M1}  # pyright: ignore[reportUnhashable]
    assert np.allclose(by_mode[M1].frequencies, fs)  # the person's, unchanged
    assert curve_origin(folders[2], M1, None) == "hand"
    assert curve_origin(folders[2], M0, None) == "auto"


def test_saving_replaces_the_automatic_curves_of_an_earlier_pick(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    labels = label_run(folders, LineRules())
    save_modes(
        folders[1], mode_curves(folders[1], labels[folders[1].name], wavelength_step=1.0), set()
    )
    # Picked again within a band: the automatic M1 above it is gone, not kept from before.
    save_modes(
        folders[1],
        mode_curves(folders[1], labels[folders[1].name], wavelength_step=1.0, band=(2.0, 14.0)),
        set(),
    )
    saved = load_curves(folders[1])
    assert [curve.mode for curve in saved] == [M0]
    assert float(np.max(saved[0].frequencies)) <= 14.0
