"""A run's modes picked along its whole line (sigpipe.applications.line.picking): its windows' images
labelled together, each window's automatic curves built and saved beside the curves it keeps, its
anchors."""

import math
from pathlib import Path

import numpy as np

from sigpipe.algorithms.dispersion.picking.line import labels_said, mode_curves
from sigpipe.applications.line.folder import load_image
from sigpipe.applications.line.picking import (
    anchor_curves,
    automatic_picks,
    label_run,
    load_curves,
    save_curves,
    save_modes,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import LabelsSaid, LineRules, Picking
from sigpipe.pipelines.steps.files import Save

MODE_0, MODE_1 = 0, 1
N = 24
FREQUENCIES_HZ = np.arange(2.0, 60.0, 0.5)
VELOCITIES_M_PER_S = np.linspace(1.0, 1_000.0, 1_000)


def mode_0(frequencies_hz: np.ndarray) -> np.ndarray:
    return 150 + 250 * np.exp(-frequencies_hz / 15)


def mode_1(frequencies_hz: np.ndarray) -> np.ndarray:
    return 1.8 * mode_0(frequencies_hz)


def _image(mode_0_to: float = 60.0) -> DispersionImage:
    floor = 1 / math.sqrt(N)
    values = np.zeros((FREQUENCIES_HZ.size, VELOCITIES_M_PER_S.size))
    held = np.where(
        mode_0_to < FREQUENCIES_HZ, 0.0, 1.0
    )  # Mode 0 up to `mode_0_to`, mode 1 from 15 Hz
    for velocity_m_per_s, amplitude in (
        (mode_0, held),
        (mode_1, np.where(FREQUENCIES_HZ < 15, 0.0, 1.0)),
    ):
        ridge_velocity_m_per_s = velocity_m_per_s(FREQUENCIES_HZ)[:, None]
        values = np.maximum(
            values,
            amplitude[:, None]
            * np.exp(
                -0.5
                * (
                    (VELOCITIES_M_PER_S[None, :] - ridge_velocity_m_per_s)
                    / (0.04 * ridge_velocity_m_per_s)
                )
                ** 2
            ),
        )
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=2.0 + k, y_m=0.0, z_m=0.0) for k in range(N)),
    )
    return DispersionImage(
        energies=floor + (1 - floor) * values, frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S, wave_type="rayleigh", velocity_type="phase",
        acquisition=acquisition, position=acquisition.mid_position_m,
    )  # fmt: skip


def _run(tmp_path: Path, windows: int = 5, mode_0_to: float = 60.0) -> list[Path]:
    folders = []
    for i in range(windows):
        folder = tmp_path / f"xmid_{10.0 + i:.2f}"
        Save().run([_image(mode_0_to)], folder)
        folders.append(folder)
    return folders


def test_a_runs_windows_are_labelled_together_and_each_gets_its_modes_curves(
    tmp_path: Path,
) -> None:
    folders = _run(tmp_path)
    labels = label_run(folders, LineRules())
    curves = mode_curves(load_image(folders[2]), labels[folders[2].name], wavelength_step_m=1.0)

    assert sorted(curve.mode for curve in curves) == [MODE_0, MODE_1]
    fundamental = next(curve for curve in curves if curve.mode == MODE_0)
    assert np.allclose(
        fundamental.velocities_m_per_s, mode_0(fundamental.frequencies_hz), rtol=0.03
    )
    assert fundamental.velocity_stds_m_per_s is not None and np.all(
        fundamental.velocity_stds_m_per_s > 0
    )


def test_a_runs_automatic_picks_are_its_windows_labels_and_their_mode_0_by_the_rules_defaults(
    tmp_path: Path,
) -> None:
    folders = _run(tmp_path)

    picks = automatic_picks(folders)

    labels = label_run(folders, LineRules())
    assert list(picks) == [folder.name for folder in folders]
    for folder in folders:
        picked_labels, curves = picks[folder.name]
        made = mode_curves(load_image(folder), labels[folder.name], Picking().wavelength_step_m)
        assert picked_labels.model_dump_json() == labels[folder.name].model_dump_json()
        # The labels name mode 1 too; its curve is not made.
        assert {curve.mode for curve in made} == {MODE_0, MODE_1}
        assert [curve.model_dump_json() for curve in curves] == [
            curve.model_dump_json() for curve in made if curve.mode == MODE_0
        ]


def test_automatic_picks_label_the_run_by_the_rules_given(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    rules = LineRules(max_wavelength_in_window_lengths=None)

    picks = automatic_picks(folders, rules=rules)

    labels = label_run(folders, rules)
    by_default = label_run(folders, LineRules())
    for folder in folders:
        said = picks[folder.name][0].model_dump_json()
        assert said == labels[folder.name].model_dump_json()
        assert said != by_default[folder.name].model_dump_json()  # mode 0 kept below 7 Hz


def test_automatic_picks_make_the_curves_of_the_windows_asked_alone_their_anchors_kept(
    tmp_path: Path,
) -> None:
    folders = _run(tmp_path)
    asked = folders[2].name
    image = load_image(folders[2])
    anchor = next(
        curve
        for curve in mode_curves(image, label_run(folders, LineRules())[asked], 1.0)
        if curve.mode == MODE_1
    )
    save_curves(folders[2], image, (anchor,))

    picks = automatic_picks(folders, {asked: anchor_curves(folders[2], {MODE_1})}, {asked})

    assert list(picks) == [asked]
    _, curves = picks[asked]
    assert [curve.mode for curve in curves] == [MODE_0]  # an anchor's mode is not made again


def test_a_higher_mode_is_saved_within_a_slower_ones_band(tmp_path: Path) -> None:
    # Mode 0 fades at 30 Hz, mode 1 goes on to 60: past mode 0, nothing tells its mode, and
    # nothing is saved there.
    folders = _run(tmp_path, mode_0_to=30.0)
    labels = label_run(folders, LineRules())
    curves = {
        one.mode: one for one in mode_curves(load_image(folders[2]), labels[folders[2].name], 1.0)
    }

    assert set(curves) == {MODE_0, MODE_1}
    assert float(np.max(curves[MODE_1].frequencies_hz)) <= 30.5
    assert float(np.min(curves[MODE_1].frequencies_hz)) <= 16.0


def test_a_reviews_low_end_cuts_its_mode_below_it(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    labels = label_run(folders, LineRules())
    cut = mode_curves(load_image(folders[2]), labels[folders[2].name], 1.0, low_ends_hz={0: 20.0})
    fundamental = next(curve for curve in cut if curve.mode == MODE_0)
    assert float(np.min(fundamental.frequencies_hz)) >= 20.0


def test_a_curve_given_as_an_anchor_stays_as_it_is(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    image = _image()
    frequencies_hz = FREQUENCIES_HZ[FREQUENCIES_HZ >= 20]
    anchor = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=mode_1(frequencies_hz),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=MODE_1,
        acquisition=image.acquisition,
        position=image.position,
    )
    save_curves(folders[2], image, (anchor,))

    anchors = {folders[2].name: anchor_curves(folders[2], {MODE_1})}
    assert set(anchors[folders[2].name]) == {1}
    labels = label_run(folders, LineRules(), anchors)
    said = labels_said(labels[folders[2].name], wave_type="rayleigh")
    assert said.anchors == ("rayleigh_1",) and "rayleigh_0" in said.modes
    mode_0_said = said.modes["rayleigh_0"]
    assert (
        FREQUENCIES_HZ[0]
        <= mode_0_said.min_frequency_hz
        < mode_0_said.max_frequency_hz
        <= FREQUENCIES_HZ[-1]
        and mode_0_said.margin is not None
        and mode_0_said.margin > 0
    )
    # A record of its pick keeps it as it is.
    assert LabelsSaid.model_validate_json(said.model_dump_json()) == said
    curves = mode_curves(load_image(folders[2]), labels[folders[2].name], wavelength_step_m=1.0)
    save_modes(folders[2], curves, kept_modes={MODE_1})

    by_mode = {curve.mode: curve for curve in load_curves(folders[2])}
    assert set(by_mode) == {MODE_0, MODE_1}
    assert np.allclose(by_mode[MODE_1].frequencies_hz, frequencies_hz)  # the anchor's, unchanged


def test_saving_replaces_the_automatic_curves_of_an_earlier_pick(tmp_path: Path) -> None:
    folders = _run(tmp_path)
    labels = label_run(folders, LineRules())
    save_modes(
        folders[1],
        mode_curves(load_image(folders[1]), labels[folders[1].name], wavelength_step_m=1.0),
        set(),
    )
    # Picked again within a band: the automatic mode 1 above it is gone, not kept from before.
    save_modes(
        folders[1],
        mode_curves(
            load_image(folders[1]),
            labels[folders[1].name],
            wavelength_step_m=1.0,
            band_hz=(2.0, 14.0),
        ),
        set(),
    )
    saved = load_curves(folders[1])
    assert [curve.mode for curve in saved] == [MODE_0]
    assert float(np.max(saved[0].frequencies_hz)) <= 14.0
