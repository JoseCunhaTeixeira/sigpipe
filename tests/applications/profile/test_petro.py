"""The petrophysical inversion of a profile's windows and its sections, on three windows whose
picked fundamental mode lies in the bundled Silex model's range, each window kept only of the
curve it holds then. Needs the silex extra."""

import importlib.util
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

# Found, not imported: keras needs the backend silex.py sets before its import.
if not all(importlib.util.find_spec(name) for name in ("keras", "keras_nlp")):
    pytest.skip("needs sigpipe's silex extra", allow_module_level=True)

from sigpipe.algorithms.forward.dispersion.petro import soil_dispersion
from sigpipe.algorithms.grounds.sections.petro import ROCK_PHYSICS_FIELDS, petro_grid
from sigpipe.algorithms.grounds.sections.smoothing import smoothed_name
from sigpipe.algorithms.inversion.dispersion.petro import catalog
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    NETWORK_FILE,
    bundled_silex_model_folder,
    check_silex_model,
)
from sigpipe.algorithms.inversion.dispersion.petro.silex import inversion_silex
from sigpipe.algorithms.measures.soil import measure_petro, measure_soil
from sigpipe.applications.profile.manifest import PetroOutcome
from sigpipe.applications.profile.petro import (
    COMPARISON_STEM,
    MODEL_FILE,
    ROCK_PHYSICS_FIGURE,
    SECTION_FIGURE,
    WINDOW_FIGURE,
    comparison_grids,
    invert_profile_petro,
    invert_window_petro,
    load_modeled_curve,
    load_petro_model,
    load_rock_physics,
    petro_comparison,
    petro_models,
    petro_sections,
    rock_physics_grids,
    save_petro_comparison,
    save_petro_figures,
    save_soil_report,
)
from sigpipe.applications.profile.picking import CURVES_FILE, load_mode_0, save_pick
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    VelocityType,
)
from sigpipe.objects.measures.limits import SoilLimits
from sigpipe.objects.measures.report import PetroMeasures, SoilReport, report_path, reported

GRAND_EST = "grand_est_15-50hz_193-415mps"
MODEL_DIR = bundled_silex_model_folder(GRAND_EST)
FREQUENCIES_HZ = np.arange(10.0, 52.0, 1.0, dtype=np.float32)
VELOCITIES_M_PER_S = np.arange(100.0, 601.0, 2.0, dtype=np.float32)


def _window(
    run: Path,
    x: float,
    slowness_s_per_m: float,
    frequencies_hz: np.ndarray = FREQUENCIES_HZ,
    velocity_type: VelocityType = "phase",
) -> str:
    """A window centred on `x` whose image, over `frequencies_hz` and of `velocity_type`, holds one
    ridge, picked as mode 0."""
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=x - 6.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=x - 5.5 + k, y_m=0.0, z_m=0.0) for k in range(12)),
    )
    velocities_m_per_s = 210.0 + 190.0 * np.exp(-(frequencies_hz - 10.0) / slowness_s_per_m)
    image = DispersionImage(
        energies=np.exp(
            -(((VELOCITIES_M_PER_S[None, :] - velocities_m_per_s[:, None]) / 15.0) ** 2)
        ).astype(np.float32),
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type=velocity_type,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )
    curve = DispersionCurve(
        frequencies_hz=frequencies_hz,
        velocities_m_per_s=velocities_m_per_s.astype(np.float32),
        wave_type="rayleigh",
        mode=0,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
        velocity_stds_m_per_s=np.full(frequencies_hz.size, 10.0, dtype=np.float32)
        if velocity_type == "phase"
        else None,
        velocity_type=velocity_type,
    )
    folder = run / f"xmid_{x:.2f}"
    folder.mkdir(parents=True)
    save_pick(folder, image, curve)
    return folder.name


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    """Three windows, each inverted."""
    run_folder = tmp_path_factory.mktemp("run")
    units = [
        _window(run_folder, x, slowness_s_per_m)
        for x, slowness_s_per_m in ((6.0, 8.0), (8.0, 10.0), (10.0, 12.0))
    ]
    for unit in units:
        invert_window_petro(run_folder / unit, MODEL_DIR)
    return run_folder, units


def test_silex_inverts_the_mode_0_of_rayleigh_waves_phase_velocities_only() -> None:
    # Its models were trained on those: without them, refused, saying so, before one loads.
    here = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    mode_1 = DispersionCurve(
        frequencies_hz=np.array([20.0, 30.0]),
        velocities_m_per_s=np.array([300.0, 250.0]),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=1,
        acquisition=LinearAcquisition(source=here, receivers=(here,)),
        position=here,
    )

    for curve in (
        mode_1,
        mode_1.replace(mode=0, wave_type="love"),
        mode_1.replace(mode=0, velocity_type="group"),
    ):
        with pytest.raises(ValueError, match="No curve of rayleigh_0's phase velocities was given"):
            inversion_silex([curve], here, MODEL_DIR)


def test_no_silex_model_is_assumed() -> None:
    # A model is one site's: the one that inverts a curve is named, never a default site's.
    here = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)
    curve = DispersionCurve(
        frequencies_hz=np.linspace(14.0, 48.0, 30),
        velocities_m_per_s=np.linspace(400.0, 220.0, 30),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=LinearAcquisition(source=here, receivers=(here,)),
        position=here,
    )

    with pytest.raises(TypeError, match="model_folder"):
        inversion_silex([curve], here)  # pyright: ignore[reportCallIssue]


def test_a_window_holds_its_model_curve_and_rock_physics(run: tuple[Path, list[str]]) -> None:
    run_folder, units = run
    folder = run_folder / units[0]

    model = load_petro_model(folder)
    modeled = load_modeled_curve(folder)
    profile = load_rock_physics(folder)

    assert model is not None and model.position.x_m == pytest.approx(6.0)
    assert {str(soil) for soil in model.soils} <= {"clay", "loam", "silt", "sand"}
    # Each layer the Silex model's non-slipping fraction, over the substratum it was trained on.
    assert model.non_slipping_fractions.tolist() == [0.3] * model.layer_count
    assert model.substratum is not None and model.substratum.thicknesses_m.tolist() == [5.0, 0.0]
    assert modeled is not None and modeled.mode == 0
    assert np.array_equal(modeled.frequencies_hz, FREQUENCIES_HZ)
    assert profile is not None
    assert np.all(np.diff(profile.depths_m) > 0)  # deepest last
    assert np.all(profile.shear_velocities_m_per_s > 0) and np.all(
        profile.frame_shear_moduli_pa > 0
    )
    # Both as the Silex model's training computed its curves: its constants, at its depth step.
    generation = check_silex_model(MODEL_DIR).generation
    assert np.allclose(np.diff(profile.depths_m), generation.depth_step_m)
    expected = soil_dispersion(
        model,
        FREQUENCIES_HZ,
        depth_step_m=generation.depth_step_m,
        min_depth_step_m=generation.min_depth_step_m,
        constants=generation.rock_physics,
    )
    assert expected is not None
    np.testing.assert_allclose(modeled.velocities_m_per_s, expected.velocities_m_per_s, rtol=1e-6)
    # Its figure, as PAC's card shows it: the curves and the soil column.
    assert (folder / WINDOW_FIGURE).stat().st_size > 10_000


def test_the_profile_gives_every_section(run: tuple[Path, list[str]]) -> None:
    run_folder, units = run

    section = petro_models(run_folder, units)
    assert section is not None
    grid = petro_grid(section)
    assert grid.positions_m.tolist() == [6.0, 8.0, 10.0]
    assert grid.coordination_numbers.shape == (3, grid.elevations_m.size)
    assert grid.elevations_m.size <= 200
    # Smoothed along the profile: more columns, from the first window's middle to the last's.
    smooth = petro_grid(section, lateral_smoothing=True, window_length_m=12.0)
    assert smooth.positions_m[0] == 6.0 and smooth.positions_m[-1] == 10.0
    assert len(smooth.soil_names) == smooth.positions_m.size > 3
    assert set(smooth.soil_names.ravel().tolist()) <= {"", *grid.soil_names.ravel().tolist()}
    assert smooth.coordination_numbers.shape == (smooth.positions_m.size, smooth.elevations_m.size)
    # Refocused on the depths with data: its bottom smoothed shallower than the deepest window's.
    assert smooth.elevations_m.size <= grid.elevations_m.size
    assert np.isfinite(smooth.coordination_numbers[:, -1]).any()
    assert smooth.water_table_elevations_m.shape == smooth.positions_m.shape

    rock_physics = rock_physics_grids(run_folder, units)
    smooth_rock_physics = rock_physics_grids(run_folder, units, True, window_length_m=12.0)
    assert set(rock_physics) == set(smooth_rock_physics) == set(ROCK_PHYSICS_FIELDS)
    for quantity in ROCK_PHYSICS_FIELDS:
        rock = rock_physics[quantity]
        assert rock.values.shape == (3, rock.elevations_m.size)
        smooth_rock = smooth_rock_physics[quantity]
        assert smooth_rock.positions_m.size > 3
        assert smooth_rock.values.shape == (
            smooth_rock.positions_m.size,
            smooth_rock.elevations_m.size,
        )
        assert np.isfinite(smooth_rock.values[:, -1]).any()
    # The profile's figures, from its sections: smoothed along the profile too, as Visualization's
    # switch shows them; every quantity in one figure.
    save_petro_figures(run_folder, petro_sections(run_folder))
    assert all(
        (run_folder / name).exists()
        for name in (
            SECTION_FIGURE,
            smoothed_name(SECTION_FIGURE),
            ROCK_PHYSICS_FIGURE,
            smoothed_name(ROCK_PHYSICS_FIGURE),
        )
    )

    comparison = comparison_grids(run_folder, units)
    assert comparison is not None and comparison.positions_m.tolist() == [6.0, 8.0, 10.0]


def test_a_windows_inversion_is_measured(run: tuple[Path, list[str]]) -> None:
    run_folder, units = run

    measures = _measured(run_folder / units[0], (0.5, 1.0, 2.0, 100.0))

    assert measures.silex_model == GRAND_EST
    assert measures.fit.normalized_rms is not None and len(measures.fit.bands) == 3
    assert measures.water_table_depth_m > 0
    # 100 m is below the soil column: left out.
    assert list(measures.depths_m) == [0.5, 1.0, 2.0]
    assert all(
        shear_velocity_m_per_s > 0 for shear_velocity_m_per_s in measures.shear_velocities_m_per_s
    )


def test_a_depth_at_the_columns_bottom_up_to_rounding_is_measured(
    run: tuple[Path, list[str]],
) -> None:
    run_folder, units = run
    rock_physics = load_rock_physics(run_folder / units[0])
    assert rock_physics is not None
    bottom_m = float(rock_physics.depths_m[-1])

    # Its deepest sample's depth, as a sum of steps may give it: there, not below it.
    measures = _measured(run_folder / units[0], (bottom_m + 1e-9,))

    assert list(measures.depths_m) == [bottom_m + 1e-9]
    assert len(measures.shear_velocities_m_per_s) == len(measures.depths_m)


def test_a_windows_soil_column_holds_its_report(run: tuple[Path, list[str]]) -> None:
    run_folder, units = run
    folder = run_folder / units[0]
    limits = SoilLimits()
    expected = measure_soil(_measured(folder), limits)

    assert reported(folder / MODEL_FILE)
    report = SoilReport.load(report_path(folder / MODEL_FILE))

    # Measured as it was saved: its fit, at sigpipe's limits, and the column.
    assert report.model_dump_json() == expected.model_dump_json()
    # Measured again from its files, as a run from before is: the same report.
    report_path(folder / MODEL_FILE).unlink()
    save_soil_report(folder, check_silex_model(MODEL_DIR))
    assert reported(folder / MODEL_FILE)
    again = SoilReport.load(report_path(folder / MODEL_FILE))
    assert again.model_dump_json() == report.model_dump_json()


def test_one_window_makes_no_section(run: tuple[Path, list[str]]) -> None:
    run_folder, units = run

    assert petro_models(run_folder, units[:1]) is None
    assert rock_physics_grids(run_folder, units[:1]) == {}
    assert comparison_grids(run_folder, units[:1]) is None


@pytest.mark.parametrize(
    ("first_hz", "last_hz", "low_hz", "high_hz"),
    # Picked from 18 to 47 Hz: extended by 3 Hz down to the model's 15 Hz and up to its 50 Hz;
    # from 10 to 51 Hz, its whole band picked: extended by none.
    [(18.0, 47.0, 3.0, 3.0), (10.0, 51.0, 0.0, 0.0)],
)
def test_a_soil_columns_report_says_how_far_its_pick_was_extended(
    tmp_path: Path, first_hz: float, last_hz: float, low_hz: float, high_hz: float
) -> None:
    frequencies_hz = np.arange(first_hz, last_hz + 1.0, 1.0, dtype=np.float32)
    unit = _window(tmp_path, 6.0, 8.0, frequencies_hz=frequencies_hz)

    invert_window_petro(tmp_path / unit, MODEL_DIR)

    report = SoilReport.load(report_path(tmp_path / unit / MODEL_FILE))
    measures = {measure.name: measure for measure in report.measures}
    for name, extended_hz in (
        ("low_frequency_extension_hz", low_hz),
        ("high_frequency_extension_hz", high_hz),
    ):
        assert measures[name].value == pytest.approx(extended_hz, abs=1e-6)
        assert (measures[name].unit, measures[name].of, measures[name].passed) == (
            "Hz",
            "soil",
            True,
        )


def test_a_curve_outside_the_models_range_is_refused(tmp_path: Path) -> None:
    # 10 to 35 Hz: the model needs the curve to reach 43 Hz.
    unit = _window(tmp_path, 6.0, 8.0, frequencies_hz=np.arange(10.0, 36.0, 1.0, dtype=np.float32))

    with pytest.raises(
        ValueError,
        match=r"^Outside Silex model grand_est_15-50hz_193-415mps's range: ending below 43 Hz\.$",
    ):
        invert_window_petro(tmp_path / unit, MODEL_DIR)
    assert load_petro_model(tmp_path / unit) is None


def test_a_curve_of_group_velocities_is_refused(tmp_path: Path) -> None:
    # Silex's models were trained on phase velocities.
    unit = _window(tmp_path, 6.0, 8.0, velocity_type="group")

    with pytest.raises(ValueError, match="No curve of rayleigh_0's phase velocities was given"):
        invert_window_petro(tmp_path / unit, MODEL_DIR)
    assert load_petro_model(tmp_path / unit) is None


def test_a_sites_own_model_inverts_from_its_folder(
    run: tuple[Path, list[str]], site_model: Path, tmp_path: Path
) -> None:
    run_folder, units = run
    unit = _window(
        tmp_path, 6.0, 8.0
    )  # the first window of the run, inverted with the bundled model

    column = invert_window_petro(tmp_path / unit, site_model)

    # The bundled model's files under a name of its own: the same soil column, its report naming
    # the model it was made by.
    first = load_petro_model(run_folder / units[0])
    assert first is not None and column.model_dump_json() == first.model_dump_json()
    report = SoilReport.load(report_path(tmp_path / unit / MODEL_FILE))
    assert report.petro.silex_model == site_model.name == "own_model"


def test_a_model_that_is_refused_inverts_nothing(site_model: Path, tmp_path: Path) -> None:
    units = [_window(tmp_path, x, 10.0) for x in (6.0, 8.0)]
    (site_model / NETWORK_FILE).unlink()

    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        invert_window_petro(tmp_path / units[0], site_model)
    # A profile is refused whole, before a window works: not each window the same way.
    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        invert_profile_petro(tmp_path, units, site_model, workers=2)

    assert all(load_petro_model(tmp_path / unit) is None for unit in units)


@pytest.mark.parametrize("missing", ["keras", "torch"])
def test_a_profile_is_refused_whole_where_the_silex_extra_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    units = [_window(tmp_path, x, 10.0) for x in (6.0, 8.0)]
    # keras, or torch its backend, not installed, as looked for.
    monkeypatch.delenv("KERAS_BACKEND", raising=False)
    found = importlib.util.find_spec
    monkeypatch.setattr(
        catalog,
        "find_spec",
        lambda name: None if name == missing else found(name),  # pyright: ignore[reportUnknownLambdaType]
    )

    with pytest.raises(ModuleNotFoundError, match=f"Silex needs {missing}, which is not installed"):
        invert_profile_petro(tmp_path, units, MODEL_DIR, workers=2)

    assert all(load_petro_model(tmp_path / unit) is None for unit in units)


def test_a_profile_is_inverted_window_by_window(tmp_path: Path) -> None:
    units = [_window(tmp_path, x, 10.0) for x in (6.0, 8.0)]
    # Its curve ends at 35 Hz, short of the model's range: this window fails alone.
    units.append(
        _window(tmp_path, 10.0, 10.0, frequencies_hz=np.arange(10.0, 36.0, 1.0, dtype=np.float32))
    )
    progress: list[tuple[int, int]] = []

    outcomes = invert_profile_petro(
        tmp_path,
        units,
        MODEL_DIR,
        workers=2,
        on_window=lambda done, total, _: progress.append((done, total)),
    )

    assert [outcome.unit for outcome in outcomes] == units
    assert [outcome.model is not None for outcome in outcomes] == [True, True, False]
    failed = outcomes[2]
    assert failed.error_type == "ValueError" and failed.refused
    assert (failed.message or "").startswith("Outside Silex model ")
    assert progress == [(1, 3), (2, 3), (3, 3)]
    # The profile's sections and comparison of the two windows inverted; the window that failed
    # said outside the model's range with the others' coverage.
    comparison = petro_comparison(tmp_path, check_silex_model(MODEL_DIR))
    save_petro_figures(tmp_path, petro_sections(tmp_path))
    save_petro_comparison(tmp_path, comparison)
    assert {
        SECTION_FIGURE,
        ROCK_PHYSICS_FIGURE,
        f"{COMPARISON_STEM}.png",
        f"{COMPARISON_STEM}_wavelength.png",
    } <= {path.name for path in tmp_path.iterdir()}
    assert comparison.coverage == {units[0]: (), units[1]: (), units[2]: ("ends_early",)}


def test_a_window_whose_curve_changed_while_it_was_inverted_keeps_what_it_had(
    tmp_path: Path,
) -> None:
    units = [_window(tmp_path, x, 10.0) for x in (6.0, 8.0)]
    repicked: list[str] = []

    def repick(_done: int, _total: int, outcome: PetroOutcome) -> None:
        # As the first window ends, the other's curve picked again, 5 m/s faster (as a page
        # that lets a pick in while the profile is inverted).
        if not repicked:
            (other,) = set(units) - {outcome.unit}
            curve = load_mode_0(tmp_path / other)
            faster = curve.replace(velocities_m_per_s=curve.velocities_m_per_s + 5.0)
            DispersionCurves(curves=(faster,)).save(tmp_path / other / CURVES_FILE)
            repicked.append(other)

    outcomes = invert_profile_petro(tmp_path, units, MODEL_DIR, workers=1, on_window=repick)

    (changed,) = repicked
    by_unit = {outcome.unit: outcome for outcome in outcomes}
    refused = by_unit.pop(changed)
    assert refused.error_type == "CurvesChanged" and refused.model is None
    assert refused.message == "The window's curves changed during its inversion. Invert it again."
    assert load_petro_model(tmp_path / changed) is None
    # The other, its curve as it was, inverted.
    ((unit, done),) = by_unit.items()
    assert done.model is not None and load_petro_model(tmp_path / unit) is not None


def _measured(folder: Path, depths_m: Sequence[float] = ()) -> PetroMeasures:
    """Window folder `folder`'s soil column measured from its files, as save_soil_report measures
    it, the Vs of its rock physics at `depths_m`."""
    column = load_petro_model(folder)
    assert column is not None
    modeled, rock_physics = load_modeled_curve(folder), load_rock_physics(folder)
    picked = load_mode_0(folder)
    card = check_silex_model(MODEL_DIR)
    return measure_petro(column, picked, modeled, rock_physics, card, SoilLimits(), depths_m)


def test_a_profile_given_relative_folders_is_inverted_with_its_silex_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its workers start in the run's folder (start_worker): the run's and the model's folders
    # given relative to where the caller stands are read from there all the same.
    units = [_window(tmp_path / "run", 6.0, 10.0)]
    monkeypatch.chdir(tmp_path)

    (outcome,) = invert_profile_petro(
        Path("run"), units, Path(os.path.relpath(MODEL_DIR, tmp_path)), workers=1
    )

    assert outcome.model is not None, outcome.message
