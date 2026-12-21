"""The profile's products on the synthetic shots' profile: its three windows' mode 0 picked, the
first two inverted, and with sigpipe's silex extra, their soil columns too. Each product holds what
its builder makes of the windows' files, saved and read back the same, and its figures are drawn
from it."""

import importlib.util
import json
import logging
import shutil
import threading
from pathlib import Path

import h5py
import numpy as np
import pytest
from layered_grounds import ratio_column
from matplotlib.figure import Figure
from synthetic import profile_processing, run_synthetic_profile

from sigpipe.algorithms.dispersion.picking.tracking.modes import pick_modes
from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.algorithms.forward.dispersion.seismic import mode_curve
from sigpipe.algorithms.grounds.sections.petro import (
    ROCK_PHYSICS_FIELDS,
    petro_grid,
    rock_physics_grid,
)
from sigpipe.algorithms.grounds.sections.smoothing import smoothed_name
from sigpipe.algorithms.grounds.sections.velocity import DEFAULT_MODEL, profile_section
from sigpipe.algorithms.inversion.dispersion.petro.catalog import (
    NETWORK_FILE,
    bundled_silex_model_folder,
    check_silex_model,
    range_gaps,
)
from sigpipe.algorithms.inversion.dispersion.seismic.chains import (
    MAX_TRACE_SAMPLE_COUNT,
    chain_series,
    series_order,
    series_priors,
)
from sigpipe.algorithms.measures.model import measure_model, mode_checks
from sigpipe.algorithms.measures.profile import model_series
from sigpipe.applications.profile import inversion as profile_inversion
from sigpipe.applications.profile import petro
from sigpipe.applications.profile import products as profile_products
from sigpipe.applications.profile.folder import (
    REPLACED_FOLDER,
    RUN_FIGURE_PREFIXES,
    STAGE_FILES,
    Stage,
    find_run,
    load_image,
    product_inputs,
    set_aside,
    window_folders,
    xmid_of,
)
from sigpipe.applications.profile.inversion import (
    CHAINS_FILE,
    COMPARISON_STEM,
    PROFILE_SUMMARY_FIGURE,
    RESULT_FILE,
    SECTION_ELEVATION_COUNT,
    SECTION_FIGURE,
    SECTION_LEFT_OUT_FILE,
    SECTION_POSITION_COUNT,
    InversionComparisons,
    InversionSection,
    comparison_grids,
    inversion_comparisons,
    inversion_section,
    invert_window,
    inverted_windows,
    load_chains,
    load_inversion_measures,
    load_result,
    load_section_left_out,
    picked_curve,
    save_comparisons,
    save_profile_summary,
    save_section,
    save_section_left_out,
)
from sigpipe.applications.profile.manifest import window_length
from sigpipe.applications.profile.measuring import measure_run, unmeasured
from sigpipe.applications.profile.petro import (
    MODEL_FILE,
    ROCK_PHYSICS_FILE,
    PetroComparison,
    PetroSections,
    invert_window_petro,
    petro_comparison,
    petro_models,
    petro_sections,
    save_petro_comparison,
    save_petro_figures,
    silex_model_coverage,
)
from sigpipe.applications.profile.picking import (
    CURVES_FILE,
    PICKS_FIGURE_STEM,
    PseudoSections,
    load_curves,
    load_mode_0,
    pseudo_sections,
    save_pick,
    save_picks_figures,
)
from sigpipe.applications.profile.products import (
    PRODUCTS,
    load_product,
    save_product,
    save_profile_figures,
    save_profile_products,
    unsaved,
)
from sigpipe.objects.dispersion.picking import Picking
from sigpipe.objects.grounds.petro_model import PetroModel
from sigpipe.objects.grounds.rock_physics import RockPhysicsColumn
from sigpipe.objects.inversion.chains import DEPTH_SERIES_PREFIX, Chains, ChainTraces, Marginal
from sigpipe.objects.inversion.inversion import FixedLayers, LayerPrior, Sampling
from sigpipe.objects.measures.limits import ModelLimits
from sigpipe.objects.measures.report import ModelReport, report_path, reported
from sigpipe.objects.model import Model

# A layer 1 to 5 m thick over the half-space, each Vs 100 to 400 m/s; two short chains.
PRIOR = FixedLayers(
    layers=(
        LayerPrior(max_shear_velocity_m_per_s=400.0, max_thickness_m=5.0),
        LayerPrior(max_shear_velocity_m_per_s=400.0, min_thickness_m=None, max_thickness_m=None),
    )
)
SAMPLING = Sampling(iteration_count=1_000, chain_count=2)
MODE_0 = 0
MODE_1 = 1
GRAND_EST = "grand_est_15-50hz_193-415mps"
MODEL_DIR = bundled_silex_model_folder(GRAND_EST)
CARD = check_silex_model(MODEL_DIR)
# Found, not imported: keras needs the backend silex.py sets before its import.
SILEX = all(importlib.util.find_spec(name) for name in ("keras", "keras_nlp"))


@pytest.fixture(scope="module")
def profile(records_folder: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The shots' profile: mode 0 picked in its three windows, the first two inverted."""
    processing_folder = tmp_path_factory.mktemp("profile") / "processing"
    manifest = run_synthetic_profile(
        records_folder, processing_folder, "shots", profile_processing("active")
    )
    run_folder = find_run(manifest.run_id, processing_folder)
    for window in manifest.windows:
        image = load_image(run_folder / window.folder)
        picked = pick_modes(image, Picking())
        assert picked is not None
        (mode_0,) = picked.curves
        save_pick(run_folder / window.folder, image, mode_0)
    for window in manifest.windows[:2]:
        invert_window(run_folder / window.folder, PRIOR, SAMPLING, (0,), seed=0)
    return run_folder


@pytest.fixture(scope="module")
def petro_profile(profile: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The profile, its two inverted windows' soil columns too (the bundled Grand Est model, which
    covers the shots' curves)."""
    if not SILEX:
        pytest.skip("needs sigpipe's silex extra")
    run = Path(shutil.copytree(profile, tmp_path_factory.mktemp("petro") / profile.name))
    for unit in window_folders(run)[:2]:
        invert_window_petro(run / unit, MODEL_DIR)
    return run


def _copy(profile: Path, tmp_path: Path) -> Path:
    """A copy of the profile to change, its files' times kept."""
    return Path(shutil.copytree(profile, tmp_path / profile.name))


def _same(one: Model | None, other: Model | None) -> bool:
    """Whether `one` and `other` hold the same values (NaN where the other has NaN)."""
    return (
        one is not None
        and other is not None
        and one.model_dump_json(exclude={"made_of"}) == other.model_dump_json(exclude={"made_of"})
    )


def _picked_as(folder: Path, mode: int) -> None:
    """Window folder `folder`'s mode 0 picked as `mode` too."""
    (mode_0,) = [curve for curve in load_curves(folder) if curve.mode == MODE_0]
    save_pick(folder, load_image(folder), mode_0.replace(mode=mode))


def _set_aside(folder: Path, into: Path, stage: Stage = "inversion") -> None:
    """Window folder `folder`'s results of `stage` moved out of the profile, to `into`."""
    into.mkdir()
    for pattern in STAGE_FILES[stage]:
        for path in folder.glob(pattern):
            shutil.move(path, into / path.name)


def test_a_window_inverted_at_its_own_ratio_models_and_checks_its_modes_at_it(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    folder = run / window_folders(run)[2]  # picked, not inverted
    invert_window(folder, PRIOR.replace(compressional_to_shear_ratio=2.0), SAMPLING, (0,), seed=0)

    result = load_result(folder)
    assert result is not None and result.prior.compressional_to_shear_ratio == 2.0
    # The median's curve saved with it, and its modes checked against the picks, at 2.0.
    median = result.models["median"]
    assert np.allclose(
        median.compressional_velocities_m_per_s / median.shear_velocities_m_per_s, 2.0
    )
    (picked,) = load_curves(folder)
    (modeled,) = result.predicted_curves["median"]
    expected = mode_curve(
        median, picked.frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode=0
    )
    assert expected is not None
    np.testing.assert_array_equal(modeled.frequencies_hz, expected.frequencies_hz)
    assert modeled.velocities_m_per_s == pytest.approx(expected.velocities_m_per_s)
    assert reported(folder / RESULT_FILE)
    report = ModelReport.load(report_path(folder / RESULT_FILE))
    assert report.inversion.mode_checks == mode_checks(median, (picked,))
    # The model's own Vp at 2.0: at 1.77 its modes fit the picks otherwise.
    at_default = ratio_column(
        median.thicknesses_m, median.shear_velocities_m_per_s, 1.77, position=median.position
    )
    assert report.inversion.mode_checks != mode_checks(at_default, (picked,))


def test_each_mode_picked_in_two_windows_has_its_pseudo_section(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    units = window_folders(run)
    _picked_as(run / units[0], MODE_1)

    product = pseudo_sections(run)

    # Mode 1 in one window: none.
    assert list(product.sections) == ["rayleigh_0"]
    mode_0 = [picked_curve(run / unit, MODE_0) for unit in units]
    assert _same(
        product.sections["rayleigh_0"], pseudo_section([xmid_of(unit) for unit in units], mode_0)
    )
    save_product(run, product)
    assert _same(load_product(run, PseudoSections), product)


def test_the_inversions_section_is_the_profile_section_unsmoothed_and_smoothed(
    profile: Path,
) -> None:
    units = window_folders(profile)
    length = window_length(profile)

    product = inversion_section(profile)

    results = inverted_windows(profile, units)
    inversions = list(results.values())
    measures = [load_inversion_measures(profile / unit) for unit in results]
    # On the sizes the profile's products save their sections at.
    sizes = (SECTION_ELEVATION_COUNT, SECTION_POSITION_COUNT)
    plain = profile_section(inversions, measures, DEFAULT_MODEL, False, length, *sizes)
    smoothed = profile_section(inversions, measures, DEFAULT_MODEL, True, length, *sizes)
    assert _same(product.plain, plain) and _same(product.smoothed, smoothed)


def test_the_inversions_section_holds_vp_only_when_asked(profile: Path) -> None:
    product = inversion_section(profile)
    asked = inversion_section(profile, compressional_velocities=True)
    for shown, modeled in ((product.plain, asked.plain), (product.smoothed, asked.smoothed)):
        assert shown is not None and modeled is not None
        assert shown.grid.compressional_velocities_m_per_s is None
        assert modeled.grid.compressional_velocities_m_per_s is not None
        np.testing.assert_array_equal(
            modeled.grid.shear_velocities_m_per_s, shown.grid.shear_velocities_m_per_s
        )


def test_the_comparisons_hold_each_mode_picked_and_modeled_in_two_windows(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    # Picked in the two windows inverted, but not inverted: nothing modeled to compare it with.
    for unit in window_folders(run)[:2]:
        _picked_as(run / unit, MODE_1)

    product = inversion_comparisons(run)

    assert list(product.comparisons) == ["rayleigh_0"]
    results = inverted_windows(run, window_folders(run))
    assert _same(product.comparisons["rayleigh_0"], comparison_grids(run, results, MODE_0))


def test_the_products_are_saved_and_read_back_the_same(profile: Path, tmp_path: Path) -> None:
    run = _copy(profile, tmp_path)

    for product in (inversion_section(run), inversion_comparisons(run)):
        save_product(run, product)
        assert _same(load_product(run, type(product)), product)


def test_the_section_leaves_out_the_windows_named(profile: Path, tmp_path: Path) -> None:
    run = _copy(profile, tmp_path)
    # The third window inverted too: three windows, one of them left out.
    units = window_folders(run)
    invert_window(run / units[2], PRIOR, SAMPLING, (MODE_0,), seed=0)

    save_section_left_out(run, [units[0]])

    kept = inverted_windows(run, units[1:])
    measures = [load_inversion_measures(run / unit) for unit in kept]
    sizes = (SECTION_ELEVATION_COUNT, SECTION_POSITION_COUNT)
    plain = profile_section(
        list(kept.values()), measures, DEFAULT_MODEL, False, window_length(run), *sizes
    )
    assert _same(inversion_section(run).plain, plain)
    comparisons = inversion_comparisons(run)
    assert _same(comparisons.comparisons["rayleigh_0"], comparison_grids(run, kept, MODE_0))


def test_the_section_is_made_again_when_the_windows_left_out_change(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    save_profile_products(run)

    save_section_left_out(run, [window_folders(run)[0]])

    assert load_product(run, InversionSection) is None
    assert load_product(run, InversionComparisons) is None
    assert save_profile_products(run) == (InversionSection, InversionComparisons)
    section = load_product(run, InversionSection)
    # One window inverted left in the section: none to draw.
    assert section is not None and section.plain is None


def test_a_run_without_the_file_leaves_nothing_out(profile: Path) -> None:
    assert load_section_left_out(profile) == frozenset()
    assert SECTION_LEFT_OUT_FILE not in product_inputs(profile, InversionSection)


def test_a_models_series_is_its_monitored_models_vs_at_the_depths_asked(profile: Path) -> None:
    unit = window_folders(profile)[0]
    result = load_result(profile / unit)
    assert result is not None
    monitored = result.models["ensemble"]
    tops_m = np.concatenate(([0.0], np.cumsum(monitored.thicknesses_m)))
    # Halfway down each of its first three layers: each one's Vs.
    depths_m = tops_m[:3] + monitored.thicknesses_m[:3] / 2

    series = model_series(unit, xmid_of(unit), result, depths_m.tolist())

    assert (series.unit, series.xmid_m) == (unit, xmid_of(unit))
    np.testing.assert_allclose(series.coordinates, depths_m)
    np.testing.assert_allclose(series.values, monitored.shear_velocities_m_per_s[:3], atol=0.05)


def test_a_profile_with_one_window_inverted_has_no_section_nor_figure(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    save_section(run, inversion_section(run))
    save_comparisons(run, inversion_comparisons(run))
    assert (run / SECTION_FIGURE).exists()
    _set_aside(run / window_folders(run)[1], tmp_path / "aside")

    section, comparisons = inversion_section(run), inversion_comparisons(run)
    save_section(run, section)
    save_comparisons(run, comparisons)

    assert section.plain is None and section.smoothed is None and comparisons.comparisons == {}
    # Saved as they are: the views say two windows are needed, not that the profile is not saved.
    save_product(run, section)
    loaded = load_product(run, InversionSection)
    assert loaded is not None and loaded.plain is None
    # Its figures from before removed.
    figures = (SECTION_FIGURE, smoothed_name(SECTION_FIGURE), f"{COMPARISON_STEM}_rayleigh_0.png")
    assert not any((run / name).exists() for name in figures)


def test_the_figures_are_drawn_from_the_products_alone(profile: Path, tmp_path: Path) -> None:
    run = _copy(profile, tmp_path)
    for unit in window_folders(run)[:2]:
        _picked_as(run / unit, MODE_1)
    picks, section, comparisons = (
        pseudo_sections(run),
        inversion_section(run),
        inversion_comparisons(run),
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    drawn = save_picks_figures(elsewhere, picks)
    save_section(elsewhere, section)
    save_comparisons(elsewhere, comparisons)

    assert {path.name for path in drawn} == {
        f"{PICKS_FIGURE_STEM}_{label}{suffix}.png"
        for label in ("rayleigh_0", "rayleigh_1")
        for suffix in ("", "_wavelength")
    }
    assert {path.name for path in elsewhere.iterdir()} == {
        *(path.name for path in drawn),
        SECTION_FIGURE,
        smoothed_name(SECTION_FIGURE),
        f"{COMPARISON_STEM}_rayleigh_0.png",
        f"{COMPARISON_STEM}_rayleigh_0_wavelength.png",
    }
    assert all(path.name.startswith(RUN_FIGURE_PREFIXES) for path in elsewhere.iterdir())
    # Where the windows are, the profile at a glance.
    save_section(run, section)
    assert (run / PROFILE_SUMMARY_FIGURE).exists()
    # A mode no longer picked in two windows: its figures removed with the others drawn again.
    (run / window_folders(run)[1] / CURVES_FILE).unlink()
    save_picks_figures(run, picks)
    assert (run / f"{PICKS_FIGURE_STEM}_rayleigh_1.png").exists()
    fewer = pseudo_sections(run)
    assert list(fewer.sections) == ["rayleigh_0"]
    save_picks_figures(run, fewer)
    assert not (run / f"{PICKS_FIGURE_STEM}_rayleigh_1.png").exists()
    assert np.isfinite(fewer.sections["rayleigh_0"].phase_velocities_by_frequency_m_per_s).any()


def test_the_profile_at_a_glance_reads_each_windows_report(
    profile: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first window's report an older version's, its depths watched not said: its chains are
    # judged on every series (judged_series). The profile at a glance shows each report's worst
    # R-hat, at the limits given, measuring nothing again.
    run = _copy(profile, tmp_path)
    units = window_folders(run)[:2]
    older = run / units[0] / RESULT_FILE
    report = ModelReport.load(report_path(older))
    result = load_result(run / units[0])
    assert result is not None
    measures = report.inversion.replace(watched_series=())
    limits = ModelLimits(max_rhat=1.05, max_normalized_rms=2.0)
    measure_model(measures, limits, report.model_depth_m, False).save(report_path(older))
    drawn: dict[str, object] = {}

    def summary_figure(**values: object) -> Figure:
        drawn.update(values)
        return Figure()

    monkeypatch.setattr(profile_inversion, "plot_profile_summary", summary_figure)

    save_profile_summary(run, units, limits)

    reports = [ModelReport.load(report_path(run / unit / RESULT_FILE)) for unit in units]
    expected = [np.nan if one.worst_rhat is None else one.worst_rhat for one in reports]
    assert reports[0].worst_rhat is not None
    np.testing.assert_array_equal(np.asarray(drawn["rhats"]), expected)
    assert (drawn["max_rhat"], drawn["max_normalized_rms"]) == (1.05, 2.0)


def test_the_soil_columns_sections_are_the_petro_grids(petro_profile: Path, tmp_path: Path) -> None:
    units = window_folders(petro_profile)
    length = window_length(petro_profile)
    section = petro_models(petro_profile, units)
    assert section is not None
    inverted = [petro_profile / unit for unit in units[:2]]  # the windows holding a soil column
    models = [PetroModel.load(folder / MODEL_FILE) for folder in inverted]
    rock_physics_columns = [
        RockPhysicsColumn.load(folder / ROCK_PHYSICS_FILE) for folder in inverted
    ]

    product = petro_sections(petro_profile)

    sizes = (SECTION_ELEVATION_COUNT, SECTION_POSITION_COUNT)
    assert _same(product.soils, petro_grid(section, False, length, *sizes))
    assert _same(product.soils_smoothed, petro_grid(section, True, length, *sizes))
    assert (
        set(product.rock_physics) == set(product.rock_physics_smoothed) == set(ROCK_PHYSICS_FIELDS)
    )
    for quantity in ROCK_PHYSICS_FIELDS:
        plain = rock_physics_grid(models, rock_physics_columns, quantity, False, length, *sizes)
        smoothed = rock_physics_grid(models, rock_physics_columns, quantity, True, length, *sizes)
        assert _same(product.rock_physics[quantity], plain)
        assert _same(product.rock_physics_smoothed[quantity], smoothed)
    run = _copy(petro_profile, tmp_path)
    save_product(run, product)
    assert _same(load_product(run, PetroSections), product)


def test_the_comparison_holds_the_model_each_windows_coverage_and_the_curves(
    petro_profile: Path, tmp_path: Path
) -> None:
    units = window_folders(petro_profile)

    product = petro_comparison(petro_profile, CARD)

    assert product.card is not None and product.card.name == GRAND_EST
    assert _same(product.card, CARD)
    assert product.coverage == {
        unit: range_gaps(CARD, load_mode_0(petro_profile / unit)) for unit in units
    }
    assert _same(product.comparison, petro.comparison_grids(petro_profile, units))
    run = _copy(petro_profile, tmp_path)
    save_product(run, product)
    assert _same(load_product(run, PetroComparison), product)


def test_a_profile_whose_soil_columns_all_failed_still_says_each_windows_coverage(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    units = window_folders(run)
    # The third window's mode 0 from 30 Hz: past where the model needs a curve to start.
    folder = run / units[2]
    (picked,) = [curve for curve in load_curves(folder) if curve.mode == MODE_0]
    late = picked.frequencies_hz >= 30.0
    save_pick(
        folder,
        load_image(folder),
        picked.replace(
            frequencies_hz=picked.frequencies_hz[late],
            velocities_m_per_s=picked.velocities_m_per_s[late],
            velocity_stds_m_per_s=None
            if picked.velocity_stds_m_per_s is None
            else picked.velocity_stds_m_per_s[late],
        ),
    )

    # No window holds a soil column, as after each failed.
    product = petro_comparison(run, CARD)

    assert product.comparison is None and set(product.coverage) == set(units)
    assert product.coverage[units[2]] == ("starts_late",)
    assert product.coverage[units[0]] == ()
    # Saved, it is read back though no window holds a soil column.
    save_product(run, product)
    loaded = load_product(run, PetroComparison)
    assert loaded is not None and loaded.coverage == product.coverage


def test_a_window_without_mode_0_has_no_coverage(profile: Path, tmp_path: Path) -> None:
    run = _copy(profile, tmp_path)
    units = window_folders(run)
    (run / units[1] / CURVES_FILE).unlink()

    coverage = silex_model_coverage(run, CARD)

    assert set(coverage) == {units[0], units[2]}
    assert all(gaps == range_gaps(CARD, load_mode_0(run / unit)) for unit, gaps in coverage.items())


def test_the_petro_figures_are_drawn_from_the_products_alone(
    petro_profile: Path, tmp_path: Path
) -> None:
    sections, comparison = petro_sections(petro_profile), petro_comparison(petro_profile, CARD)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    save_petro_figures(elsewhere, sections)
    save_petro_comparison(elsewhere, comparison)

    assert {path.name for path in elsewhere.iterdir()} == {
        petro.SECTION_FIGURE,
        smoothed_name(petro.SECTION_FIGURE),
        petro.ROCK_PHYSICS_FIGURE,
        smoothed_name(petro.ROCK_PHYSICS_FIGURE),
        f"{petro.COMPARISON_STEM}.png",
        f"{petro.COMPARISON_STEM}_wavelength.png",
    }
    assert all(path.name.startswith(RUN_FIGURE_PREFIXES) for path in elsewhere.iterdir())
    # One soil column left: the figures from before removed, none drawn.
    run = _copy(petro_profile, tmp_path)
    save_petro_figures(run, sections)
    _set_aside(run / window_folders(run)[1], tmp_path / "aside", "petro_inversion")
    fewer = petro_sections(run)
    assert fewer.soils is None and fewer.rock_physics == {}
    save_petro_figures(run, fewer)
    save_petro_comparison(run, petro_comparison(run, CARD))
    assert not any(run.glob("PetroInversion_*.png"))


def test_the_profile_is_saved_once_until_its_windows_change(
    petro_profile: Path, tmp_path: Path
) -> None:
    run = _copy(petro_profile, tmp_path)

    assert save_profile_products(run, MODEL_DIR) == PRODUCTS

    assert save_profile_products(run) == () and save_profile_products(run, MODEL_DIR) == ()
    assert unsaved(run) == ()


def test_a_pick_saves_again_what_is_made_of_the_picks(petro_profile: Path, tmp_path: Path) -> None:
    run = _copy(petro_profile, tmp_path)
    save_profile_products(run, MODEL_DIR)

    # Picked again in the window not inverted.
    _picked_as(run / window_folders(run)[2], MODE_0)

    assert unsaved(run) == (PseudoSections, InversionComparisons, PetroComparison)
    assert save_profile_products(run) == (PseudoSections, InversionComparisons, PetroComparison)
    # With the model it was saved with.
    comparison = load_product(run, PetroComparison)
    assert comparison is not None and comparison.card is not None
    assert comparison.card.name == GRAND_EST


def test_a_soil_column_set_aside_then_put_back_is_saved_again_each_time(
    petro_profile: Path, tmp_path: Path
) -> None:
    run = _copy(petro_profile, tmp_path)
    save_profile_products(run, MODEL_DIR)
    unit = window_folders(run)[0]

    set_aside(run / unit, "petro_inversion")

    assert unsaved(run) == (PetroSections, PetroComparison)
    assert save_profile_products(run) == (PetroSections, PetroComparison)
    fewer = load_product(run, PetroSections)
    assert fewer is not None and fewer.soils is None
    # Put back as they were, their times kept: the profile made of them again.
    (aside,) = (run / unit / REPLACED_FOLDER).iterdir()
    for path in aside.iterdir():
        shutil.move(path, run / unit / path.name)
    assert unsaved(run) == (PetroSections, PetroComparison)
    assert save_profile_products(run) == (PetroSections, PetroComparison)
    again = load_product(run, PetroSections)
    assert again is not None and again.soils is not None


def test_another_silex_model_saves_the_comparison_again(
    petro_profile: Path, site_model: Path, tmp_path: Path
) -> None:
    run = _copy(petro_profile, tmp_path)
    save_profile_products(run, MODEL_DIR)

    assert save_profile_products(run, site_model) == (PetroComparison,)

    comparison = load_product(run, PetroComparison)
    # A site's own model, bundled nowhere: what it was trained on known, and so its coverage.
    assert comparison is not None and comparison.card is not None
    assert comparison.card.name == site_model.name == "own_model"
    assert comparison.coverage == {
        unit: range_gaps(CARD, load_mode_0(run / unit)) for unit in window_folders(run)
    }
    # Saved with it, the comparison is made again with it, its folder not given.
    _picked_as(run / window_folders(run)[2], MODE_0)
    assert save_profile_products(run) == (PseudoSections, InversionComparisons, PetroComparison)
    again = load_product(run, PetroComparison)
    assert again is not None and again.card is not None and again.card.name == "own_model"


def test_a_model_that_is_refused_saves_nothing(
    petro_profile: Path, site_model: Path, tmp_path: Path
) -> None:
    run = _copy(petro_profile, tmp_path)
    (site_model / NETWORK_FILE).unlink()

    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        save_profile_products(run, site_model)
    with pytest.raises(ValueError, match=rf"{NETWORK_FILE} is missing"):
        measure_run(run, tmp_path / "records", site_model)

    assert unsaved(run) == PRODUCTS


def _another_form(path: Path) -> None:
    """File `path` as another sigpipe would have saved it: with a field this one does not know."""
    if path.suffix == ".hdf5":
        with h5py.File(path, "a") as file:
            file.attrs["gone"] = json.dumps(1)
    else:
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "gone": 1}), encoding="utf-8")


def test_a_profile_saved_in_a_form_this_sigpipe_cannot_read_is_saved_again(
    petro_profile: Path, tmp_path: Path
) -> None:
    run = _copy(petro_profile, tmp_path)
    save_profile_products(run, MODEL_DIR)

    for kind in (PseudoSections, PetroComparison):
        _another_form(run / kind.FILE)

    assert unsaved(run) == (PseudoSections, PetroComparison)
    # As a pick saves it: the comparison's Silex model unknown, it waits for one.
    assert save_profile_products(run) == (PseudoSections,)
    # As the Measure job saves it, with the model.
    assert save_profile_products(run, MODEL_DIR) == (PetroComparison,)
    assert unsaved(run) == ()


def test_a_run_from_before_is_measured_into_its_products(
    petro_profile: Path, records_folder: Path, tmp_path: Path
) -> None:
    run = _copy(petro_profile, tmp_path)
    save_profile_products(run, MODEL_DIR)
    saved = {kind: load_product(run, kind) for kind in PRODUCTS}
    for kind in PRODUCTS:
        (run / kind.FILE).unlink()
    assert unsaved(run) == PRODUCTS

    measure_run(run, records_folder / "shots", MODEL_DIR)

    assert unsaved(run) == ()
    assert all(_same(load_product(run, kind), saved[kind]) for kind in PRODUCTS)
    assert (run / SECTION_FIGURE).exists() and (run / petro.SECTION_FIGURE).exists()


def test_the_figures_of_the_products_saved_are_drawn_one_failing_left_out(
    profile: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    run = _copy(profile, tmp_path)
    # No soil column: nothing of the Silex model to save.
    saved = save_profile_products(run)
    assert saved == (PseudoSections, InversionSection, InversionComparisons)

    def fail(*_: object) -> None:
        raise RuntimeError("no figure")

    monkeypatch.setattr(profile_products, "save_section", fail)
    with caplog.at_level(logging.ERROR):
        save_profile_figures(run, saved)

    assert (run / f"{PICKS_FIGURE_STEM}_rayleigh_0.png").exists()
    assert (run / f"{COMPARISON_STEM}_rayleigh_0.png").exists()
    assert not (run / SECTION_FIGURE).exists() and "no figure" in caplog.text


def _chains_as_pac_answered(folder: Path) -> Chains:
    """Window folder `folder`'s chains as PAC's inversion_chains answered them from its files,
    before they were saved (masw.io.quality.inversion's _series, _traces and _marginals)."""
    result = load_result(folder)
    assert result is not None
    path = folder / RESULT_FILE
    watched = ModelReport.load(report_path(path)).inversion.watched_series if reported(path) else ()
    series = chain_series(result, watched)
    chain_count = result.kept_models.chain_count

    def chains(values: np.ndarray) -> np.ndarray:
        per_chain = values.size // chain_count
        return np.asarray(values[: per_chain * chain_count], dtype=float).reshape(chain_count, -1)

    traces = []
    for name, values in series.items():
        each = chains(values)
        step = max(1, -(-each.shape[1] // 400))
        kept = tuple(tuple(round(float(v), 3) for v in chain[::step]) for chain in each)
        traces.append(ChainTraces(parameter=name, sample_step=step, values=kept))
    marginals = [
        Marginal(
            parameter=name,
            min_value=low,
            max_value=high,
            counts=tuple(
                tuple(int(count) for count in np.histogram(chain, bins=40, range=(low, high))[0])
                for chain in chains(series[name])
            ),
        )
        for name, (low, high) in series_priors(result.prior, series).items()
        if high > low
    ]
    return Chains(
        traces=tuple(sorted(traces, key=lambda one: series_order(one.parameter))),
        marginals=tuple(sorted(marginals, key=lambda one: series_order(one.parameter))),
    )


def test_a_windows_chains_are_saved_with_its_inversion_as_pac_answered_them(profile: Path) -> None:
    for unit in window_folders(profile)[:2]:
        folder = profile / unit

        chains = load_chains(folder)

        assert chains is not None and chains == _chains_as_pac_answered(folder)
        # Vs at the depths watched among them, each trace kept short.
        assert any(trace.parameter.startswith(DEPTH_SERIES_PREFIX) for trace in chains.traces)
        assert all(
            len(one) <= MAX_TRACE_SAMPLE_COUNT for trace in chains.traces for one in trace.values
        )


def test_an_inversions_report_says_where_each_series_samples_lie(profile: Path) -> None:
    for unit in window_folders(profile)[:2]:
        folder = profile / unit
        result = load_result(folder)
        assert reported(folder / RESULT_FILE) and result is not None
        report = ModelReport.load(report_path(folder / RESULT_FILE))
        series = chain_series(result, report.inversion.watched_series)

        # Each series' 10th, 50th and 90th percentiles over every chain, as PAC's inversion card
        # read them from the samples (masw.io.quality.inversion's _rows): one per series measured.
        assert report.inversion.percentiles == {
            name: tuple(round(float(one), 3) for one in np.percentile(values, [10, 50, 90]))
            for name, values in series.items()
        }
        assert report.inversion.percentiles.keys() == report.inversion.rhats.keys()


def test_a_windows_chains_are_none_once_its_result_is_written_again(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    folder = run / window_folders(run)[0]
    result = folder / RESULT_FILE

    result.write_bytes(result.read_bytes())

    assert load_chains(folder) is None


def test_a_windows_chains_saved_in_a_form_this_sigpipe_cannot_read_are_measured_again(
    profile: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    folder = run / window_folders(run)[0]

    _another_form(folder / CHAINS_FILE)

    assert load_chains(folder) is None
    assert unmeasured(run) == (folder / RESULT_FILE,)


def test_an_inversion_from_before_its_chains_is_measured_into_them(
    profile: Path, records_folder: Path, tmp_path: Path
) -> None:
    run = _copy(profile, tmp_path)
    inverted = [run / unit for unit in window_folders(run)[:2]]
    saved = [load_chains(folder) for folder in inverted]
    assert unmeasured(run) == ()
    for folder in inverted:
        (folder / CHAINS_FILE).unlink()

    assert unmeasured(run) == tuple(folder / RESULT_FILE for folder in inverted)
    measure_run(run, records_folder / "shots")

    assert [load_chains(folder) for folder in inverted] == saved
    assert unmeasured(run) == ()


def test_a_product_that_cannot_be_read_is_left_out_of_the_figures(
    profile: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = _copy(profile, tmp_path)
    saved = save_profile_products(run)
    (run / PseudoSections.FILE).write_text("{", encoding="utf-8")

    # Read as not saved, as one whose windows changed since.
    with caplog.at_level(logging.WARNING):
        save_profile_figures(run, saved)

    assert (
        not (run / f"{PICKS_FIGURE_STEM}_rayleigh_0.png").exists()
        and "PseudoSections" in caplog.text
    )
    assert (run / f"{COMPARISON_STEM}_rayleigh_0.png").exists()


def test_two_saves_at_once_leave_the_profile_made_of_the_last_pick(
    profile: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _copy(profile, tmp_path)
    save_profile_products(run)
    building, release = threading.Event(), threading.Event()

    def slow(run_folder: Path) -> PseudoSections:
        made = pseudo_sections(run_folder)
        if not building.is_set():  # the first save, made of the picks before the second
            building.set()
            release.wait(5)
        return made

    monkeypatch.setattr(profile_products, "pseudo_sections", slow)
    _picked_as(run / window_folders(run)[2], MODE_1)
    first = threading.Thread(target=save_profile_products, args=(run,))
    first.start()
    building.wait(5)
    # Picked again while the first save makes the profile of the picks before.
    _picked_as(run / window_folders(run)[1], MODE_1)
    second = threading.Thread(target=save_profile_products, args=(run,))
    second.start()
    second.join(timeout=0.5)  # one that does not wait for the first is done by now
    release.set()
    first.join()
    second.join()

    assert unsaved(run) == ()


def test_two_drawings_at_once_leave_the_figures_of_the_last_save(
    profile: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _copy(profile, tmp_path)
    save_profile_products(run)
    drawing, release = threading.Event(), threading.Event()
    drawn: list[PseudoSections] = []

    def draw(_: Path, product: PseudoSections) -> tuple[Path, ...]:
        if not drawing.is_set():  # the first drawing, of the profile before the second save
            drawing.set()
            release.wait(5)
        drawn.append(product)
        return ()

    monkeypatch.setattr(profile_products, "save_picks_figures", draw)
    first = threading.Thread(target=save_profile_figures, args=(run, [PseudoSections]))
    first.start()
    drawing.wait(5)
    _picked_as(run / window_folders(run)[2], MODE_1)
    second = threading.Thread(target=save_profile_figures, args=(run, save_profile_products(run)))
    second.start()
    second.join(timeout=0.5)  # one that does not wait for the first is done by now
    release.set()
    first.join()
    second.join()

    # The figures drawn last are those of the profile as saved last.
    saved = load_product(run, PseudoSections)
    assert saved is not None and drawn[-1].made_of == saved.made_of
