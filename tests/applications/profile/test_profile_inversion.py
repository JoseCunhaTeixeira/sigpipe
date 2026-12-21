"""A profile's seismic inversion: every window's chains sharing the workers, each window's files
replacing its older ones only once its inversion succeeded, of the curves it holds then."""

import threading
from pathlib import Path

import numpy as np
import pytest

from sigpipe.applications.profile.folder import REPLACED_FOLDER
from sigpipe.applications.profile.inversion import (
    RESULT_FILE,
    invert_profile,
    invert_window,
    load_chains,
    load_result,
    load_section_left_out,
    save_section_left_out,
)
from sigpipe.applications.profile.manifest import InversionOutcome
from sigpipe.applications.profile.picking import CURVES_FILE, load_curves, save_pick
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
)
from sigpipe.objects.inversion.inversion import FixedLayers, LayerPrior, Sampling
from sigpipe.running.stopping import STAGING
from sigpipe.running.tasks import Stopped

# A layer 1 to 5 m thick over the half-space, each Vs up to 400 m/s; two short chains.
PRIOR = FixedLayers(
    layers=(
        LayerPrior(max_shear_velocity_m_per_s=400.0, max_thickness_m=5.0),
        LayerPrior(max_shear_velocity_m_per_s=400.0, min_thickness_m=None, max_thickness_m=None),
    )
)
SAMPLING = Sampling(iteration_count=1_000, chain_count=2)
FREQUENCIES_HZ = np.arange(10.0, 52.0, 2.0, dtype=np.float32)
VELOCITIES_M_PER_S = np.arange(100.0, 601.0, 2.0, dtype=np.float32)
OLDER = "an older inversion's models"


def _window(run_folder: Path, x: float, mode: int = 0) -> str:
    """A window centred on `x` whose image holds one ridge, picked as mode `mode`, an older
    inversion's result beside it."""
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=x - 6.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=x - 5.5 + k, y_m=0.0, z_m=0.0) for k in range(12)),
    )
    velocities_m_per_s = 210.0 + 190.0 * np.exp(-(FREQUENCIES_HZ - 10.0) / 10.0)
    image = DispersionImage(
        energies=np.exp(
            -(((VELOCITIES_M_PER_S[None, :] - velocities_m_per_s[:, None]) / 15.0) ** 2)
        ).astype(np.float32),
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=VELOCITIES_M_PER_S,
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=acquisition,
        position=acquisition.mid_position_m,
    )
    curve = DispersionCurve(
        frequencies_hz=FREQUENCIES_HZ,
        velocities_m_per_s=velocities_m_per_s.astype(np.float32),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=mode,
        acquisition=acquisition,
        position=acquisition.mid_position_m,
        velocity_stds_m_per_s=np.full(FREQUENCIES_HZ.size, 10.0, dtype=np.float32),
    )
    folder = run_folder / f"xmid_{x:.2f}"
    folder.mkdir(parents=True)
    save_pick(folder, image, curve)
    (folder / RESULT_FILE).write_text(OLDER, encoding="utf-8")
    return folder.name


def _as_it_was(folder: Path) -> bool:
    """Whether window folder `folder` holds its older inversion alone, nothing staged left."""
    return (folder / RESULT_FILE).read_text(encoding="utf-8") == OLDER and not (
        folder / STAGING
    ).exists()


def test_invert_profile_inverts_each_window_and_keeps_a_failing_one_to_itself(
    tmp_path: Path,
) -> None:
    # The second window holds no curve of mode 0, the mode inverted; the last cannot set aside
    # what its new files replace (its replaced/ folder a file).
    units = [_window(tmp_path, x, mode) for x, mode in ((6.0, 0), (8.0, 1), (10.0, 0), (12.0, 0))]
    (tmp_path / units[3] / REPLACED_FOLDER).write_text("not a folder", encoding="utf-8")
    progress: list[tuple[int, int, InversionOutcome]] = []

    outcomes = invert_profile(
        tmp_path,
        units,
        PRIOR,
        SAMPLING,
        (0,),
        workers=2,
        on_window=lambda done, total, outcome: progress.append((done, total, outcome)),
    )

    assert [outcome.unit for outcome in outcomes] == units
    assert [outcome.error_type for outcome in outcomes] == [
        None,
        "ValueError",
        None,
        "NotADirectoryError",
    ]
    # The window holding no curve refused, the other failed.
    assert [outcome.refused for outcome in outcomes] == [False, True, False, False]
    # Each window inverted: its result in place of the older one, which is set aside.
    for outcome in (outcomes[0], outcomes[2]):
        folder = tmp_path / outcome.unit
        assert outcome.duration_s is not None and outcome.duration_s > 0
        result = load_result(folder)
        assert result is not None and [curve.mode for curve in result.observed_curves] == [0]
        assert outcome.aside is not None
        assert (folder / outcome.aside / RESULT_FILE).read_text(encoding="utf-8") == OLDER
        assert not (folder / STAGING).exists()
    # The windows that failed: said so, their files as they were.
    refused, unplaced = outcomes[1], outcomes[3]
    # Said as the window's own, no folder named: the outcome names it.
    assert refused.message == "No curve of mode 0 picked."
    for failed in (refused, unplaced):
        assert failed.traceback and failed.duration_s is None and failed.aside is None
        assert _as_it_was(tmp_path / failed.unit)
    # Each window said as it ended, the refused one first.
    assert [(done, total) for done, total, _ in progress] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert progress[0][2] == refused
    assert {outcome.unit for *_, outcome in progress} == set(units)


def test_a_window_given_its_own_settings_is_inverted_with_them(tmp_path: Path) -> None:
    # The second window's Vs up to 600 m/s and its chains shorter; the first the profile's.
    units = [_window(tmp_path, x) for x in (6.0, 8.0)]
    wider = FixedLayers(
        layers=tuple(layer.replace(max_shear_velocity_m_per_s=600.0) for layer in PRIOR.layers)
    )
    shorter = SAMPLING.replace(iteration_count=500)

    invert_profile(
        tmp_path, units, PRIOR, SAMPLING, (0,), workers=2, own_settings={units[1]: (wider, shorter)}
    )

    first, second = (load_result(tmp_path / unit) for unit in units)
    assert first is not None and (first.prior, first.sampling) == (PRIOR, SAMPLING)
    assert second is not None and (second.prior, second.sampling) == (wider, shorter)


def test_a_window_inverted_again_is_back_in_the_section(tmp_path: Path) -> None:
    # All three left out of the section; the first and the last inverted again, the last failing
    # (no curve of mode 0).
    units = [_window(tmp_path, x, mode) for x, mode in ((6.0, 0), (8.0, 0), (10.0, 1))]
    save_section_left_out(tmp_path, units)

    invert_profile(tmp_path, [units[0], units[2]], PRIOR, SAMPLING, (0,), workers=2)

    assert load_section_left_out(tmp_path) == {units[1], units[2]}


def test_invert_profile_stopped_keeps_the_windows_done(tmp_path: Path) -> None:
    units = [_window(tmp_path, x) for x in (6.0, 8.0, 10.0)]
    stop = threading.Event()

    # Stopped as the first window ends: with one worker, the next is killed or never starts.
    with pytest.raises(Stopped) as stopped:
        invert_profile(
            tmp_path,
            units,
            PRIOR,
            SAMPLING,
            (0,),
            workers=1,
            on_window=lambda *_: stop.set(),  # pyright: ignore[reportUnknownLambdaType]
            stop=stop,
        )

    (done,) = stopped.value.kept  # pyright: ignore[reportGeneralTypeIssues]
    assert isinstance(done, InversionOutcome) and done.error_type is None
    assert done.aside is not None
    result = load_result(tmp_path / done.unit)
    assert result is not None and not (tmp_path / done.unit / STAGING).exists()
    # The others not finished: as they were.
    assert all(_as_it_was(tmp_path / unit) for unit in units if unit != done.unit)


def _faster(folder: Path) -> None:
    """Window folder `folder`'s curves picked again, 5 m/s faster."""
    curves = tuple(
        curve.replace(velocities_m_per_s=curve.velocities_m_per_s + 5.0)
        for curve in load_curves(folder)
    )
    DispersionCurves(curves=curves).save(folder / CURVES_FILE)


def test_a_window_whose_curves_changed_while_it_was_inverted_keeps_what_it_had(
    tmp_path: Path,
) -> None:
    units = [_window(tmp_path, x) for x in (6.0, 8.0)]
    repicked: list[str] = []

    def repick(_done: int, _total: int, outcome: InversionOutcome) -> None:
        # As the first window ends, the other's curve picked again (as a page that lets a pick
        # in while the profile is inverted).
        if not repicked:
            (other,) = set(units) - {outcome.unit}
            _faster(tmp_path / other)
            repicked.append(other)

    outcomes = invert_profile(tmp_path, units, PRIOR, SAMPLING, (0,), workers=1, on_window=repick)

    (changed,) = repicked
    by_unit = {outcome.unit: outcome for outcome in outcomes}
    refused = by_unit.pop(changed)
    assert refused.error_type == "CurvesChanged" and not refused.refused
    assert refused.message == "The window's curves changed during its inversion. Invert it again."
    assert refused.duration_s is None and refused.aside is None
    assert _as_it_was(tmp_path / changed)
    # The other, its curves as they were, inverted.
    ((unit, done),) = by_unit.items()
    assert done.error_type is None and load_result(tmp_path / unit) is not None


def test_a_seeded_profile_is_inverted_the_same_each_time_each_window_its_own_seed(
    tmp_path: Path,
) -> None:
    # Seeded, each window its child seed (SeedSequence(seed).spawn, in the windows' order): a
    # profile inverted twice keeps the same models, a window the models its own seed gives it alone.
    kept: list[list[np.ndarray]] = []
    for run in ("first", "second"):
        run_folder = tmp_path / run
        units = [_window(run_folder, x) for x in (6.0, 8.0)]
        outcomes = invert_profile(run_folder, units, PRIOR, SAMPLING, (0,), workers=2, seed=11)
        assert [outcome.error_type for outcome in outcomes] == [None, None]
        results = [load_result(run_folder / unit) for unit in units]
        kept.append([result.kept_models.shear_velocities_m_per_s for result in results if result])
    first, second = kept
    assert len(first) == len(second) == 2
    for once, again in zip(first, second, strict=True):
        np.testing.assert_array_equal(once, again)
    child = int(np.random.SeedSequence(11).spawn(2)[1].generate_state(1)[0])
    alone = tmp_path / "alone"
    unit = _window(alone, 8.0)
    invert_window(alone / unit, PRIOR, SAMPLING, (0,), seed=child)
    result = load_result(alone / unit)
    assert result is not None
    np.testing.assert_array_equal(result.kept_models.shear_velocities_m_per_s, first[1])


def test_a_profile_given_a_relative_run_folder_is_inverted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its workers start in the run's folder (start_worker): the run's folder given relative to
    # where the caller stands is read from there all the same.
    units = [_window(tmp_path / "run", 6.0)]
    monkeypatch.chdir(tmp_path)

    (outcome,) = invert_profile(Path("run"), units, PRIOR, SAMPLING, (0,), workers=1)

    assert outcome.error_type is None, outcome.message
    assert load_chains(tmp_path / "run" / units[0]) is not None  # saved by its worker
