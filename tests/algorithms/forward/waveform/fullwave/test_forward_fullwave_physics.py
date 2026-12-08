"""The full-wave shots' physics (shots), run by SPECFEM2D (slow; skipped without it), in both
geometries, plane strain under C-PML and under Stacey's condition. A layer over a half-space
images its true mode 0, the column's curve of sigpipe's dispersion forward, wherever three of its
wavelengths fit the spread, and its run neither grows nor changes with a finer, deeper mesh, nor
grows under a gentle hill; a layered run dies away however long. SPECFEM2D is sigpipe's one
waveform forward model, active shots only."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from layered_grounds import layered

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave import mesh, programs, runs, shots
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet, Wavelet
from sigpipe.objects.grounds.velocity_model import VelocityModel

pytestmark = pytest.mark.slow

SAMPLING_FREQUENCY_HZ = 1_000.0
QUALITY_FACTOR = 30.0
WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)
LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
# A thin stiff crust over a soft layer, over a stiffer half-space: the PACo library's line 136's
# ground.
CRUST = layered(
    thicknesses_m=(1.0, 7.5, 1_000.0),
    shear_velocities_m_per_s=(420.0, 190.0, 740.0),
    compressional_velocities_m_per_s=(820.0, 490.0, 2_320.0),
    densities_kg_per_m3=(1_850.0, 1_925.0, 2_070.0),
)
CRUST_WAVELET = BandWavelet(min_frequency_hz=6.6, max_frequency_hz=56.4)
AXISYMMETRIC, PLANE = Specfem2D(geometry="axisymmetric"), Specfem2D(geometry="plane_strain")
STACEY = PLANE.replace(absorbing_boundary="stacey")
SETTINGS = pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE, STACEY], ids=["axisymmetric", "plane_strain", "stacey"]
)


def _named(settings: Specfem2D) -> str:
    """A run's name in the tests' ids: its geometry, or stacey."""
    return "stacey" if settings.absorbing_boundary == "stacey" else settings.geometry


def _bar(
    settings: Specfem2D, axisymmetric: float, plane_strain: float, stacey: float | None = None
) -> float:
    """The geometry's bar where plane strain's differs: its waves and its boundaries' reflections
    spread less in a section (none for its surface waves), so its run falls slower and its mesh's
    PMLs show more. Stacey's where its differs (plane strain's otherwise): its condition, of the
    first order, sends back some of what reaches the mesh's edges aslant, so its far traces hold
    more of their echoes, its run falls slower and a deeper mesh moves its bottom's."""
    if settings.absorbing_boundary == "stacey":
        return plane_strain if stacey is None else stacey
    return axisymmetric if settings.geometry == "axisymmetric" else plane_strain


@pytest.fixture(autouse=True)
def _cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs kept in tmp_path; skipped where SPECFEM2D is not found."""
    try:
        programs.find_programs()
    except programs.ProgramsMissing:
        pytest.skip("SPECFEM2D is not found")
    monkeypatch.setenv(runs.CACHE_VARIABLE, str(tmp_path / "specfem2d"))


def _record(
    ground: VelocityModel,
    receiver_positions_m: np.ndarray,
    source_position_m: float,
    duration_s: float,
    settings: Specfem2D,
) -> np.ndarray:
    """The full-wave record (receivers, samples) of a shot at `source_position_m` over `ground`."""
    (record,) = shots.synthesize_shots(
        ground,
        [source_position_m],
        receiver_positions_m,
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        WAVELET,
        QUALITY_FACTOR,
        [0.0],
        settings,
        quantity="displacement",
    )
    return record


def _ridge_error(
    values: np.ndarray,
    velocities_m_per_s: np.ndarray,
    trace_count: int,
    true_velocities_m_per_s: np.ndarray,
) -> float:
    """The share of the frequencies where `true_velocities_m_per_s` (m/s, NaN elsewhere) hold at
    which the image `values` (frequencies, `velocities_m_per_s`) of `trace_count` traces misses it:
    its slowest interior peak along velocity above the noise floor 2/√trace_count, a person's mode 0
    there, more than 5 % off the truth or none (the yardstick's ridge error)."""
    image = values
    peak = (
        (image[:, 1:-1] > image[:, :-2])
        & (image[:, 1:-1] >= image[:, 2:])
        & (image[:, 1:-1] > 2 / trace_count**0.5)
    )
    slowest_velocities_m_per_s = np.where(
        peak.any(axis=1), velocities_m_per_s[peak.argmax(axis=1) + 1], np.nan
    )
    held = np.isfinite(true_velocities_m_per_s)
    hit = np.abs(slowest_velocities_m_per_s[held] / true_velocities_m_per_s[held] - 1) <= 0.05
    return float(1.0 - hit.mean())


@SETTINGS
def test_a_layer_over_a_half_space_images_its_true_mode_0(
    monkeypatch: pytest.MonkeyPatch, settings: Specfem2D
) -> None:
    receiver_positions_m = np.arange(48) * 1.0
    full = _record(LAYER, receiver_positions_m, -5.0, 1.5, settings)
    frequencies_hz, phase_velocities_m_per_s, energies = phase_shift(
        full,
        SAMPLING_FREQUENCY_HZ,
        receiver_positions_m + 5.0,  # the distances from the shot
        min_frequency_hz=WAVELET.min_frequency_hz,
        max_frequency_hz=WAVELET.max_frequency_hz,
        min_velocity_m_per_s=80.0,
        max_velocity_m_per_s=700.0,
        velocity_count=400,
    )
    (true_velocities_m_per_s,) = mode_velocities(
        LAYER, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    fit = (
        true_velocities_m_per_s / frequencies_hz <= 47.0 / 3
    )  # three wavelengths in the spread: from 14 Hz
    error = _ridge_error(
        np.asarray(energies),
        np.asarray(phase_velocities_m_per_s),
        receiver_positions_m.size,
        np.where(fit, true_velocities_m_per_s, np.nan),
    )
    assert error <= 0.05
    # A finer mesh (8 points a wavelength) twice as deep changes it little.
    monkeypatch.setattr(mesh, "DEPTH_IN_WAVELENGTHS", 2.0)
    finer = _record(
        LAYER, receiver_positions_m, -5.0, 1.5, settings.replace(points_per_wavelength=8.0)
    )
    np.testing.assert_allclose(finer, full, rtol=0, atol=0.1 * np.abs(full).max())
    changes = np.sqrt(((finer - full) ** 2).sum(axis=1) / (full**2).sum(axis=1))
    assert np.median(changes) <= _bar(settings, 0.03, 0.05, 0.15)


@pytest.mark.parametrize(
    ("column", "wavelet", "station_positions_m", "duration_s", "settings"),
    [
        # SPECFEM2D's C-PML as it comes grows here from about 1 s,
        *(
            pytest.param(LAYER.column(0.0), WAVELET, np.arange(5.0, 53.0), 2.0, settings,
                         id=f"layer-{_named(settings)}")
            for settings in (AXISYMMETRIC, PLANE, STACEY)
        ),
        # and here damped for its fastest P wave, from about 2 s.
        *(
            pytest.param(CRUST.column(0.0), CRUST_WAVELET, np.arange(1.0, 33.0), 3.0, settings,
                         id=f"crust-{_named(settings)}")
            for settings in (AXISYMMETRIC, PLANE, STACEY)
        ),
    ],
)  # fmt: skip
def test_a_layered_run_dies_away_however_long(
    column: VelocityModel,
    wavelet: Wavelet,
    station_positions_m: np.ndarray,
    duration_s: float,
    settings: Specfem2D,
) -> None:
    if settings.geometry == "plane_strain":  # its section's stations either way
        station_positions_m = np.concatenate((-station_positions_m[::-1], station_positions_m))
    mesh_of = mesh.side_mesh if settings.geometry == "axisymmetric" else mesh.section_mesh
    run_mesh = mesh_of(
        lambda _: column,
        station_positions_m,
        wavelet.highest_frequency_hz,
        wavelet.min_frequency_hz,
    )
    (record,) = runs.simulate(
        [
            runs.prepare(
                run_mesh,
                station_positions_m,
                wavelet,
                QUALITY_FACTOR,
                SAMPLING_FREQUENCY_HZ,
                duration_s,
                settings,
            )
        ]
    )
    rms_values = [
        np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)
    ]
    assert all(later < earlier for earlier, later in itertools.pairwise(rms_values[3:]))
    assert rms_values[-1] < _bar(settings, 1e-3, 2e-3, 1.5e-2) * rms_values[0]


def _hill(r: float) -> VelocityModel:
    """LAYER under a hill 2 m high 20 m along r from the shot, 8 m wide (its slopes 0.21 at most):
    each column's layers from its own surface."""
    column = LAYER.column(r)
    return column.replace(
        position=column.position.replace(z_m=2.0 * np.exp(-(((r - 20.0) / 8.0) ** 2)))
    )


@SETTINGS
def test_a_run_under_a_gentle_hill_dies_away(settings: Specfem2D) -> None:
    station_positions_m = np.arange(5.0, 53.0)
    if settings.geometry == "plane_strain":  # its section's stations either way
        station_positions_m = np.concatenate((-station_positions_m[::-1], station_positions_m))
    mesh_of = mesh.side_mesh if settings.geometry == "axisymmetric" else mesh.section_mesh
    run_mesh = mesh_of(
        _hill, station_positions_m, WAVELET.highest_frequency_hz, WAVELET.min_frequency_hz
    )
    (record,) = runs.simulate(
        [
            runs.prepare(
                run_mesh,
                station_positions_m,
                WAVELET,
                QUALITY_FACTOR,
                SAMPLING_FREQUENCY_HZ,
                2.0,
                settings,
            )
        ]
    )
    rms_values = [
        np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)
    ]
    assert all(later < earlier for earlier, later in itertools.pairwise(rms_values[3:]))
    assert rms_values[-1] < _bar(settings, 1e-3, 2e-3, 1.5e-2) * rms_values[0]
