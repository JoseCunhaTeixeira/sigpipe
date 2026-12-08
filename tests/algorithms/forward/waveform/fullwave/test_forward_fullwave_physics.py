"""The full-wave shots' physics (shots), run by SPECFEM2D (slow; skipped without it), in both
geometries, plane strain under C-PML and under Stacey's condition. A half-space's surface waves
are the modal generator's, phase, near field and damping included: both are the same vertical
point force (its time function the wavelet's causal half-integral), read downward positive; a
layer over a half-space images its true mode 0 wherever three of its wavelengths fit the spread,
its waves the modal mode 0's there, and its run neither grows nor changes with a finer, deeper
mesh, nor grows under a gentle hill. A plane-strain record, its line source turned
into a point source's, is held to the same bars from a wavelength of mode 0 out (the correction's
far field), but where the section shows, and under Stacey's condition where its edges' reflections
show (_bar)."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from layered_grounds import layered
from scipy.signal import butter, hilbert, sosfiltfilt

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.waveform.fullwave import mesh, programs, runs, shots
from sigpipe.algorithms.forward.waveform.modal.modes import attenuated_phase_velocities
from sigpipe.algorithms.forward.waveform.modal.shots import modal_shot
from sigpipe.objects.forward.modeling import ShotContent, Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet, Ricker, Wavelet
from sigpipe.objects.grounds.velocity_model import VelocityModel

pytestmark = pytest.mark.slow

SAMPLING_FREQUENCY_HZ = 1_000.0
QUALITY_FACTOR = 30.0
MODE_0 = ShotContent(quality_factor=QUALITY_FACTOR)  # the modal shot's mode 0 alone
WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)
HALF_SPACE = layered(
    thicknesses_m=(10.0, 1_000.0),
    shear_velocities_m_per_s=(200.0, 200.0),
    compressional_velocities_m_per_s=(400.0, 400.0),
    densities_kg_per_m3=(1_800.0, 1_800.0),
)
LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
# A thin stiff crust over a soft layer, over a stiffer half-space: the PACo library's line 136's
# ground, dry as the generator's first validation ran it (its mesher read the water table's depth,
# not its Vp).
CRUST = layered(
    thicknesses_m=(1.0, 7.5, 1_000.0),
    shear_velocities_m_per_s=(420.0, 190.0, 740.0),
    compressional_velocities_m_per_s=(820.0, 490.0, 2_320.0),
    densities_kg_per_m3=(1_850.0, 1_925.0, 2_070.0),
)
CRUST_WAVELET = BandWavelet(min_frequency_hz=6.6, max_frequency_hz=56.4)
RICKER = Ricker(peak_frequency_hz=20.0)  # its band 9.6 to 32.7 Hz, its top 68 Hz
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
    """The geometry's bar where plane strain's differs: its correction, mode 0's, leaves the higher
    modes √(c_n/c0) times a point source's (mode 1 up to 1.4 times); its waves and its boundaries'
    reflections spread less in a section (none for its surface waves), so its run falls slower and
    its mesh's PMLs show more. Stacey's where its differs (plane strain's otherwise): its condition,
    of the first order, sends back some of what reaches the mesh's edges aslant, so its far traces
    hold more of their echoes, its run falls slower and a deeper mesh moves its bottom's."""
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


def _both(
    ground: VelocityModel,
    x: np.ndarray,
    source_position_m: float,
    duration_s: float,
    settings: Specfem2D,
    wavelet: Wavelet = WAVELET,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The full-wave record, the modal shot's surface waves and their windows."""
    ((full, truth),) = shots.synthesize_shots(
        ground,
        [source_position_m],
        x,
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        wavelet,
        MODE_0,
        [0.0],
        settings,
        quantity="displacement",
    )
    _, modal = modal_shot(
        ground,
        source_position_m,
        x,
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        wavelet,
        MODE_0,
        0.0,
        quantity="displacement",
    )
    return full, modal.surface, truth.surface_window_s


def _min_distance(settings: Specfem2D, ground: VelocityModel, frequency_hz: float) -> float:
    """Where a record is held to the bars (m from the shot): a plane-strain one from a wavelength
    of mode 0 at `frequency_hz` (Hz; attenuated as the records are), past which its correction is a
    point source's to 1 %; an axisymmetric one anywhere."""
    if settings.geometry == "axisymmetric":
        return 0.0
    phase_velocities_m_per_s = attenuated_phase_velocities(
        ground.column(0.0), 0, np.array([frequency_hz]), QUALITY_FACTOR
    )
    return float(phase_velocities_m_per_s[0]) / frequency_hz


def _windowed(traces: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Each trace inside its surface-wave window, a tenth of it tapered on either side."""
    times_s = np.arange(traces.shape[1]) / SAMPLING_FREQUENCY_HZ
    window_starts, window_ends = window[:, :1], window[:, 1:]
    taper_durations_s = 0.1 * (window_ends - window_starts)
    rises = np.clip((times_s - window_starts + taper_durations_s) / taper_durations_s, 0.0, 1.0)
    falls = np.clip((window_ends + taper_durations_s - times_s) / taper_durations_s, 0.0, 1.0)
    return traces * np.sin(0.5 * np.pi * np.minimum(rises, falls)) ** 2


def _blind(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's correlation of first's and second's analytic signals, blind to a constant
    phase, and that phase (degrees, first's ahead of second's)."""
    first_analytic = np.asarray(hilbert(first, axis=1), dtype=np.complex128)
    second_analytic = np.asarray(hilbert(second, axis=1), dtype=np.complex128)
    correlations = (first_analytic * second_analytic.conj()).sum(axis=1)
    correlations /= np.sqrt(
        (np.abs(first_analytic) ** 2).sum(axis=1) * (np.abs(second_analytic) ** 2).sum(axis=1)
    )
    return np.abs(correlations), np.degrees(np.angle(correlations))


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


@pytest.mark.parametrize(
    ("settings", "wavelet", "decay_bar"),
    [
        pytest.param(AXISYMMETRIC, WAVELET, 0.06, id="axisymmetric"),
        pytest.param(PLANE, WAVELET, 0.06, id="plane_strain"),
        pytest.param(STACEY, WAVELET, 0.15, id="stacey"),
        # Its run from its onset. Its waves, at 10 to 33 Hz, decay 7.2 % off the modal ones by
        # 120 m, as a band's there do (7.1 %; 2.9 % at 5 to 50 Hz, weighted to 5 to 15 Hz).
        pytest.param(PLANE, RICKER, 0.08, id="plane_strain-ricker"),
    ],
)
def test_a_half_space_gives_the_modal_surface_waves(
    settings: Specfem2D, wavelet: Wavelet, decay_bar: float
) -> None:
    x = np.arange(1.0, 121.0)
    min_distance_m = _min_distance(settings, HALF_SPACE, wavelet.min_frequency_hz)
    full, modal, window = _both(HALF_SPACE, x, 0.0, 1.2, settings, wavelet)
    full, modal = _windowed(full, window), _windowed(modal, window)
    correlations, phases = _blind(full, modal)
    assert correlations[x >= max(20, min_distance_m)].min() >= _bar(settings, 0.98, 0.98, 0.96)
    assert correlations[x >= max(40, min_distance_m)].min() >= _bar(settings, 0.99, 0.99, 0.96)
    assert np.abs(phases[x >= max(30, min_distance_m)]).max() <= 5  # the same force's
    # Its decay and its damping: the RMS against the 30 m trace's (or the first held), the modal
    # one's; the body waves' near field adds to it before (2.4 times at 1 m), the solids' fit of
    # Q a little after.
    reference_index = int(np.flatnonzero(x >= max(30, min_distance_m))[0])
    rms_values = {
        name: np.sqrt((traces**2).sum(axis=1))
        for name, traces in (("full", full), ("modal", modal))
    }
    decays = (rms_values["full"] / rms_values["full"][reference_index]) / (
        rms_values["modal"] / rms_values["modal"][reference_index]
    )
    assert np.abs(decays[x >= max(10, min_distance_m)] - 1).max() <= decay_bar
    # The phase velocity between 60 and 120 m, against the truth's.
    padded_sample_count = 8 * full.shape[1]
    frequencies_hz = np.fft.rfftfreq(padded_sample_count, 1 / SAMPLING_FREQUENCY_HZ)
    band = (frequencies_hz >= wavelet.min_frequency_hz) & (
        frequencies_hz <= wavelet.max_frequency_hz
    )
    spectra = np.fft.rfft(full[[59, 119]], padded_sample_count, axis=1)[:, band]
    true_phase_velocities_m_per_s = attenuated_phase_velocities(
        HALF_SPACE.column(0.0), 0, frequencies_hz[band], QUALITY_FACTOR
    )
    turned = -np.angle(spectra[1] / spectra[0])  # k·60 m, less whole turns
    turns = np.round(
        (2 * np.pi * frequencies_hz[band] * 60.0 / true_phase_velocities_m_per_s - turned)
        / (2 * np.pi)
    )
    phase_velocities_m_per_s = (
        2 * np.pi * frequencies_hz[band] * 60.0 / (turned + 2 * np.pi * turns)
    )
    assert np.abs(phase_velocities_m_per_s / true_phase_velocities_m_per_s - 1).max() <= 0.015


@SETTINGS
def test_a_layer_over_a_half_space_images_its_true_mode_0(
    monkeypatch: pytest.MonkeyPatch, settings: Specfem2D
) -> None:
    x = np.arange(48) * 1.0
    r = x + 5.0
    full, modal, window = _both(LAYER, x, -5.0, 1.5, settings)
    frequencies_hz, phase_velocities_m_per_s, energies = phase_shift(
        full,
        SAMPLING_FREQUENCY_HZ,
        r,
        min_frequency_hz=WAVELET.min_frequency_hz,
        max_frequency_hz=WAVELET.max_frequency_hz,
        min_velocity_m_per_s=80.0,
        max_velocity_m_per_s=700.0,
        velocity_count=400,
    )
    true_velocities_m_per_s = attenuated_phase_velocities(
        LAYER.column(0.0), 0, frequencies_hz, QUALITY_FACTOR
    )
    fit = (
        true_velocities_m_per_s / frequencies_hz <= 47.0 / 3
    )  # three wavelengths in the spread: from 14 Hz
    error = _ridge_error(
        np.asarray(energies),
        np.asarray(phase_velocities_m_per_s),
        x.size,
        np.where(fit, true_velocities_m_per_s, np.nan),
    )
    assert error <= 0.05
    # There, band by band, its waves are the modal mode 0's, in phase: with its higher modes and
    # body waves, which the modal shot here lacks, and mode 0 excited as the same force excites
    # it (below, the body waves' near field leads).
    # In plane strain mode 1, stronger than a point source's, lowers it where it lives.
    for band, bar in (
        ((12.0, 25.0), 0.9),
        ((25.0, WAVELET.max_frequency_hz), _bar(settings, 0.9, 0.88)),
    ):
        sos = butter(4, band, btype="band", fs=SAMPLING_FREQUENCY_HZ, output="sos")
        correlations, phases = _blind(
            _windowed(sosfiltfilt(sos, full, axis=1), window),
            _windowed(sosfiltfilt(sos, modal, axis=1), window),
        )
        held = r >= _min_distance(settings, LAYER, band[0])
        assert correlations[held].min() >= bar and np.abs(np.median(phases[held])) <= 10
    # A finer mesh (8 points a wavelength) twice as deep changes it little.
    monkeypatch.setattr(mesh, "DEPTH_IN_WAVELENGTHS", 2.0)
    finer, _, _ = _both(LAYER, x, -5.0, 1.5, settings.replace(points_per_wavelength=8.0))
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
        # Its water table from 4.4 m (Vp 1500 m/s there, 7.9 times its Vs): an axisymmetric run
        # grows next to the axis, where the bottom C-PML meets it (refused); with no axis, a
        # plane-strain run dies away.
        *(
            pytest.param(CRUST.column(0.0).with_water_table(4.4), CRUST_WAVELET,
                         np.arange(1.0, 33.0), 3.0, settings, id=f"wet_crust-{_named(settings)}")
            for settings in (PLANE, STACEY)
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
