"""The full-wave shots' physics (shots), run by SPECFEM2D (slow; skipped without it), in both
geometries, plane strain under C-PML (meshed free-form and in rows) and under Stacey's condition
(on the profile drawn as a model, its edges on the model's sides).
A layer over a half-space images, in an elastic run, its true mode 0, the column's curve of
sigpipe's dispersion forward (exact there; Q's effect is PACo's), wherever three of its
wavelengths fit the spread, and its run neither grows nor changes with a finer, deeper mesh made
the same way, nor grows under a gentle hill; a layered run dies away however long. SPECFEM2D is
sigpipe's one waveform forward model, active shots only."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from layered_grounds import layered
from ridges import MODE_0_TOLERANCE, ridge_error
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave import mesh, runs, shots
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet, Sinusoid, Wavelet
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround, Interface, Layer, ModeledGround
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityModel

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("specfem2d_cache")]

SAMPLING_FREQUENCY_HZ = 1_000.0
QUALITY_FACTOR = 30.0
WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)
LAYER = layered(
    thicknesses_m=(5.0, 1_000.0),
    shear_velocities_m_per_s=(150.0, 450.0),
    compressional_velocities_m_per_s=(300.0, 900.0),
    densities_kg_per_m3=(1_800.0, 2_000.0),
)
# A thin stiff crust over a soft layer, over a stiffer half-space: the PACo library's profile 136's
# ground.
CRUST = layered(
    thicknesses_m=(1.0, 7.5, 1_000.0),
    shear_velocities_m_per_s=(420.0, 190.0, 740.0),
    compressional_velocities_m_per_s=(820.0, 490.0, 2_320.0),
    densities_kg_per_m3=(1_850.0, 1_925.0, 2_070.0),
)
CRUST_WAVELET = BandWavelet(min_frequency_hz=6.6, max_frequency_hz=56.4)
# LAYER's layer and half-space as a drawing's layers.
LAYER_PARTS = tuple(
    Layer(
        name=name,
        material=Elastic(
            shear_velocity_m_per_s=LAYER.shear_velocities_m_per_s[i],
            compressional_velocity_m_per_s=LAYER.compressional_velocities_m_per_s[i],
            density_kg_per_m3=LAYER.densities_kg_per_m3[i],  # pyright: ignore[reportOptionalSubscript]
        ),
    )
    for i, name in enumerate(("soft", "rock"))
)

# A soft thick layer over a stiffer half-space: the ground right of the fault, a strong contrast
# with LAYER's.
SOFT = layered(
    thicknesses_m=(12.0, 1_000.0),
    shear_velocities_m_per_s=(110.0, 600.0),
    compressional_velocities_m_per_s=(220.0, 1_200.0),
    densities_kg_per_m3=(1_700.0, 2_100.0),
)
STACEY = PLANE_STRAIN.replace(absorbing_boundary="stacey")
SETTINGS = pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE_STRAIN, STACEY], ids=["axisymmetric", "plane_strain", "stacey"]
)
# Plane strain meshed in rows (an axisymmetric run is meshed free-form).
IN_ROWS = PLANE_STRAIN.replace(meshing="rows")


def _named(settings: Specfem2D) -> str:
    """A run's name in the tests' ids: its geometry, or stacey, then _rows for a mesh in rows."""
    name = "stacey" if settings.absorbing_boundary == "stacey" else settings.geometry
    return f"{name}_rows" if settings.meshing == "rows" else name


# The three runs, and plane strain meshed in rows.
MESHES = pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE_STRAIN, STACEY, IN_ROWS], ids=_named
)


def _bar(
    settings: Specfem2D, axisymmetric: float, plane_strain: float, stacey: float | None = None
) -> float:
    """The geometry's bar where plane strain's differs: its waves and its boundaries' reflections
    spread less in a section (none for its surface waves), so its run falls slower, its mesh's
    PMLs show more, and its far traces weigh as its near ones in an image, whose sidelobes stand
    higher. Stacey's where its differs (plane strain's otherwise): its condition, of the first
    order, sends back some of what reaches the mesh's edges aslant, so its run falls slower."""
    if settings.absorbing_boundary == "stacey":
        return plane_strain if stacey is None else stacey
    return axisymmetric if settings.geometry == "axisymmetric" else plane_strain


def _record(
    ground: ModeledGround,
    receiver_positions_m: np.ndarray,
    source_position_m: float,
    duration_s: float,
    settings: Specfem2D,
    quality_factor: float | None = QUALITY_FACTOR,
) -> np.ndarray:
    """The full-wave record (receivers, samples) of a shot at `source_position_m` over `ground`,
    its waves damped by `quality_factor` (None: elastic)."""
    (record,), _ = shots.synthesize_shots(
        ground,
        [source_position_m],
        [0.0],
        receiver_positions_m,
        np.zeros(len(receiver_positions_m)),
        SAMPLING_FREQUENCY_HZ,
        duration_s,
        WAVELET,
        quality_factor,
        [0.0],
        settings,
        quantity="displacement",
    )
    return record


def _profile_ground(settings: Specfem2D, folder: Path) -> ModeledGround:
    """The ground of the profile of a shot at x = -5 m and receivers at x = 0 to 47 m: LAYER; under
    Stacey's condition, whose edges reflect where they stand, LAYER drawn as the profile's model,
    framed 20 m past its shot and its last receiver (its background, none, read from `folder`):
    its edges on the model's sides, which a finer mesh does not move."""
    if settings.absorbing_boundary != "stacey":
        return LAYER
    return drawn_ground(
        Drawing(
            span_m=(-25.0, 67.0),
            depth_m=25.0,
            cell_m=(1.0, 0.5),
            interfaces=(Interface(points_m=((-25.0, 5.0), (67.0, 5.0))),),
            layers=LAYER_PARTS,
        ),
        folder,
    )


@MESHES
def test_a_layer_over_a_half_space_images_its_true_mode_0(
    settings: Specfem2D, tmp_path: Path
) -> None:
    # Elastic, the dispersion forward is exact: the ridge is within MODE_0_TOLERANCE of it at each
    # frequency three wavelengths fit (ridges.py: the numbers it was set by), at most 5 % of them
    # missing in any geometry. Measured: none axisymmetric; 2 of the 55 (3.6 %) in plane strain (in
    # rows too) and under Stacey's condition, where a sidelobe clears the picker's floor.
    receiver_positions_m = np.arange(48) * 1.0
    full = _record(
        _profile_ground(settings, tmp_path),
        receiver_positions_m,
        -5.0,
        1.5,
        settings,
        quality_factor=None,
    )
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
    error = ridge_error(
        np.asarray(energies),
        np.asarray(phase_velocities_m_per_s),
        receiver_positions_m.size,
        np.where(fit, true_velocities_m_per_s, np.nan),
        MODE_0_TOLERANCE,
    )
    assert fit.sum() == 55 and error <= 0.05


@MESHES
def test_a_finer_deeper_mesh_changes_a_layers_run_little(
    monkeypatch: pytest.MonkeyPatch, settings: Specfem2D, tmp_path: Path
) -> None:
    # A finer mesh (8 points a wavelength) twice as deep, made the same way, changes it little:
    # the run as it is run, attenuated (Q 30).
    receiver_positions_m = np.arange(48) * 1.0
    ground = _profile_ground(settings, tmp_path)
    full = _record(ground, receiver_positions_m, -5.0, 1.5, settings)
    monkeypatch.setattr(mesh, "DEPTH_IN_WAVELENGTHS", 2.0)
    finer = _record(
        ground, receiver_positions_m, -5.0, 1.5, settings.replace(points_per_wavelength=8.0)
    )
    np.testing.assert_allclose(finer, full, rtol=0, atol=0.1 * np.abs(full).max())
    changes = np.sqrt(((finer - full) ** 2).sum(axis=1) / (full**2).sum(axis=1))
    assert np.median(changes) <= _bar(settings, 0.03, 0.05)


@pytest.mark.parametrize(
    ("column", "wavelet", "station_positions_m", "duration_s", "settings"),
    [
        # SPECFEM2D's C-PML as it comes grows here from about 1 s,
        *(
            pytest.param(LAYER.column(0.0), WAVELET, np.arange(5.0, 53.0), 2.0, settings,
                         id=f"layer-{_named(settings)}")
            for settings in (AXISYMMETRIC, PLANE_STRAIN, STACEY, IN_ROWS)
        ),
        # and here damped for its fastest P wave, from about 2 s.
        *(
            pytest.param(CRUST.column(0.0), CRUST_WAVELET, np.arange(1.0, 33.0), 3.0, settings,
                         id=f"crust-{_named(settings)}")
            for settings in (AXISYMMETRIC, PLANE_STRAIN, STACEY, IN_ROWS)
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
    places = (
        column,
        0.0,
        0.0,
        station_positions_m,
        np.zeros(len(station_positions_m)),
        wavelet.highest_frequency_hz,
        wavelet.min_frequency_hz,
    )
    run_mesh = (
        mesh.side_mesh(*places)
        if settings.geometry == "axisymmetric"
        else mesh.section_mesh(*places, meshing=settings.meshing)
    )
    (record,) = runs.simulate(
        [
            runs.prepare(
                run_mesh,
                0.0,
                station_positions_m,
                np.zeros(station_positions_m.size),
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


def test_a_sinusoids_run_holds_and_dies_away() -> None:
    # A sinusoid of 20 Hz, 3 cycles: its band (13 to 27 Hz) in LAYER's surface waves, its run
    # neither growing nor ringing on.
    sinusoid = Sinusoid(frequency_hz=20.0, cycle_count=3.0)
    (record,), _ = shots.synthesize_shots(
        LAYER,
        [-5.0],
        [0.0],
        np.arange(48) * 1.0,
        np.zeros(48),
        SAMPLING_FREQUENCY_HZ,
        1.5,
        sinusoid,
        QUALITY_FACTOR,
        [0.0],
        AXISYMMETRIC,
        quantity="displacement",
    )
    assert np.isfinite(record).all()
    rms_values = [
        np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)
    ]
    assert all(later < earlier for earlier, later in itertools.pairwise(rms_values[3:]))
    assert rms_values[-1] < 1e-3 * max(rms_values)
    frequencies_hz = np.fft.rfftfreq(record.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
    spectrum = np.abs(np.fft.rfft(record, axis=1)).sum(axis=0)
    assert sinusoid.min_frequency_hz < frequencies_hz[np.argmax(spectrum)] < 25.0


@pytest.mark.parametrize("settings", [AXISYMMETRIC, PLANE_STRAIN], ids=["axisymmetric", "plane"])
def test_a_buried_shot_recorded_in_a_borehole_runs_and_holds(settings: Specfem2D) -> None:
    # A shot 2 m down, 5 m before a profile on the surface, one of its receivers (at 12 m) 8 m down
    # in a borehole, 3 m into the half-space; a band of 10 to 30 Hz, the layer's surface waves 5 to
    # 20 m long: the run falls away without ringing on, and the borehole reads its waves far
    # weaker than its neighbours on the surface.
    receiver_positions_m = np.arange(24) * 1.0
    receiver_depths_m = np.zeros(24)
    receiver_depths_m[12] = 8.0
    (record,), _ = shots.synthesize_shots(
        LAYER, [-5.0], [2.0], receiver_positions_m, receiver_depths_m, SAMPLING_FREQUENCY_HZ, 1.0,
        BandWavelet(min_frequency_hz=10.0, max_frequency_hz=30.0), QUALITY_FACTOR, [0.0],
        settings, quantity="displacement",
    )  # fmt: skip
    assert np.isfinite(record).all()
    rms_values = [
        np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)
    ]
    assert all(later < earlier for earlier, later in itertools.pairwise(rms_values[3:]))
    assert rms_values[-1] < 2e-2 * max(rms_values)
    peaks = np.abs(record).max(axis=1)
    assert peaks[12] < 0.25 * min(peaks[11], peaks[13])


def _hill(folder: Path) -> DrawnGround:
    """LAYER under a hill 2 m high 20 m along x from the shot at x = 0, 8 m wide (its slopes 0.21
    at most), drawn (its background, none, read from `folder`): its surface smooth, the
    layer's base 5 m under it."""
    x_m = np.arange(-120.0, 141.0, 2.0)
    depths_m = 2.0 - 2.0 * np.exp(-(((x_m - 20.0) / 8.0) ** 2))  # below the section's top
    return drawn_ground(
        Drawing(
            span_m=(-120.0, 140.0),
            depth_m=200.0,
            cell_m=(1.0, 0.5),
            interfaces=(
                Interface(
                    points_m=tuple(zip(x_m.tolist(), (depths_m + 5.0).tolist(), strict=True)),
                    smooth=True,
                ),
            ),
            layers=LAYER_PARTS,
            surface=Interface(
                points_m=tuple(zip(x_m.tolist(), depths_m.tolist(), strict=True)), smooth=True
            ),
        ),
        folder,
    )


@SETTINGS
def test_a_run_under_a_gentle_hill_dies_away(settings: Specfem2D, tmp_path: Path) -> None:
    station_positions_m = np.arange(5.0, 53.0)
    if settings.geometry == "plane_strain":  # its section's stations either way
        station_positions_m = np.concatenate((-station_positions_m[::-1], station_positions_m))
    mesh_of = mesh.side_mesh if settings.geometry == "axisymmetric" else mesh.section_mesh
    run_mesh = mesh_of(
        _hill(tmp_path),
        0.0,
        0.0,
        station_positions_m,
        np.zeros(len(station_positions_m)),
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )
    (record,) = runs.simulate(
        [
            runs.prepare(
                run_mesh,
                0.0,
                station_positions_m,
                np.zeros(station_positions_m.size),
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


@pytest.mark.parametrize("settings", [PLANE_STRAIN, IN_ROWS], ids=_named)
def test_a_fault_shot_runs_on_the_mesh_that_follows_it(settings: Specfem2D) -> None:
    # LAYER left of a fault at x = 45 m, SOFT right of it (its interfaces 5 and 12 m down: a step
    # of 7 m across it), the shot at x = -5 m, 48 receivers at x = 0 to 47 m. The mesh follows the
    # fault and each side's interface: the run does not blow up, and the receivers 31 m and less
    # from the shot, the fault 14 m from the last of them, image the left column's true mode 0 as
    # a layer's run does (MODE_0_TOLERANCE of it at each frequency three wavelengths fit in their
    # 31 m, at most 10 % of them missing: the fault's echo reaches them).
    ground = ProfileGround(
        change=LateralChange.FAULT,
        left=LAYER.column(0.0),
        right=SOFT.column(0.0),
        change_start_m=45.0,
        change_end_m=45.0,
    )
    receiver_positions_m = np.arange(48) * 1.0
    (record,), _ = shots.synthesize_shots(
        ground,
        [-5.0],
        [0.0],
        receiver_positions_m,
        np.zeros(len(receiver_positions_m)),
        SAMPLING_FREQUENCY_HZ,
        1.0,
        WAVELET,
        None,
        [0.0],
        settings,
        quantity="displacement",
    )
    assert np.isfinite(record).all()
    rms_values = [
        np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)
    ]
    # Not a blow-up: the waves slow in SOFT still ring, but die away from the third tenth on.
    assert all(later < earlier for earlier, later in itertools.pairwise(rms_values[2:]))
    assert rms_values[-1] < 0.25 * max(rms_values)
    near = slice(0, 32)
    frequencies_hz, phase_velocities_m_per_s, energies = phase_shift(
        record[near],
        SAMPLING_FREQUENCY_HZ,
        receiver_positions_m[near] + 5.0,
        min_frequency_hz=WAVELET.min_frequency_hz,
        max_frequency_hz=WAVELET.max_frequency_hz,
        min_velocity_m_per_s=80.0,
        max_velocity_m_per_s=700.0,
        velocity_count=400,
    )
    (true_velocities_m_per_s,) = mode_velocities(
        LAYER, frequencies_hz, wave_type="rayleigh", velocity_type="phase", mode_count=1
    )
    fit = true_velocities_m_per_s / frequencies_hz <= 31.0 / 3
    error = ridge_error(
        np.asarray(energies),
        np.asarray(phase_velocities_m_per_s),
        32,
        np.where(fit, true_velocities_m_per_s, np.nan),
        MODE_0_TOLERANCE,
    )
    assert fit.sum() > 30 and error <= 0.1
