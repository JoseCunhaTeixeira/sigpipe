"""A drawing of soils, sigpipe's sand and clay over an elastic rock under a sloping water table:
meshed by its jumps, its graded soils by the point, and SPECFEM2D's runs on it (slow; skipped
without it), in both geometries, dying away as a layered run does (the full-wave shots' physics,
test_forward_fullwave_physics); and sand over the rock under a flat water table imaging its true
mode 0, as a layer does there."""

from pathlib import Path

import numpy as np
import pytest
from ridges import MODE_0_TOLERANCE, ridge_error
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.dispersion.imaging.phase_shift import phase_shift
from sigpipe.algorithms.forward.dispersion.seismic import mode_velocities
from sigpipe.algorithms.forward.waveform.fullwave import mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import prepare, simulate
from sigpipe.algorithms.forward.waveform.fullwave.shots import synthesize_shots
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import Drawing, Layer, SectionCurve, WaterTable
from sigpipe.objects.grounds.petro_model import Soil, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic

WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)
# The runs are of a lower band and a table that crosses the sand's base at an angle (14 degrees,
# not the 3 of SOILS' table: a wedge of soil the width of which goes to nothing costs a time step
# a few microseconds long, hours of a run): its elements are larger and its step longer.
RUN_WAVELET = BandWavelet(min_frequency_hz=3.0, max_frequency_hz=20.0)
# Of 9 contacts a grain, 30 % of them non-slipping.
SAND = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
CLAY = Soil(soil=SoilType.CLAY, coordination_number=9.0, non_slipping_fraction=0.3)
ROCK = Elastic(
    shear_velocity_m_per_s=800.0, compressional_velocity_m_per_s=1_800.0, density_kg_per_m3=2_200.0
)
SOILS = Drawing(
    span_m=(-20.0, 80.0),
    depth_m=30.0,
    cell_m=(0.5, 0.25),
    interfaces=(SectionCurve(points_m=((0.0, 4.0),)), SectionCurve(points_m=((0.0, 12.0),))),
    layers=(
        Layer(name="sand", material=SAND),
        Layer(name="clay", material=CLAY),
        Layer(name="rock", material=ROCK),
    ),
    water_table=WaterTable(points_m=((0.0, 2.0), (60.0, 5.0))),
)
RUN_SOILS = SOILS.replace(water_table=WaterTable(points_m=((0.0, 1.0), (20.0, 6.0))))
# The sand 6 m thick over the rock under a flat water table 2 m down: one column all along, the
# sand's Vp from 520 m/s over the table to 1,670 m/s under it. Where three wavelengths fit the
# spread, the table moves its mode 0 from the same sand's dry by 2 % (the median), more than 4 %
# at 14 of the 42 frequencies.
FLAT_SOILS = Drawing(
    span_m=(-20.0, 80.0),
    depth_m=30.0,
    cell_m=(0.5, 0.25),
    interfaces=(SectionCurve(points_m=((0.0, 6.0),)),),
    layers=(Layer(name="sand", material=SAND), Layer(name="rock", material=ROCK)),
    water_table=WaterTable(points_m=((0.0, 2.0),)),
)


def _meshed(
    geometry: str, stations_m: np.ndarray, drawing: Drawing = SOILS, wavelet: BandWavelet = WAVELET
) -> Mesh:
    """The mesh of `shapes` in `geometry` around a shot at x = 20 m, recorded at `stations_m`."""
    ground = drawn_ground(drawing, Path())
    meshed = mesh.side_mesh if geometry == "axisymmetric" else mesh.section_mesh
    return meshed(
        ground,
        20.0,
        0.0,
        stations_m,
        np.zeros(stations_m.size),
        wavelet.highest_frequency_hz,
        wavelet.min_frequency_hz,
    )


@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_soil_drawing_is_meshed_by_its_boundaries_its_graded_soils_by_the_point(
    geometry: str,
) -> None:
    # Its water table, sloping from 2 m down at x = 0 to 5 m at x = 60, is a line of the mesh like
    # the soils' interfaces, the clay's too (no jump of the rock physics there): no element lies
    # across it, each above it dry and under it wet from its edge on it, graded inside by the rock
    # physics at the point. The time step is that of the wedge of sand the table makes where it
    # meets the clay's top (x = 40), a few microseconds.
    run_mesh = _meshed(geometry, np.arange(5.0, 53.0))
    assert 1e-6 < run_mesh.max_time_step_s < 1e-5
    points_m = mesh.gll_points(run_mesh)
    depths_m = -points_m[..., 1]
    table_m = np.interp(20.0 + points_m[..., 0], [0.0, 60.0], [2.0, 5.0])
    above = (depths_m <= table_m + 1e-6).all(axis=(1, 2))
    below = (depths_m >= table_m - 1e-6).all(axis=(1, 2))
    assert (above | below).all()
    # Near the shot, in the sand (flat interface at 4 m), by element: dry above, wet under.
    near = (np.abs(points_m[..., 0]) < 10.0).all(axis=(1, 2)) & (depths_m.max(axis=(1, 2)) <= 4.0)
    dry, wet = near & above, near & below
    assert dry.any() and wet.any()
    compressional_velocities_m_per_s = run_mesh.compressional_velocities_m_per_s
    assert (compressional_velocities_m_per_s[dry] < 1_000.0).all()
    assert (compressional_velocities_m_per_s[wet] > 1_400.0).all()
    # Graded inside an element: where it lies 2 m down at most, the sand's Vs is greater at the
    # deepest of its points than at the shallowest.
    shear_velocities_m_per_s = run_mesh.shear_velocities_m_per_s[dry].reshape(int(dry.sum()), -1)
    held = depths_m[dry].reshape(int(dry.sum()), -1)
    rows = np.arange(held.shape[0])
    shallow = held.max(axis=1) <= 2.0
    assert shallow.any()
    assert (
        shear_velocities_m_per_s[rows, held.argmax(axis=1)][shallow]
        > shear_velocities_m_per_s[rows, held.argmin(axis=1)][shallow]
    ).all()


# The last tenth's RMS over the first's, at most: what the PML's four elements leave of the band's
# lowest waves (a wavelength of 100 m or more against a PML 70 m thick), 2 % axisymmetric as the
# runs measure it (1.2 % with five elements), more in plane strain, whose waves spread less.
@pytest.mark.slow
@pytest.mark.usefixtures("specfem2d_cache")
@pytest.mark.parametrize(
    ("settings", "bar"),
    [(AXISYMMETRIC, 3e-2), (PLANE_STRAIN, 5e-2)],
    ids=["axisymmetric", "plane_strain"],
)
def test_a_soil_drawing_under_a_water_table_runs_and_dies_away(
    settings: Specfem2D, bar: float
) -> None:
    stations_m = np.arange(5.0, 30.0)
    if settings.geometry == "plane_strain":
        stations_m = np.concatenate((-stations_m[::-1], stations_m))
    run_mesh = _meshed(settings.geometry, stations_m, RUN_SOILS, RUN_WAVELET)
    (record,) = simulate(
        [
            prepare(
                run_mesh,
                0.0,
                stations_m,
                np.zeros(stations_m.size),
                RUN_WAVELET,
                30.0,
                1_000.0,
                1.0,
                settings,
            )
        ]
    )
    rms = [np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)]
    # The sand's slow waves ring a little (a tenth may rise a tenth above the one before): from
    # the third tenth on the field stays under its level, and ends far under the first's.
    assert max(rms[3:]) < rms[2]
    assert rms[-1] < bar * rms[0]


def _true_mode_0(drawing: Drawing, frequencies_hz: np.ndarray) -> np.ndarray:
    """The mode 0 (m/s) at `frequencies_hz` of flat `drawing`'s exact column: its soils cut
    finely, dry over the water table and wet under it (drawn_ground's columns)."""
    (velocities_m_per_s,) = mode_velocities(
        drawn_ground(drawing, Path()).column(20.0),
        frequencies_hz,
        wave_type="rayleigh",
        velocity_type="phase",
        mode_count=1,
    )
    return velocities_m_per_s


@pytest.mark.slow
@pytest.mark.usefixtures("specfem2d_cache")
def test_a_soil_drawing_under_a_water_table_images_its_true_mode_0() -> None:
    # Elastic, the dispersion forward of the drawing's exact column is the truth: the ridge is
    # within MODE_0_TOLERANCE of it wherever three wavelengths fit, at most 5 % of them missing, a
    # layer's bar (test_forward_fullwave_physics); and off the same sand's dry curve at a quarter
    # of them at least. Measured: on the wet curve at all 32, off the dry at 15. In plane strain:
    # axisymmetric, SPECFEM2D's C-PML grows on this wet sand (docs/specfem2d.md's Validation).
    stations_m = np.arange(5.0, 53.0)
    (record,), _ = synthesize_shots(
        drawn_ground(FLAT_SOILS, Path()),
        [0.0],
        [0.0],
        stations_m,
        np.zeros(stations_m.size),
        1_000.0,
        1.5,
        WAVELET,
        None,
        [0.0],
        PLANE_STRAIN,
        quantity="displacement",
    )
    frequencies_hz, phase_velocities_m_per_s, energies = phase_shift(
        record,
        1_000.0,
        stations_m,
        min_frequency_hz=WAVELET.min_frequency_hz,
        max_frequency_hz=WAVELET.max_frequency_hz,
        min_velocity_m_per_s=150.0,
        max_velocity_m_per_s=900.0,
        velocity_count=400,
    )
    wet_m_per_s = _true_mode_0(FLAT_SOILS, frequencies_hz)
    dry_m_per_s = _true_mode_0(
        FLAT_SOILS.replace(water_table=WaterTable(points_m=((0.0, 29.0),))), frequencies_hz
    )
    fit = wet_m_per_s / frequencies_hz <= 47.0 / 3  # three wavelengths in the spread
    errors = [
        ridge_error(
            np.asarray(energies),
            np.asarray(phase_velocities_m_per_s),
            stations_m.size,
            np.where(fit, truth_m_per_s, np.nan),
            MODE_0_TOLERANCE,
        )
        for truth_m_per_s in (wet_m_per_s, dry_m_per_s)
    ]
    assert errors[0] <= 0.05 and errors[1] >= 0.25
