"""A drawing of soils, sigpipe's sand and clay over an elastic rock under a sloping water table:
meshed by its jumps, its graded soils by the point, and SPECFEM2D's runs on it (slow; skipped
without it), in both geometries, dying away as a layered run does (the full-wave shots' physics,
test_forward_fullwave_physics)."""

import numpy as np
import pytest
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave import mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import prepare, simulate
from sigpipe.algorithms.grounds.drawing import cells_grid, painted
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import Drawing, DrawnGround, Layer, WaterTable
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
SOILS = Drawing(
    span_m=(-20.0, 80.0),
    depth_m=30.0,
    cell_m=(0.5, 0.25),
    regions=(
        Layer(name="sand", points_m=((0.0, 4.0),), material=SAND),
        Layer(name="clay", points_m=((0.0, 12.0),), material=CLAY),
        Layer(
            name="rock",
            points_m=((0.0, 30.0),),
            material=Elastic(
                shear_velocity_m_per_s=800.0,
                compressional_velocity_m_per_s=1_800.0,
                density_kg_per_m3=2_200.0,
            ),
        ),
    ),
    water_table=WaterTable(points_m=((0.0, 2.0), (60.0, 5.0))),
)
RUN_SOILS = SOILS.replace(water_table=WaterTable(points_m=((0.0, 1.0), (20.0, 6.0))))


def _meshed(
    geometry: str, stations_m: np.ndarray, drawing: Drawing = SOILS, wavelet: BandWavelet = WAVELET
) -> Mesh:
    """The mesh of `shapes` in `geometry` around a shot at x = 20 m, recorded at `stations_m`."""
    ground = DrawnGround(drawing=drawing, grid=cells_grid(drawing, painted(drawing, None)))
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
