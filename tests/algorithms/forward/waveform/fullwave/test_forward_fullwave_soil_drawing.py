"""A drawing of soils, sigpipe's sand and clay over an elastic rock under a sloping water table:
meshed by its jumps, its graded soils by the point, and SPECFEM2D's runs on it (slow; skipped
without it), in both geometries, dying away as a layered run does (the full-wave shots' physics,
test_forward_fullwave_physics)."""

import itertools

import numpy as np
import pytest
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave import mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import prepare, simulate
from sigpipe.algorithms.grounds.drawing import cells_grid, painted
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.drawing import Layer, Shapes, WaterTable
from sigpipe.objects.grounds.petro_model import Soil, SoilType
from sigpipe.objects.grounds.velocity_model import Elastic

WAVELET = BandWavelet(min_frequency_hz=5.0, max_frequency_hz=50.0)
# Of 9 contacts a grain, 30 % of them non-slipping.
SAND = Soil(soil=SoilType.SAND, coordination_number=9.0, non_slipping_fraction=0.3)
CLAY = Soil(soil=SoilType.CLAY, coordination_number=9.0, non_slipping_fraction=0.3)
SOILS = Shapes(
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


def _meshed(geometry: str, stations_m: np.ndarray) -> mesh.Mesh:
    """The mesh of SOILS in `geometry` around a shot at x = 20 m, recorded at `stations_m`."""
    ground = cells_grid(SOILS, painted(SOILS, None))
    meshed = mesh.side_mesh if geometry == "axisymmetric" else mesh.section_mesh
    return meshed(
        lambda r_m: ground.column(20.0 + r_m),
        stations_m,
        WAVELET.highest_frequency_hz,
        WAVELET.min_frequency_hz,
    )


@pytest.mark.parametrize("geometry", ["axisymmetric", "plane_strain"])
def test_a_soil_drawing_is_meshed_by_its_jumps_its_graded_soils_by_the_point(
    geometry: str,
) -> None:
    # Its water table is a jump in the sand (its density up 16 %), none in the clay it sinks into
    # past x = 40 m: the mesh follows the jumps in every column (0.25 m down, the clay's top, the
    # rock's), the table inside its elements, wet under it; its time step that of elements metres
    # high, not of its 0.25 m cells.
    run_mesh = _meshed(geometry, np.arange(5.0, 53.0))
    assert run_mesh.max_time_step_s > 4e-5
    points_m = mesh.gll_points(run_mesh)
    depths_m = -points_m[..., 1]
    near = np.abs(points_m[..., 0]) < 10.0  # the table 2.8 to 3.2 m down
    across = (
        near.all(axis=(1, 2))
        & (depths_m.min(axis=(1, 2)) < 2.8)
        & (depths_m.max(axis=(1, 2)) > 3.2)
    )
    assert across.any()
    compressional_velocities_m_per_s = run_mesh.compressional_velocities_m_per_s
    wet = near & (depths_m > 3.25) & (depths_m < 4.0)
    dry = near & (depths_m > 0.25) & (depths_m < 2.75)
    assert (compressional_velocities_m_per_s[wet] > 1_400.0).all()
    assert (compressional_velocities_m_per_s[dry] < 1_000.0).all()


@pytest.mark.slow
@pytest.mark.usefixtures("specfem2d_cache")
@pytest.mark.parametrize(
    ("settings", "bar"),
    [(AXISYMMETRIC, 1e-3), (PLANE_STRAIN, 2e-3)],
    ids=["axisymmetric", "plane_strain"],
)
def test_a_soil_drawing_under_a_water_table_runs_and_dies_away(
    settings: Specfem2D, bar: float
) -> None:
    stations_m = np.arange(5.0, 53.0)
    if settings.geometry == "plane_strain":
        stations_m = np.concatenate((-stations_m[::-1], stations_m))
    run_mesh = _meshed(settings.geometry, stations_m)
    (record,) = simulate([prepare(run_mesh, stations_m, WAVELET, 30.0, 1_000.0, 2.0, settings)])
    rms = [np.sqrt((part.astype(np.float64) ** 2).mean()) for part in np.array_split(record, 10, 1)]
    assert all(later < earlier for earlier, later in itertools.pairwise(rms[3:]))
    assert rms[-1] < bar * rms[0]
