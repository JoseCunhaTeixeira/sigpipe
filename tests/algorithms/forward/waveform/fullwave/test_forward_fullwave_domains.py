"""Where each of a line's shots' runs meshes the ground (domains), from its run's layout, without
Gmsh: the outline and the absorbing layers' inner edges of the mesh the run makes (under Stacey's
condition the outline), an axisymmetric shot's and one of a ground the same all along covering both
sides, and the half-space's top the deepest boundary at each x."""

import numpy as np
import pytest
from layered_grounds import ABRUPT_GROUNDS, SOFT
from specfem2d_settings import AXISYMMETRIC, PLANE_STRAIN

from sigpipe.algorithms.forward.waveform.fullwave.domains import shot_domains
from sigpipe.algorithms.forward.waveform.fullwave.shots import run_mesh, shot_runs
from sigpipe.objects.forward.mesh import Mesh
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import BandWavelet

WAVELET = BandWavelet(min_frequency_hz=8.0, max_frequency_hz=40.0)
RECEIVERS_M = np.arange(12.0)
STACEY = PLANE_STRAIN.replace(absorbing_boundary="stacey")
SETTINGS = pytest.mark.parametrize(
    "settings", [AXISYMMETRIC, PLANE_STRAIN, STACEY], ids=["axisymmetric", "plane_strain", "stacey"]
)


def _layers(mesh: Mesh) -> tuple[float, float, float]:
    """Where `mesh`'s C-PML begins: the innermost x of its layers along x on the left and on the
    right of the shot (-inf on the left of a side's), and the top of its layers along z."""
    codes = np.zeros(len(mesh.element_nodes), dtype=np.int64)
    codes[mesh.pml_regions[:, 0]] = mesh.pml_regions[:, 1]
    along_x = mesh.node_positions_m[mesh.element_nodes[np.isin(codes, (1, 3))]][..., 0]
    along_z = mesh.node_positions_m[mesh.element_nodes[np.isin(codes, (2, 3))]][..., 1]
    left = along_x[along_x.max(axis=1) < 0]
    return (
        float(left.max()) if left.size else -np.inf,
        float(along_x[along_x.min(axis=1) > 0].min()),
        float(along_z.max()),
    )


@SETTINGS
def test_a_level_layers_domain_is_its_meshs_both_sides(settings: Specfem2D) -> None:
    # SOFT under a shot at 3 m before 12 receivers: one run of a side of it (a ground the same all
    # along), its domain that side's mesh joined to its mirror about the shot.
    (domain,) = shot_domains(SOFT, [3.0], [0.0], RECEIVERS_M, np.zeros(12), WAVELET, settings)

    plans, _ = shot_runs(SOFT, [3.0], [0.0], RECEIVERS_M, np.zeros(12), settings)
    mesh = run_mesh(plans[0], WAVELET, settings)
    reach_m = float(mesh.node_positions_m[:, 0].max())
    assert (domain.left_m, domain.right_m) == pytest.approx((3.0 - reach_m, 3.0 + reach_m))
    assert domain.bottom_m == pytest.approx(float(mesh.node_positions_m[:, 1].min()))
    _, right_layer_m, bottom_layer_m = _layers(mesh)
    if settings.absorbing_boundary == "c-pml":
        assert (domain.absorbing_left_m, domain.absorbing_right_m, domain.absorbing_bottom_m) == (
            pytest.approx((3.0 - right_layer_m, 3.0 + right_layer_m, bottom_layer_m))
        )
    else:  # Stacey's condition: the edges absorb, the layers plain elements
        assert (domain.absorbing_left_m, domain.absorbing_right_m, domain.absorbing_bottom_m) == (
            domain.left_m,
            domain.right_m,
            domain.bottom_m,
        )
    np.testing.assert_allclose(
        domain.half_space_top_m, [[domain.left_m, -6.0], [3.0, -6.0], [domain.right_m, -6.0]]
    )


def test_a_changing_grounds_shots_domains_are_their_sections_its_half_spaces_top_the_deepest_boundary() -> (
    None
):
    # A fault at 10 m, SOFT on its left (its half-space from 6 m down), STIFF on its right (8 m):
    # a section's run around each shot, its domain that section's, the half-space's top stepping
    # down at the fault.
    ground = ABRUPT_GROUNDS["a fault"]
    shots_m = [-2.0, 13.0]

    domains = shot_domains(
        ground, shots_m, [0.0, 0.0], RECEIVERS_M, np.zeros(12), WAVELET, PLANE_STRAIN
    )

    plans, _ = shot_runs(ground, shots_m, [0.0, 0.0], RECEIVERS_M, np.zeros(12), PLANE_STRAIN)
    for domain, plan, shot_m in zip(domains, plans, shots_m, strict=True):
        mesh = run_mesh(plan, WAVELET, PLANE_STRAIN)
        x_m, z_m = mesh.node_positions_m.T
        assert (domain.left_m, domain.right_m, domain.bottom_m) == pytest.approx(
            (shot_m + x_m.min(), shot_m + x_m.max(), z_m.min())
        )
        left_layer_m, right_layer_m, bottom_layer_m = _layers(mesh)
        assert (domain.absorbing_left_m, domain.absorbing_right_m, domain.absorbing_bottom_m) == (
            pytest.approx((shot_m + left_layer_m, shot_m + right_layer_m, bottom_layer_m))
        )
        np.testing.assert_allclose(
            domain.half_space_top_m,
            [[domain.left_m, -6.0], [10.0, -6.0], [10.0, -8.0], [domain.right_m, -8.0]],
        )
    with pytest.raises(ValueError, match="run in plane strain"):
        shot_domains(ground, shots_m, [0.0, 0.0], RECEIVERS_M, np.zeros(12), WAVELET, AXISYMMETRIC)
