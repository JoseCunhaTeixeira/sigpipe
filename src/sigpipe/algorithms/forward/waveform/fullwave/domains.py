"""Where each of a line's shots' runs meshes the ground (shot_domains), from its run's layout
(shots.run_layout, mesh.mesh_layout: no Gmsh, no run), placed along the line at the shot: cheap
enough to ask as the ground is drawn.

- The outline is the mesh's: from its left side to its right, down to its bottom under the
  ground's surface. A run of one side of the shot (folded: axisymmetric, or a ground the same all
  along) covers its other side by its mirror: the domain is the side's outline joined to its
  mirror about the shot, as the shot's waves are (wavefields).
- The absorbing layers' inner edges are where the C-PML begins on the left, on the right and at
  the bottom (mesh_layout's left_pml_m, right_pml_m and pml_top_m); under Stacey's condition the
  layers are plain elements and the edges absorb: the inner edges are the outline.
- The half-space's top is the deepest boundary the mesh follows at each x along the outline
  (regions.half_space_top over the layout's boundaries)."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import MeshLayout
from sigpipe.algorithms.forward.waveform.fullwave.shots import RunPlan, run_layout, shot_runs
from sigpipe.algorithms.grounds.regions import half_space_top
from sigpipe.objects.forward.mesh import ShotDomain
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.grounds.drawing import ModelledGround


def shot_domains(
    ground: ModelledGround,
    source_positions_m: Sequence[float],
    source_depths_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    receiver_depths_m: np.ndarray,
    wavelet: Wavelet,
    settings: Specfem2D,
) -> list[ShotDomain]:
    """The domain of each shot synthesize_shots makes of the same arguments, in their order: where
    its run's mesh lies (the module says how), each run laid out once. ValueError for an
    axisymmetric geometry on a ground that changes along the line, and the layout's."""
    plans, run_rows = shot_runs(
        ground,
        source_positions_m,
        source_depths_m,
        receiver_positions_m,
        receiver_depths_m,
        settings,
    )
    layouts = [run_layout(plan, wavelet, settings) for plan in plans]
    return [
        _domain(plans[run_index], layouts[run_index], float(position_m), settings)
        for position_m, (run_index, _) in zip(source_positions_m, run_rows, strict=True)
    ]


def _domain(
    plan: RunPlan, layout: MeshLayout, shot_position_m: float, settings: Specfem2D
) -> ShotDomain:
    """The domain of the shot at `shot_position_m` (m along the line) that the run `plan`, laid
    out as `layout`, makes."""
    left_m, left_pml_m = (
        (-layout.right_m, -layout.right_pml_m)
        if plan.folded
        else (layout.left_m, layout.left_pml_m)
    )
    # The half-space's top from the shot, then a folded run's side and its mirror.
    top_m = half_space_top(layout.boundaries) - np.array([plan.shot_position_m, 0.0])
    if plan.folded:
        side_m = top_m[top_m[:, 0] > 0]
        side_m = np.vstack(([0.0, np.interp(0.0, top_m[:, 0], top_m[:, 1])], side_m))
        top_m = np.vstack((side_m[:0:-1] * np.array([-1.0, 1.0]), side_m))
    absorbing = settings.absorbing_boundary == "c-pml"
    return ShotDomain(
        left_m=shot_position_m + left_m,
        right_m=shot_position_m + layout.right_m,
        bottom_m=layout.bottom_m,
        absorbing_left_m=shot_position_m + (left_pml_m if absorbing else left_m),
        absorbing_right_m=shot_position_m + (layout.right_pml_m if absorbing else layout.right_m),
        absorbing_bottom_m=layout.pml_top_m if absorbing else layout.bottom_m,
        half_space_top_m=top_m + np.array([shot_position_m, 0.0]),
    )
