"""The meshes of a shot's ground for SPECFEM2D, z (m) up from elevation 0: axisymmetric, of one
side of the shot (side_mesh: r (m) from the shot along that side, the shot on the axis r = 0,
the ground at r the side's there, taken as rings around the shot), or plane strain, of the
section around it (section_mesh: x (m) from the shot either way, the shot a line across the
section). Below, r stands for x too; a column's depths are from its own surface, at its
position's z, and the mesh's from elevation 0.

The mesh, quads of 4 nodes, conforming:
- Its top is the surface, no steeper than 45° (as a boundary is, below), level from the side
  absorbing layers out (at the top's elevation where they begin): its top nodes, `surface_points`.
- The boundaries it follows: its columns' jumps, those across which Vs or density changes by
  more than MIN_JUMP (of the lesser side), each column's own where every column of the mesh has as
  many; else, where every column has as many boundaries, each column's that is a jump in all of
  them (a fault between layers alike but for a contrast); else the depths at which every column
  has one (a lens; a grid or a section layered otherwise elsewhere). A layer it follows is, at
  each r, the column's layers between them: the others (a water table, across which only Vp
  changes; a graded column's steps; a jump not everywhere one) lie inside its elements, held by
  their points' values.
- Bands of elements down from the surface, each inside one layer it follows: a band's lines lie
  at fixed fractions of the layer's thickness at each r, so the boundaries it follows are lines
  of the mesh, and a band is thinner where its layer is. A step in the boundaries (a fault) is a
  ramp of 45° centred on it, as wide as the largest step, every boundary ramped alike: a step
  inside one column leaves elements too skewed to hold the waves; a boundary steeper than 45°
  along its length is meshed at 45°, in the middle of the curves of 45° above and below it.
- Each element resolves the slowest S wave of its layer anywhere along the side at the
  wavelet's top frequency, GLL_POINT_COUNT - 1 GLL intervals for every `points_per_wavelength`
  points per wavelength (POINTS_PER_WAVELENGTH by default): no element wider, and no side of it
  higher, than (GLL_POINT_COUNT - 1) / points_per_wavelength · Vs / max_frequency
  (MAX_ELEMENT_SIZE·Vs / max_frequency by default; along a sloping boundary its edges are longer
  by the slope). A layer's elements are 3^L top columns wide, L the most that allows and no more
  than any layer below allows (a softer layer below keeps the layers above as fine); a band of 3:1
  transition cells joins two levels, at the top of the layer that coarsens, lower where its layer
  is too thin for it, and lower still, a row at a time, where one of its cells would not be convex
  (a cell's inner nodes lie between its own straight edges, so a bent boundary above it rarely
  folds it).
- No element touches the axis at a corner only (SPECFEM2D's axial elements need a whole edge on
  it): the transition cell on the axis is cut into five elements, three of them along the axis.
- The source's elements are no wider and no taller than the nearest station's distance: a
  receiver inside one reads its field wrong. The columns from the shot (both ways across a
  section) and the bands under the surface grow from there by SIZE_GROWTH up to their size.
- The right and bottom are C-PML, and the left across a section, `pml_element_count`
  (PML_ELEMENT_COUNT by default) of the coarsest elements thick, each side's past the farthest
  station on it by a coarsest column at least; the bottom deep enough for a wave of the
  half-space's Vs at the lowest frequency to fit DEPTH_WAVELENGTHS times above it.
- Its `densities`, `compressional_velocities` and `shear_velocities`: the density, Vp and Vs at
  each element's GLL points (gll_points), each its column's there: its layer holding the point
  among those its band's layer spans there, the nearest of them where the band leaves them (a
  ramp, a slope meshed at 45°, the top above the surface where it is gentler, an edge straight
  across a bent boundary).
- max_time_step: the time step the mesh allows, COURANT_NUMBER times the least distance between
  neighbouring GLL points of an element over its fastest point's Vp, the least over the
  elements."""

import math
from collections.abc import Callable
from itertools import pairwise
from typing import Literal

import numpy as np
from scipy.special import roots_jacobi

from sigpipe.objects.forward.modeling import PML_ELEMENT_COUNT, POINTS_PER_WAVELENGTH
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Array, Model

# GLL points a direction, and the largest element over an S wavelength at the top frequency
# (POINTS_PER_WAVELENGTH, the settings' default, the points it holds).
GLL_POINT_COUNT = 5
MAX_ELEMENT_SIZE = (GLL_POINT_COUNT - 1) / POINTS_PER_WAVELENGTH
# The graded sizes from the source grow by this factor; the Courant number of the time step; how
# many of the longest waves the depth holds (the PML's thickness in coarsest elements is the
# settings', PML_ELEMENT_COUNT by default).
SIZE_GROWTH = 1.5
COURANT_NUMBER = 0.45
DEPTH_WAVELENGTHS = 1.0
# The change of Vs or density across a boundary (over its lesser side) beyond which the mesh
# follows it.
MIN_JUMP = 0.1
# The step (m) the side's ground is probed at to size the mesh and find its steps; a boundary
# moving more than _STEEP_SLOPE over a probe's step is searched for a step, a step is one of more
# than _MIN_STEP (m) over 2·_SEARCH_TOLERANCE (m); two depths this close (m) are one depth; the
# tries at moving transitions down.
PROBE_STEP = 0.25
_STEEP_SLOPE = 2.0
_MIN_STEP = 1e-4
_SEARCH_TOLERANCE = 1e-7
_SAME_DEPTH_TOLERANCE = 1e-6
_TRY_COUNT = 200
_GLL_NODES = np.array([-1.0, -math.sqrt(3 / 7), 0.0, math.sqrt(3 / 7), 1.0])
# The GLJ nodes (alpha 0, beta 1) along r of an element on the axis, as SPECFEM2D places them.
_GLJ_NODES = np.concatenate(([-1.0], roots_jacobi(GLL_POINT_COUNT - 2, 1.0, 2.0)[0], [1.0]))


class Mesh(Model):
    """A side's mesh: `node_positions` (n, 2: r, z in m), `element_nodes` (m, 4: nodes,
    counterclockwise), `densities`, `compressional_velocities` and `shear_velocities` (each m,
    GLL_POINT_COUNT, GLL_POINT_COUNT: the density, Vp and Vs at each element's GLL points, as
    gll_points gives them), `axial_edges` (a, 3: element and its two nodes on r = 0),
    `pml_regions` (p, 2: element and its region, 1 along r, 2 along z, 3 both), `absorbing_edges`
    (e, 4: element, its two nodes on the outer boundary, 1 the bottom, 2 the right, 4 the left),
    its top nodes `surface_points` (t, 2: r, z in m, r increasing), `max_time_step`, and whether
    it is `axisymmetric` (a side's; else a section's, with no axis)."""

    node_positions: Array
    element_nodes: Array
    densities: Array
    compressional_velocities: Array
    shear_velocities: Array
    axial_edges: Array
    pml_regions: Array
    absorbing_edges: Array
    surface_points: Array
    max_time_step: float
    axisymmetric: bool


class _Band(Model):
    """A band of elements between two lines of the mesh, in the span `span_index` (between two of
    the side's surfaces), at fractions `top_fraction` and `bottom_fraction` of its thickness;
    `level` the coarseness of its top (3^level top columns wide), `transition` whether it coarsens
    by 3 to its bottom."""

    span_index: int
    top_fraction: float
    bottom_fraction: float
    level: int
    transition: bool


class _Following(Model):
    """The boundaries the mesh follows (the module says which): each column's jumps (`jumps`),
    each column's boundaries where `pattern` holds (`pattern`: one a boundary) or the depths at
    which every column has a jump (`shared_depths`, m); `boundary_count` of them at every r."""

    kind: Literal["jumps", "pattern", "shared"]
    boundary_count: int
    pattern: tuple[bool, ...] = ()
    shared_depths: tuple[float, ...] = ()


class _Layout(Model):
    """Where the mesh's lines lie: whether it is axisymmetric, the boundaries it follows, the top
    nodes' r (m), the PML's inner r on the left (-inf beside the axis) and on the right and its
    inner depth (m), the bottom's depth (m), the bands, the steps' ramps (centre and half-width,
    m)."""

    axisymmetric: bool
    following: _Following
    top_positions: Array
    left_pml_position: float
    right_pml_position: float
    pml_depth: float
    bottom_depth: float
    bands: tuple[_Band, ...]
    ramps: tuple[tuple[float, float], ...]


def side_mesh(
    column_at: Callable[[float], VelocityModel],
    station_positions: np.ndarray,
    max_frequency: float,
    min_frequency: float,
    *,
    points_per_wavelength: float = POINTS_PER_WAVELENGTH,
    pml_element_count: int = PML_ELEMENT_COUNT,
) -> Mesh:
    """The axisymmetric mesh of a side whose ground at distance r (m) is the column
    `column_at(r)`, recorded at the distances `station_positions` (m, > 0), for waves up to
    `max_frequency` and down to `min_frequency` (Hz), `points_per_wavelength` points for each S
    wavelength at `max_frequency`, its PML `pml_element_count` coarsest elements thick."""
    station_positions = np.asarray(station_positions)
    if not (
        station_positions.size
        and np.isfinite(station_positions).all()
        and (station_positions > 0).all()
    ):
        raise ValueError(f"The stations must lie off the axis (r > 0), got {station_positions}")
    return _meshed(
        column_at,
        station_positions,
        max_frequency,
        min_frequency,
        points_per_wavelength,
        pml_element_count,
        True,
    )


def section_mesh(
    column_at: Callable[[float], VelocityModel],
    station_positions: np.ndarray,
    max_frequency: float,
    min_frequency: float,
    *,
    points_per_wavelength: float = POINTS_PER_WAVELENGTH,
    pml_element_count: int = PML_ELEMENT_COUNT,
) -> Mesh:
    """The plane-strain mesh of the section around a shot whose ground at x (m from the shot,
    either way) is the column `column_at(x)`, recorded at `station_positions` (m from the shot,
    either way, not at it), as side_mesh's."""
    station_positions = np.asarray(station_positions)
    if not (
        station_positions.size
        and np.isfinite(station_positions).all()
        and (station_positions != 0).all()
    ):
        raise ValueError(f"The stations must lie off the shot (x != 0), got {station_positions}")
    return _meshed(
        column_at,
        station_positions,
        max_frequency,
        min_frequency,
        points_per_wavelength,
        pml_element_count,
        False,
    )


def _meshed(
    column_at: Callable[[float], VelocityModel],
    station_positions: np.ndarray,
    max_frequency: float,
    min_frequency: float,
    points_per_wavelength: float,
    pml_element_count: int,
    axisymmetric: bool,
) -> Mesh:
    """The mesh of side_mesh (`axisymmetric`) or section_mesh."""
    if not 0 < min_frequency < max_frequency:
        raise ValueError(
            "The band must be 0 < min_frequency < max_frequency, got "
            f"{min_frequency} and {max_frequency}"
        )
    if not (math.isfinite(points_per_wavelength) and points_per_wavelength > 0):
        raise ValueError(f"points_per_wavelength must be > 0, got {points_per_wavelength}")
    if pml_element_count < 1:
        raise ValueError(f"pml_element_count must be 1 at least, got {pml_element_count}")
    element_size = (GLL_POINT_COUNT - 1) / points_per_wavelength
    columns = _Columns(column_at)
    start = 0.0 if axisymmetric else min(float(station_positions.min()), 0.0) - 100.0
    end = max(float(station_positions.max()), 0.0) + 100.0
    transition_delays: dict[int, int] = {}
    for _ in range(_TRY_COUNT):
        layout = _layout(
            columns, station_positions, max_frequency, min_frequency, (start, end),
            transition_delays, element_size, pml_element_count, axisymmetric,
        )  # fmt: skip
        if layout.top_positions[0] < start or layout.top_positions[-1] > end:  # probed short of it
            start, end = (
                min(start, 1.1 * float(layout.top_positions[0])),
                max(end, 1.1 * float(layout.top_positions[-1])),
            )
            continue
        mesh, folded_spans = _mesh(columns, layout)
        if not folded_spans:
            return mesh
        for span in folded_spans:  # each such transition a row lower
            transition_delays[span] = transition_delays.get(span, 0) + 1
    raise AssertionError(f"No convex mesh after moving its transitions down {_TRY_COUNT} times")


class _Columns:
    """The side's ground, one column a distance, and the boundaries the mesh follows in it, kept
    as they are asked for."""

    def __init__(self, column_at: Callable[[float], VelocityModel]) -> None:
        self._column_at = column_at
        self._kept: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._tops: dict[float, float] = {}
        self._followed: dict[tuple[float, _Following], tuple[np.ndarray, np.ndarray]] = {}

    def at(self, r: float) -> tuple[np.ndarray, np.ndarray]:
        """The column at r (m): its boundaries' depths (m, from its surface) and its layers'
        properties (density, Vp, Vs)."""
        if r not in self._kept:
            column = self._column_at(r)
            if column.densities is None:
                raise ValueError(
                    f"the ground's column at {r:g} m holds no densities: a full-wave mesh needs "
                    "them, its waves' amplitudes following the densities themselves"
                )
            depths = np.cumsum(column.thicknesses[:-1])
            properties = np.column_stack(
                (column.densities, column.compressional_velocities, column.shear_velocities)
            )
            self._kept[r] = (depths, properties)
            self._tops[r] = 0.0 - column.position.z
        return self._kept[r]

    def top(self, r: float) -> float:
        """The depth (m, from elevation 0) of the column's surface at r (m)."""
        self.at(r)
        return self._tops[r]

    def boundaries(self, r: float, following: _Following) -> np.ndarray:
        """The depths (m, from elevation 0) of the boundaries the mesh follows at r (m)."""
        return self.followed(r, following)[0] + self.top(r)

    def followed(self, r: float, following: _Following) -> tuple[np.ndarray, np.ndarray]:
        """The depths (m) of the boundaries the mesh follows at r (m), and the first and last of
        the column's layers each layer between them spans (layers, 2)."""
        key = (r, following)
        if key not in self._followed:
            depths, properties = self.at(r)
            if following.kind == "pattern" and depths.size != len(following.pattern):
                raise _changes(r, depths.size, len(following.pattern))
            if following.kind == "jumps":
                followed_depths = depths[_jumps(properties)]
            elif following.kind == "pattern":
                followed_depths = depths[np.array(following.pattern, dtype=bool)]
            else:
                followed_depths = np.array(following.shared_depths)
            if followed_depths.size != following.boundary_count:
                raise _changes(r, followed_depths.size, following.boundary_count)
            layer_tops = np.concatenate(([0.0], depths))
            layer_bottoms = np.concatenate((depths, [np.inf]))
            first_layers = np.searchsorted(
                layer_bottoms,
                np.concatenate(([0.0], followed_depths)) + _SAME_DEPTH_TOLERANCE,
                "right",
            )
            last_layers = (
                np.searchsorted(
                    layer_tops, np.concatenate((followed_depths, [np.inf])) - _SAME_DEPTH_TOLERANCE
                )
                - 1
            )
            self._followed[key] = (followed_depths, np.column_stack((first_layers, last_layers)))
        return self._followed[key]

    def point_properties(
        self, r: float, depths: np.ndarray, layers: np.ndarray, following: _Following
    ) -> np.ndarray:
        """The density, Vp and Vs (points, 3) of points at r (m) at `depths` (m, from elevation
        0) in the mesh's `layers`: of the column's layer holding each among those its layer
        spans there (the nearest of them)."""
        boundary_depths, properties = self.at(r)
        first_layers, last_layers = self.followed(r, following)[1][layers].T
        holding_layers = np.searchsorted(boundary_depths, depths - self.top(r))
        return properties[np.clip(holding_layers, first_layers, last_layers)]


def _changes(r: float, found_count: int, wanted_count: int) -> ValueError:
    """The refusal of a side whose layering changes between the probes of its ground:
    `found_count` boundaries (to follow) at r (m), not `wanted_count` as at the probes."""
    return ValueError(
        f"The side's layering changes between the probes of its ground, at r = {r:g} m: "
        f"{found_count} boundaries there, not {wanted_count}"
    )


def _jumps(properties: np.ndarray) -> np.ndarray:
    """Whether Vs or density changes by more than MIN_JUMP (of its lesser side) across each
    boundary of a column whose layers' properties (density, Vp, Vs) are `properties`."""
    densities_and_shear_velocities = properties[:, [0, 2]]
    changes = np.abs(np.diff(densities_and_shear_velocities, axis=0)) / np.minimum(
        densities_and_shear_velocities[:-1], densities_and_shear_velocities[1:]
    )
    return (changes > MIN_JUMP).any(axis=1)  # pyright: ignore[reportReturnType]


def _following(probed_columns: list[tuple[np.ndarray, np.ndarray]]) -> _Following:
    """The boundaries the mesh follows along a side whose columns (their boundaries' depths and
    layers' properties) are `probed_columns` (the module says which)."""
    jump_depths = [depths[_jumps(properties)] for depths, properties in probed_columns]
    jump_counts = {found.size for found in jump_depths}
    if len(jump_counts) == 1:
        return _Following(kind="jumps", boundary_count=jump_counts.pop())
    if len({depths.size for depths, _ in probed_columns}) == 1:
        pattern = np.all([_jumps(properties) for _, properties in probed_columns], axis=0)
        return _Following(
            kind="pattern", boundary_count=int(pattern.sum()), pattern=tuple(pattern.tolist())
        )
    shared_depths = tuple(
        float(depth)
        for depth in jump_depths[0]
        if all(
            np.abs(found - depth).min(initial=np.inf) <= _SAME_DEPTH_TOLERANCE
            for found in jump_depths
        )
    )
    return _Following(kind="shared", boundary_count=len(shared_depths), shared_depths=shared_depths)


def _steps(
    columns: _Columns, following: _Following, probe_positions: np.ndarray, depths: np.ndarray
) -> list[tuple[float, float]]:
    """The steps in the boundaries the mesh follows (a fault's), each its r (m) and half the
    largest of its boundaries' steps there (m), found between the probes where a boundary (its
    `depths` there, m from elevation 0) moves steeply."""

    def at(r: float) -> np.ndarray:
        return columns.boundaries(r, following)

    steps: list[tuple[float, float]] = []
    moves = np.abs(np.diff(depths, axis=0)).max(axis=1) if depths.shape[1] else np.zeros(0)
    for probe_index in np.flatnonzero(moves > _STEEP_SLOPE * PROBE_STEP).tolist():
        low, high = float(probe_positions[probe_index]), float(probe_positions[probe_index + 1])
        while high - low > 2 * _SEARCH_TOLERANCE:  # the half that moves more holds the step
            middle = (low + high) / 2
            left_move = np.abs(at(middle) - at(low)).max()
            right_move = np.abs(at(high) - at(middle)).max()
            low, high = (low, middle) if left_move >= right_move else (middle, high)
        boundary_jumps = np.abs(at(high) - at(low))
        if boundary_jumps.max() > _MIN_STEP:
            steps.append(((low + high) / 2, float(boundary_jumps.max()) / 2))
    return steps


def _layout(
    columns: _Columns,
    station_positions: np.ndarray,
    max_frequency: float,
    min_frequency: float,
    extent: tuple[float, float],
    transition_delays: dict[int, int],
    element_size: float,
    pml_element_count: int,
    axisymmetric: bool,
) -> _Layout:
    """The mesh's lines, sized from its ground probed over `extent` (m), each span's transitions
    `transition_delays` rows down, no element wider than `element_size` S wavelengths at
    `max_frequency`, the PML `pml_element_count` coarsest elements thick; beside the axis
    (`axisymmetric`), or across a section."""
    probe_positions = np.arange(extent[0], extent[1] + PROBE_STEP, PROBE_STEP)
    probed_columns = [columns.at(float(r)) for r in probe_positions]
    following = _following(probed_columns)
    followed = [columns.followed(float(r), following) for r in probe_positions]
    depths = np.array([found for found, _ in followed])  # (probes, boundaries it follows)
    # from elevation 0, as below
    surface_depths = np.array([columns.top(float(r)) for r in probe_positions])
    boundary_depths = depths + surface_depths[:, None]
    # (probes, layers it follows): the slowest Vs of the column's layers each spans
    shear_velocities = np.array(
        [
            [properties[first : last + 1, 2].min() for first, last in spans.tolist()]
            for (_, properties), (_, spans) in zip(probed_columns, followed, strict=True)
        ]
    )
    boundary_count = depths.shape[1]  # boundaries; layers boundary_count + 1, the half-space last
    element_sizes = element_size * shear_velocities.min(axis=0) / max_frequency
    finest_size = float(element_sizes.min())
    levels = np.floor(np.log(element_sizes / finest_size) / math.log(3) + 1e-9).astype(np.int64)
    for i in range(boundary_count - 1, -1, -1):  # no layer coarser than one below it
        levels[i] = min(levels[i], levels[i + 1])
    coarsest_level = int(levels[-1])
    coarsest_column_count = 3**coarsest_level

    # The top columns, out from the shot each way across a section: graded, then `finest_size`, to
    # a coarsest column past the farthest station (a whole number of coarsest columns), then the
    # PML's.
    first_width = min(finest_size, float(np.abs(station_positions).min()))
    pml_column_count = pml_element_count * coarsest_column_count

    def outward(farthest: float) -> np.ndarray:
        """The top nodes' distances (m) from the shot, out past `farthest` (m) and the PML."""
        widths: list[float] = []
        width = first_width
        while width < finest_size * (1 - 1e-9):
            widths.append(width)
            width *= SIZE_GROWTH
        while (
            sum(widths) < farthest + coarsest_column_count * finest_size
            or len(widths) % coarsest_column_count
        ):
            widths.append(finest_size)
        return np.cumsum(widths + [finest_size] * pml_column_count)

    right_positions = outward(max(float(station_positions.max()), 0.0))
    left_positions = (
        np.zeros(0) if axisymmetric else -outward(max(-float(station_positions.min()), 0.0))[::-1]
    )
    r = np.concatenate((left_positions, [0.0], right_positions))
    left_pml_position = float(r[pml_column_count]) if left_positions.size else -math.inf
    right_pml_position = float(r[-1 - pml_column_count])

    # The layers' bands, then the depth: below the deepest interface, the transitions still to
    # come and the rows held back above them, or the longest waves.
    thicknesses = np.diff(np.column_stack((np.zeros(probe_positions.size), depths)), axis=1)
    bands: list[_Band] = []
    level = 0
    for span, (thickness, target_level) in enumerate(
        zip(thicknesses.max(axis=0), levels[:-1], strict=True)
    ):
        level = _bands(
            bands,
            span,
            float(thickness),
            int(target_level),
            level,
            finest_size,
            first_width,
            transition_delays,
        )
    pending_depth = sum(
        3 * finest_size * 3**coarser_level for coarser_level in range(level, coarsest_level)
    )
    pending_depth += transition_delays.get(boundary_count, 0) * finest_size * 3**level
    lowest_surface_depth = float(surface_depths.max())  # the surface's lowest point
    deepest_boundary_depth = max(
        (
            float(column_depths[-1]) + surface_depth
            for (column_depths, _), surface_depth in zip(
                probed_columns, surface_depths.tolist(), strict=True
            )
            if column_depths.size
        ),
        default=lowest_surface_depth,
    )
    longest_wave_depth = (
        DEPTH_WAVELENGTHS
        * max(float(properties[-1, 2]) for _, properties in probed_columns)
        / min_frequency
    )
    pml_depth = max(
        deepest_boundary_depth + pending_depth + 2 * finest_size * coarsest_column_count,
        longest_wave_depth + lowest_surface_depth,
    )
    bottom_depth = pml_depth + pml_element_count * finest_size * coarsest_column_count
    shallowest_depth = (
        float(boundary_depths[:, -1].min()) if boundary_count else float(surface_depths.min())
    )
    for span, thickness in (
        (boundary_count, pml_depth - shallowest_depth),
        (boundary_count + 1, bottom_depth - pml_depth),
    ):
        level = _bands(
            bands,
            span,
            thickness,
            coarsest_level,
            level,
            finest_size,
            first_width,
            transition_delays,
        )
    if level != coarsest_level:  # the half-space always holds its transitions
        raise AssertionError(f"The mesh ended at level {level}, not {coarsest_level}")
    ramps = tuple(_steps(columns, following, probe_positions, boundary_depths))
    return _Layout(
        axisymmetric=axisymmetric, following=following, top_positions=r,
        left_pml_position=left_pml_position, right_pml_position=right_pml_position,
        pml_depth=pml_depth, bottom_depth=bottom_depth, bands=tuple(bands), ramps=ramps,
    )  # fmt: skip


def _bands(
    bands: list[_Band],
    span_index: int,
    thickness: float,
    target_level: int,
    level: int,
    finest_size: float,
    first_size: float,
    transition_delays: dict[int, int],
) -> int:
    """Add the bands of `span_index` (its thickest `thickness`, m) to `bands`, from `level`
    towards `target_level` (its transitions `transition_delays` rows down, as many as it holds);
    the level it ends at."""
    rows: list[tuple[float, int, bool]] = []  # height, level, transition
    used_thickness = 0.0
    if span_index == 0:  # graded from the source
        row_height = first_size
        while row_height < finest_size * (1 - 1e-9) and used_thickness + row_height <= thickness:
            rows.append((row_height, 0, False))
            used_thickness += row_height
            row_height *= SIZE_GROWTH
    if level < target_level:  # rows held back above a transition that would fold
        for _ in range(transition_delays.get(span_index, 0)):
            if used_thickness + finest_size * 3**level > thickness:
                break
            rows.append((finest_size * 3**level, level, False))
            used_thickness += finest_size * 3**level
    while level < target_level and used_thickness + 3 * finest_size * 3**level <= thickness:
        rows.append((3 * finest_size * 3**level, level, True))
        used_thickness += 3 * finest_size * 3**level
        level += 1
    left_thickness = thickness - used_thickness
    if left_thickness > _SAME_DEPTH_TOLERANCE or not rows:
        row_count = max(1, math.ceil(left_thickness / (finest_size * 3**level) - 1e-9))
        rows += [(left_thickness / row_count, level, False)] * row_count
    fractions = (
        np.concatenate(([0.0], np.cumsum([row_height for row_height, _, _ in rows]))) / thickness
    )
    fractions[-1] = 1.0
    for (_, row_level, transition), (top_fraction, bottom_fraction) in zip(
        rows, pairwise(fractions), strict=True
    ):
        bands.append(
            _Band(
                span_index=span_index,
                top_fraction=float(top_fraction),
                bottom_fraction=float(bottom_fraction),
                level=row_level,
                transition=transition,
            )
        )
    return level


def _surfaces(columns: _Columns, layout: _Layout) -> np.ndarray:
    """The depths (m, from elevation 0) of the side's surfaces at each top node (top nodes,
    boundaries + 3): the top (gentled, level from the side PML out), the boundaries the mesh
    follows (ramped over each step), the PML's top, the bottom."""
    r = layout.top_positions

    def at(x: float) -> np.ndarray:
        return columns.boundaries(x, layout.following)

    interface_depths = np.array([at(float(x)) for x in r])
    for centre, half_width in layout.ramps:
        start, end = max(centre - half_width, float(r[0])), centre + half_width
        depths_before, depths_after = at(start), at(end)
        inside = (r > start) & (r < end)
        shares = ((r[inside] - start) / (end - start))[:, None]
        interface_depths[inside] = (1 - shares) * depths_before + shares * depths_after
    for i in range(interface_depths.shape[1]):
        interface_depths[:, i] = _gentle(r, interface_depths[:, i])
    top_depths = _gentle(r, np.array([columns.top(float(x)) for x in r]))
    inside_indices = np.flatnonzero(
        (r >= layout.left_pml_position) & (r <= layout.right_pml_position)
    )
    top_depths[: inside_indices[0]], top_depths[inside_indices[-1] + 1 :] = (
        top_depths[inside_indices[0]],
        top_depths[inside_indices[-1]],
    )
    ones = np.full((r.size, 1), 1.0)
    return np.hstack(
        (top_depths[:, None], interface_depths, layout.pml_depth * ones, layout.bottom_depth * ones)
    )


def _gentle(r: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """`depths` (m) at `r` (m, increasing) no steeper than 45°: the mean of the steepest-45°
    curves above and below it, itself where it is no steeper."""
    upper, lower = depths.copy(), depths.copy()
    for order in (range(1, r.size), range(r.size - 2, -1, -1)):
        for i in order:
            j = i - 1 if order.step == 1 else i + 1
            gap = abs(r[i] - r[j])
            upper[i] = min(upper[i], upper[j] + gap)
            lower[i] = max(lower[i], lower[j] - gap)
    return (upper + lower) / 2


def _mesh(columns: _Columns, layout: _Layout) -> tuple[Mesh, set[int]]:
    """The mesh of `layout` over the side's ground, and the spans whose transition bands hold a
    cell that is not convex (none: the mesh is good)."""
    r = layout.top_positions
    top_column_count = r.size - 1
    surface_depths = _surfaces(columns, layout)
    boundary_count = surface_depths.shape[1] - 3

    def depth_at(span: int, fraction: float, x: float) -> float:
        """The depth (m) at `x` (m) of the line at `fraction` of the span, straight between the
        top nodes."""
        top_depth = float(np.interp(x, r, surface_depths[:, span]))
        bottom_depth = float(np.interp(x, r, surface_depths[:, span + 1]))
        return top_depth + fraction * (bottom_depth - top_depth)

    nodes: list[tuple[float, float]] = []
    line_nodes: dict[tuple[int, int], int] = {}

    def line_node(line: int, i: int) -> int:
        key = (line, i)
        if key not in line_nodes:
            band = layout.bands[min(line, len(layout.bands) - 1)]
            fraction = band.top_fraction if line < len(layout.bands) else band.bottom_fraction
            z = 0.0 - depth_at(band.span_index, fraction, float(r[i]))
            line_nodes[key] = len(nodes)
            nodes.append((float(r[i]), z))
        return line_nodes[key]

    def inner_node(
        x: float, top_edge: tuple[int, int], bottom_edge: tuple[int, int], share: float
    ) -> int:
        """A node at `x`, `share` of the way down from the cell's top edge (the straight one
        between the nodes `top_edge`) to its bottom edge (between `bottom_edge`): a bent line's
        own depth there could lie below the edge, and fold the cell."""
        upper_z, lower_z = _on_edge(nodes, top_edge, x), _on_edge(nodes, bottom_edge, x)
        nodes.append((x, upper_z + share * (lower_z - upper_z)))
        return len(nodes) - 1

    elements: list[tuple[int, int, int, int]] = []
    element_bands: list[int] = []
    axial_edges: list[tuple[int, int, int]] = []
    absorbing_edges: list[tuple[int, int, int, int]] = []
    last_band = len(layout.bands) - 1

    def add(quad: tuple[int, int, int, int], band: int) -> int:
        elements.append(quad)
        element_bands.append(band)
        return len(elements) - 1

    for band_index, band in enumerate(layout.bands):
        level_width = 3**band.level
        if not band.transition:
            for i0, i1 in pairwise(range(0, top_column_count + 1, level_width)):
                quad = (line_node(band_index + 1, i0), line_node(band_index + 1, i1),
                        line_node(band_index, i1), line_node(band_index, i0))  # fmt: skip
                element = add(quad, band_index)
                if i0 == 0:
                    if layout.axisymmetric:
                        axial_edges.append((element, quad[0], quad[3]))
                    else:
                        absorbing_edges.append((element, quad[0], quad[3], 4))
                if i1 == top_column_count:
                    absorbing_edges.append((element, quad[1], quad[2], 2))
                if band_index == last_band:
                    absorbing_edges.append((element, quad[0], quad[1], 1))
            continue
        for i0 in range(0, top_column_count, 3 * level_width):
            top_nodes = [line_node(band_index, i0 + q * level_width) for q in range(4)]
            bottom_left, bottom_right = (
                line_node(band_index + 1, i0),
                line_node(band_index + 1, i0 + 3 * level_width),
            )
            r1, r2 = float(r[i0 + level_width]), float(r[i0 + 2 * level_width])
            bottom_edge = (bottom_left, bottom_right)
            if i0 == 0 and layout.axisymmetric:  # on the axis: five elements, three along it
                axis_node_1 = inner_node(0.0, (top_nodes[0], top_nodes[0]), bottom_edge, 2 / 3)
                axis_node_2 = inner_node(0.0, (top_nodes[0], top_nodes[0]), bottom_edge, 1 / 3)
                centre_node = inner_node(
                    (r1 + r2) / 2, (top_nodes[1], top_nodes[2]), bottom_edge, 2 / 3
                )
                axis_side_node = inner_node(
                    0.75 * r1, (top_nodes[0], top_nodes[1]), bottom_edge, 1 / 3
                )
                axis_element_1 = add(
                    (bottom_left, bottom_right, centre_node, axis_node_1), band_index
                )
                axis_element_2 = add(
                    (axis_node_1, centre_node, axis_side_node, axis_node_2), band_index
                )
                axis_element_3 = add(
                    (axis_node_2, axis_side_node, top_nodes[1], top_nodes[0]), band_index
                )
                axial_edges += [
                    (axis_element_1, bottom_left, axis_node_1),
                    (axis_element_2, axis_node_1, axis_node_2),
                    (axis_element_3, axis_node_2, top_nodes[0]),
                ]
                right_element = add(
                    (centre_node, bottom_right, top_nodes[3], top_nodes[2]), band_index
                )
                add((centre_node, top_nodes[2], top_nodes[1], axis_side_node), band_index)
            else:
                inner_left = inner_node(r1, (top_nodes[1], top_nodes[1]), bottom_edge, 0.5)
                inner_right = inner_node(r2, (top_nodes[2], top_nodes[2]), bottom_edge, 0.5)
                add((bottom_left, bottom_right, inner_right, inner_left), band_index)
                element = add((bottom_left, inner_left, top_nodes[1], top_nodes[0]), band_index)
                if i0 == 0:  # a section's left
                    absorbing_edges.append((element, bottom_left, top_nodes[0], 4))
                add((inner_left, inner_right, top_nodes[2], top_nodes[1]), band_index)
                right_element = add(
                    (inner_right, bottom_right, top_nodes[3], top_nodes[2]), band_index
                )
            if i0 + 3 * level_width == top_column_count:
                absorbing_edges.append((right_element, bottom_right, top_nodes[3], 2))

    node_positions = np.array(nodes)
    element_nodes = np.array(elements, dtype=np.int64)
    corners = node_positions[element_nodes]
    convex = np.ones(len(elements), dtype=bool)
    for i in range(4):
        previous_corners, these_corners, next_corners = (
            corners[:, i - 1],
            corners[:, i],
            corners[:, (i + 1) % 4],
        )
        cross_products = (these_corners[:, 0] - previous_corners[:, 0]) * (
            next_corners[:, 1] - these_corners[:, 1]
        ) - (these_corners[:, 1] - previous_corners[:, 1]) * (
            next_corners[:, 0] - these_corners[:, 0]
        )
        convex &= cross_products > 0
    element_band_indices = np.array(element_bands)
    folded_bands = {int(band_index) for band_index in element_band_indices[~convex]}
    if any(not layout.bands[band_index].transition for band_index in folded_bands):
        raise AssertionError("A band of upright elements is not convex: the layers cross")
    if folded_bands:
        return _empty(), {layout.bands[band_index].span_index for band_index in folded_bands}

    element_spans = np.minimum(
        np.array([layout.bands[band_index].span_index for band_index in element_bands]),
        boundary_count,
    )
    on_axis = np.zeros(len(elements), dtype=bool)
    on_axis[[element for element, _, _ in axial_edges]] = True
    points = _points(corners, on_axis).reshape(-1, 2)
    layers = np.repeat(element_spans, GLL_POINT_COUNT * GLL_POINT_COUNT)
    point_properties = np.empty((points.shape[0], 3))
    order = np.argsort(points[:, 0], kind="stable")
    point_positions, starts = np.unique(points[order, 0], return_index=True)
    for x, point_indices in zip(point_positions.tolist(), np.split(order, starts[1:]), strict=True):
        point_properties[point_indices] = columns.point_properties(
            x, -points[point_indices, 1], layers[point_indices], layout.following
        )
    densities, compressional_velocities, shear_velocities = point_properties.T.reshape(
        3, len(elements), GLL_POINT_COUNT, GLL_POINT_COUNT
    )
    centres = corners.mean(axis=1)
    beyond = (centres[:, 0] < layout.left_pml_position) | (
        centres[:, 0] > layout.right_pml_position
    )
    below = -centres[:, 1] > layout.pml_depth
    regions = np.where(beyond & below, 3, np.where(below, 2, np.where(beyond, 1, 0)))
    pml_regions = np.column_stack((np.flatnonzero(regions), regions[regions > 0]))
    time_steps = (
        COURANT_NUMBER * _least_gll_distance(corners) / compressional_velocities.max(axis=(1, 2))
    )
    mesh = Mesh(
        node_positions=node_positions,
        element_nodes=element_nodes,
        densities=densities,
        compressional_velocities=compressional_velocities,
        shear_velocities=shear_velocities,
        axial_edges=np.array(axial_edges, dtype=np.int64).reshape(-1, 3),
        pml_regions=pml_regions.astype(np.int64),
        absorbing_edges=np.array(absorbing_edges, dtype=np.int64),
        surface_points=np.column_stack((r, 0.0 - surface_depths[:, 0])),
        max_time_step=float(time_steps.min()),
        axisymmetric=layout.axisymmetric,
    )
    return mesh, set()


def _on_edge(nodes: list[tuple[float, float]], edge: tuple[int, int], x: float) -> float:
    """z (m) at `x` (m) on the straight edge between the nodes `edge`."""
    (ra, za), (rb, zb) = nodes[edge[0]], nodes[edge[1]]
    return za if rb == ra else za + (x - ra) / (rb - ra) * (zb - za)


def _empty() -> Mesh:
    """No mesh (a layout whose transitions fold)."""
    empty = np.zeros((0, 2))
    empty_point_properties = np.zeros((0, GLL_POINT_COUNT, GLL_POINT_COUNT))
    return Mesh(
        node_positions=empty, element_nodes=empty, densities=empty_point_properties,
        compressional_velocities=empty_point_properties, shear_velocities=empty_point_properties,
        axial_edges=empty, pml_regions=empty, absorbing_edges=empty, surface_points=empty,
        max_time_step=math.nan, axisymmetric=True,
    )  # fmt: skip


def gll_points(mesh: Mesh) -> np.ndarray:
    """Each element's GLL points (m, GLL_POINT_COUNT, GLL_POINT_COUNT, 2: r, z in m), [eta][xi]
    as SPECFEM2D holds them, its corners' bilinear map of the nodes: GLL, GLJ along r in an
    element on the axis (its first and fourth nodes there)."""
    on_axis = np.isin(np.arange(len(mesh.element_nodes)), mesh.axial_edges[:, 0])
    return _points(mesh.node_positions[mesh.element_nodes], on_axis)


def _points(corners: np.ndarray, on_axis: np.ndarray) -> np.ndarray:
    """gll_points of the elements whose corners are `corners` (m, 4, 2), those `on_axis` (m,) on
    the axis."""
    points = _mapped(corners, _GLL_NODES)
    points[on_axis] = _mapped(corners[on_axis], _GLJ_NODES)
    return points.transpose(0, 2, 1, 3)


def _mapped(corners: np.ndarray, xi_nodes: np.ndarray) -> np.ndarray:
    """The bilinear map (m, xi, eta, 2: r, z in m) of the nodes `xi_nodes` along xi and GLL along
    eta in the elements whose corners are `corners` (m, 4, 2), counterclockwise from (-1, -1)."""
    xi_grid, eta_grid = np.meshgrid(xi_nodes, _GLL_NODES, indexing="ij")
    shape_functions = 0.25 * np.stack(
        [
            (1 - xi_grid) * (1 - eta_grid),
            (1 + xi_grid) * (1 - eta_grid),
            (1 + xi_grid) * (1 + eta_grid),
            (1 - xi_grid) * (1 + eta_grid),
        ],
        axis=-1,
    )  # (GLL_POINT_COUNT, GLL_POINT_COUNT, 4)
    return np.einsum("ijc,mcd->mijd", shape_functions, corners)


def _least_gll_distance(corners: np.ndarray) -> np.ndarray:
    """Each element's least distance (m) between neighbouring GLL points, its corners (m, 4, 2)
    counterclockwise from (-1, -1)."""
    points = _mapped(corners, _GLL_NODES)
    along = np.linalg.norm(np.diff(points, axis=1), axis=-1).min(axis=(1, 2))
    across = np.linalg.norm(np.diff(points, axis=2), axis=-1).min(axis=(1, 2))
    return np.minimum(along, across)
