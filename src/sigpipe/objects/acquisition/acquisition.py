"""An acquisition: a source and its receivers, of a kind that says how its offsets and middle
are measured (any: neither; planar: over a plane; linear: along a profiled line), its JSON
keeping its kind (`AnyAcquisition`, read back of its class). Two acquisitions are equal when they
are of one kind on the same points."""

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.model import Model


class Acquisition(Model):
    """Source/receiver positions with no assumption about their geometry.

    Offsets and a representative "middle" position depend on whether the
    receivers are scattered over a plane or strung along a profiled line,
    so the base class can't compute either without guessing -- use
    PlanarAcquisition or LinearAcquisition for that.
    """

    kind: Literal["any"] = "any"
    source: Coordinate
    receivers: tuple[Coordinate, ...]

    @property
    def offsets_m(self) -> np.ndarray:
        """Source-to-receiver distances.

        Not implemented on the base class: whether this is a straight
        chord or a distance along a topographic profile depends on the
        geometry, which only a concrete subclass knows.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement offsets. Use PlanarAcquisition or "
            "LinearAcquisition."
        )

    @property
    def mid_position_m(self) -> Coordinate:
        """Representative 'middle' position of this acquisition.

        Not implemented on the base class: a centroid is right for a
        scattered array but wrong for a profiled line on irregular
        topography, and only a concrete subclass knows which applies.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement mid_position_m. Use PlanarAcquisition or "
            "LinearAcquisition."
        )

    @property
    def xmid_m(self) -> float:
        return self.mid_position_m.x_m


class PlanarAcquisition(Acquisition):
    """An Acquisition scattered over a 2D (x, y) plane with no meaningful
    elevation/topography -- e.g. a passive beamforming array.

    offsets is the straight-line source-to-receiver chord and mid_position_m
    is the centroid of source and receivers together, correct when there's
    no implied travel path or ordering between them.
    """

    kind: Literal["planar"] = "planar"  # pyright: ignore[reportIncompatibleVariableOverride]

    @model_validator(mode="after")
    def _flat(self) -> Self:
        elevations_m = [point.z_m for point in (self.source, *self.receivers)]
        if any(
            abs(elevation_m - elevations_m[0]) > POSITION_MARGIN_M for elevation_m in elevations_m
        ):
            raise ValueError(
                "PlanarAcquisition needs all z coordinates equal (no topography). Got "
                f"{sorted(set(elevations_m))}."
            )
        return self

    @property
    def offsets_m(self) -> np.ndarray:
        return np.array([self.source.distance_to(receiver) for receiver in self.receivers])

    @property
    def mid_position_m(self) -> Coordinate:
        """Centroid of source and receivers together.

        Unlike a linear survey's receiver line -- which the source sits
        outside of by construction -- a planar acquisition's source is
        just another point in the same scattered footprint, so it belongs
        in the center of mass rather than being excluded from it. Rounded to
        POSITION_DECIMAL_COUNT: its float noise gone.
        """
        coordinates = [self.source, *self.receivers]
        return Coordinate(
            x_m=float(np.mean([point.x_m for point in coordinates])),
            y_m=float(np.mean([point.y_m for point in coordinates])),
            z_m=float(np.mean([point.z_m for point in coordinates])),
        ).rounded()


class LinearAcquisition(Acquisition):
    """An Acquisition whose receivers (and source) lie along a single
    profiled line in (x, z) -- the standard MASW/refraction survey layout.

    offsets and mid_position_m follow the ground-surface arc rather than
    straight chords/centroid, since that's the path a surface wave (and
    the physical receiver line) actually takes over real topography.
    """

    kind: Literal["linear"] = "linear"  # pyright: ignore[reportIncompatibleVariableOverride]

    @model_validator(mode="after")
    def _on_a_line(self) -> Self:
        y_positions_m = [point.y_m for point in (self.source, *self.receivers)]
        if any(abs(y_m - y_positions_m[0]) > POSITION_MARGIN_M for y_m in y_positions_m):
            raise ValueError(
                "LinearAcquisition needs all y coordinates equal, with x and z as the topography. "
                f"Got {sorted(set(y_positions_m))}."
            )
        return self

    @property
    def offsets_m(self) -> np.ndarray:
        """Source-to-receiver distances along the (x, z) ground-surface
        profile through the receivers and source (ordered by x), not as
        straight chords -- the physically correct travel distance for a
        surface wave on irregular topography.
        """
        points = (self.source, *self.receivers)
        order, distances_m = _along_the_profile(points)
        arc_lengths_m = np.empty(len(points))
        arc_lengths_m[order] = distances_m
        return np.abs(arc_lengths_m[1:] - arc_lengths_m[0])

    @property
    def mid_position_m(self) -> Coordinate:
        """Point at the geometric middle of the receiver line, located by
        arc length along the (x, z) ground-surface profile.

        A centroid or min/max average of the receivers only gives the
        right answer on flat or mildly-sloped ground -- on irregular
        topography the highest and lowest points in a window are rarely
        at its middle, so those averages can land far from the receiver
        line entirely. Walking the arc length instead finds the point
        that actually splits the receiver line in half.

        The source is deliberately excluded, unlike PlanarAcquisition's
        centroid: window building keeps the source outside the receiver
        line by construction, so folding it in here would pull the
        midpoint off the line instead of finding its actual middle.

        Between two receivers, it is rounded to POSITION_DECIMAL_COUNT: its float noise gone.
        """
        if len(self.receivers) == 1:
            return self.receivers[0]
        order, distances_m = _along_the_profile(self.receivers)
        receivers = [self.receivers[index] for index in order]
        half_m = float(distances_m[-1]) / 2
        for index in range(1, len(distances_m)):
            if distances_m[index] >= half_m:
                before_m, after_m = float(distances_m[index - 1]), float(distances_m[index])
                segment_m = after_m - before_m
                fraction = (half_m - before_m) / segment_m if segment_m > 0 else 0.0
                before, after = receivers[index - 1], receivers[index]
                return (before + (after - before) * fraction).rounded()
        return receivers[-1]


def _along_the_profile(points: Sequence[Coordinate]) -> tuple[list[int], np.ndarray]:
    """The order of `points` by x (stable), and the distance (m) of each, in that order, from the
    first along the (x, z) profile through them: the ground's path between them, whatever the
    order they are given in."""
    order = sorted(range(len(points)), key=lambda index: points[index].x_m)
    ordered = [points[index] for index in order]
    steps_m = [
        math.hypot(after.x_m - before.x_m, after.z_m - before.z_m)
        for before, after in pairwise(ordered)
    ]
    return order, np.concatenate(([0.0], np.cumsum(steps_m)))


# An acquisition of any kind, read back of its kind's class.
AnyAcquisition = Annotated[
    Acquisition | PlanarAcquisition | LinearAcquisition, Field(discriminator="kind")
]


def known_acquisition[A: Acquisition](acquisition: A | None) -> A:
    """`acquisition` (a record's, an image's), where it is known; ValueError where it is not
    (None): what needs its source and receivers cannot run without them."""
    if acquisition is None:
        raise ValueError("The source and receivers are not known (None). They are needed here.")
    return acquisition
