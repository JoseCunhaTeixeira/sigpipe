"""An acquisition: a source and its receivers, of a kind that says how its offsets and middle
are measured (any: neither; planar: over a plane; linear: along a profiled line), its JSON
keeping its kind (`AnyAcquisition`, read back of its class)."""

import math
from itertools import pairwise
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from sigpipe.objects.coordinate import UNKNOWN_COORDINATE, Coordinate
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

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Acquisition):
            return NotImplemented

        return self.source == other.source and self.receivers == other.receivers

    def __hash__(self) -> int:
        """By its points, as it compares: an acquisition of another kind on them is equal."""
        return hash((self.source, self.receivers))

    @property
    def is_unknown(self) -> bool:
        return self.source.is_unknown or any(r.is_unknown for r in self.receivers)

    @property
    def offsets_m(self) -> np.ndarray:
        """Source-to-receiver distances.

        Not implemented on the base class: whether this is a straight
        chord or a distance along a topographic profile depends on the
        geometry, which only a concrete subclass knows.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement offsets; "
            "use PlanarAcquisition or LinearAcquisition"
        )

    @property
    def mid_position_m(self) -> Coordinate:
        """Representative 'middle' position of this acquisition.

        Not implemented on the base class: a centroid is right for a
        scattered array but wrong for a profiled line on irregular
        topography, and only a concrete subclass knows which applies.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement mid_position_m; "
            "use PlanarAcquisition or LinearAcquisition"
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
        # Source must be known too, not just receivers: offsets and
        # mid_position_m both fold the source into their math, so an unknown
        # (NaN) source would silently poison every result instead of
        # failing where the bad input actually is.
        if any(p.is_unknown for p in (self.source, *self.receivers)):
            raise ValueError(
                "PlanarAcquisition requires the source and all receivers to have known positions"
            )

        zs = [p.z_m for p in (self.source, *self.receivers)]
        if not np.allclose(zs, zs[0]):
            raise ValueError(
                "PlanarAcquisition requires all z coordinates to be equal "
                f"(no topography), got {sorted(set(zs))}"
            )
        return self

    @property
    def offsets_m(self) -> np.ndarray:
        return np.array([self.source.distance_to(r) for r in self.receivers])

    @property
    def mid_position_m(self) -> Coordinate:
        """Centroid of source and receivers together.

        Unlike a linear survey's receiver line -- which the source sits
        outside of by construction -- a planar acquisition's source is
        just another point in the same scattered footprint, so it belongs
        in the center of mass rather than being excluded from it.
        """
        coordinates = [self.source, *self.receivers]
        return Coordinate(
            x_m=float(np.mean([r.x_m for r in coordinates])),
            y_m=float(np.mean([r.y_m for r in coordinates])),
            z_m=float(np.mean([r.z_m for r in coordinates])),
        )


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
        # Source must be known too, not just receivers: the arc-length walk
        # below includes the source, so an unknown (NaN) source would
        # silently poison every offset/mid_position_m result instead of
        # failing where the bad input actually is.
        if any(p.is_unknown for p in (self.source, *self.receivers)):
            raise ValueError(
                "LinearAcquisition requires the source and all receivers to have known positions"
            )

        ys = [p.y_m for p in (self.source, *self.receivers)]
        if not np.allclose(ys, ys[0]):
            raise ValueError(
                "LinearAcquisition requires all y coordinates to be equal "
                f"(needs x and z as topography), got {sorted(set(ys))}"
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
        order = sorted(range(len(points)), key=lambda i: points[i].x_m)
        ordered = [points[i] for i in order]

        cumulative = [0.0]
        for a, b in pairwise(ordered):
            cumulative.append(cumulative[-1] + math.hypot(b.x_m - a.x_m, b.z_m - a.z_m))

        arc_length = [0.0] * len(points)
        for sorted_pos, original_idx in enumerate(order):
            arc_length[original_idx] = cumulative[sorted_pos]

        source_arc = arc_length[0]
        receiver_arcs = np.array(arc_length[1:])
        result: np.ndarray = np.abs(receiver_arcs - source_arc)
        return result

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
        """
        receivers = self.receivers
        if len(receivers) == 1:
            return receivers[0]

        cumulative = [0.0]
        for a, b in pairwise(receivers):
            cumulative.append(cumulative[-1] + math.hypot(b.x_m - a.x_m, b.z_m - a.z_m))

        half = cumulative[-1] / 2
        for i in range(1, len(cumulative)):
            if cumulative[i] >= half:
                segment = cumulative[i] - cumulative[i - 1]
                t = (half - cumulative[i - 1]) / segment if segment > 0 else 0.0
                a, b = receivers[i - 1], receivers[i]
                return Coordinate(
                    x_m=a.x_m + t * (b.x_m - a.x_m),
                    y_m=a.y_m + t * (b.y_m - a.y_m),
                    z_m=a.z_m + t * (b.z_m - a.z_m),
                )

        return receivers[-1]


UNKNOWN_ACQUISITION = Acquisition(
    source=UNKNOWN_COORDINATE,
    receivers=(UNKNOWN_COORDINATE,),
)

# An acquisition of any kind, read back of its kind's class.
AnyAcquisition = Annotated[
    Acquisition | PlanarAcquisition | LinearAcquisition, Field(discriminator="kind")
]
