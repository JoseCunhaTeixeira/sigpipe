from collections.abc import Callable

from sigpipe.algorithms.picking.dispersion.curve import pick_curves
from sigpipe.algorithms.picking.dispersion.lasso import pick_lasso
from sigpipe.algorithms.picking.dispersion.tracking import pick_tracking
from sigpipe.algorithms.picking.stream.arrival import pick_arrivals
from sigpipe.objects.dispersion import DispersionCurve, DispersionCurves
from sigpipe.objects.stream import Stream

# Each gives the curves it picks on an image: those of its labels, its lasso's one, its modes.
DISPERSION_PICKING_METHODS: dict[str, Callable[..., DispersionCurves | DispersionCurve | None]] = {
    "maximum": pick_curves,  # within bounds: a box
    "lasso": pick_lasso,  # within a polygon: a lasso
    "tracking": pick_tracking,  # automatic: the ridge tracker
}

STREAM_PICKING_METHODS: dict[str, Callable[..., Stream]] = {
    "maximum": pick_arrivals,
}
