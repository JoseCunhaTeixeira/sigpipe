"""Picking a curve inside a lasso: at each frequency, the energy maximum inside a lasso drawn on
the dispersion image (a lasso tool). The tracker's lasso (Picking.lasso_vertices) picks as it does,
from the cells and picks they share (peaks)."""

from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.dispersion.picking.peaks import lasso_cells, lasso_curve, lasso_picks
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.dispersion.picking import MIN_POINT_COUNT


def pick_lasso(
    image: DispersionImage, lasso_vertices: Sequence[tuple[float, float]], mode: int
) -> DispersionCurve:
    """The curve of `mode` picked on `image` inside `lasso_vertices`, its (frequency, velocity)
    vertices, closed as drawn: at each frequency, the velocity of the brightest peak of the
    image's column inside it (brightest_peaks), none where the lasso's edge cuts a ridge still
    rising there; their outliers replaced (replace_outliers), the curve smoothed through them,
    which it keeps (curve_from_picks), and resampled over wavelength run by run (resample_runs:
    nothing made up across a gap in the picks; a narrow curve finer, to keep MIN_POINT_COUNT
    points), its points kept inside the lasso. ValueError where fewer than MIN_POINT_COUNT stay,
    as a mode the tracker picks."""
    if len(lasso_vertices) < 3:
        raise ValueError("lasso_vertices must have at least 3 points")

    inside = lasso_cells(image, lasso_vertices)
    if np.count_nonzero(inside.any(axis=1)) < 2:
        raise ValueError("The lasso is too small to pick a curve. Draw it around a ridge.")

    rows, velocities_m_per_s = lasso_picks(image, inside)
    if rows.size < 2:
        raise ValueError(
            "The image peaks inside the lasso at fewer than 2 frequencies, too few to pick a "
            "curve. Draw it around a ridge."
        )
    new_curve = lasso_curve(
        image, rows, velocities_m_per_s, lasso_vertices, mode, min_point_count=MIN_POINT_COUNT
    )
    if new_curve is None:
        raise ValueError(
            "Too few of the curve's points stay inside the lasso to pick a curve. Draw it around "
            "more of the ridge."
        )
    return new_curve
