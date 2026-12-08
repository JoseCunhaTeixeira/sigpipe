"""A window's inversion measured in its folder: sigpipe.algorithms.measures.model's measures of
its result against the curves picked there, and its report beside it (those measures against
sigpipe's limits: ModelReport)."""

import logging
from pathlib import Path

from sigpipe.algorithms.measures.model import measure_inversion, measure_model, model_depth
from sigpipe.dataio.dispersion.picks import load_curves
from sigpipe.dataio.inversion.files import RESULT_FILE
from sigpipe.dataio.run.reports import report_path
from sigpipe.objects.inversion import FreeLayers, InversionResult
from sigpipe.objects.limits import ModelLimits

logger = logging.getLogger(__name__)


def save_model_report(
    folder: Path, result: InversionResult, output_folder: Path | None = None
) -> None:
    """`result`, the inversion of window folder `folder`, measured as it ran, at sigpipe's limits:
    its report beside it (or in `output_folder`, a staging folder). One that cannot be measured
    (no mode 0 picked in `folder` to measure it against) has none, logged."""
    out = output_folder or folder
    limits = ModelLimits()
    try:
        measures = measure_inversion(result, load_curves(folder), limits)
    except OSError, ValueError:
        logger.warning("The inversion of %s was not measured", folder.name, exc_info=True)
        report_path(out / RESULT_FILE).unlink(missing_ok=True)
        return
    ran = result.prior
    report = measure_model(measures, limits, model_depth(ran), isinstance(ran, FreeLayers))
    report.save(report_path(out / RESULT_FILE))
