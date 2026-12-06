from pathlib import Path

from sigpipe.base.inversion import InversionResult
from sigpipe.dataio.inversion.forward import MODEL_NAMES


def save_inversion_result(result: InversionResult, path: Path) -> None:
    """Each of `result`'s models (MODEL_NAMES) as its own file beside `path`, named
    `<path's stem>_<model>.json`."""
    for name in MODEL_NAMES:
        getattr(result, name).save(path.with_name(f"{path.stem}_{name}.json"))
