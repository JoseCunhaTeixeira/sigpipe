"""A line's composite images, one per receiver: the images of its windows of every length on the
ladder blended frequency by frequency, up to the longest length its ground keeps consistent."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime

from sigpipe.masw.composite import CompositeRules, compose_line
from sigpipe.masw.composite.run import COMPOSITE_FILE
from sigpipe.masw.presets import make_preset, resolve_preset
from sigpipe.masw.profiles import load_profile
from sigpipe.masw.runs import load_image
from sigpipe.masw.runs.processing import RECORDS_FOLDER, preprocess_records
from sigpipe.masw.workspace import Folders

SAMPLING = 1000.0
RECEIVERS = 40
SPACING = 1.0
SOURCES = {"1.mseed": -2.0, "2.mseed": 41.0}


def _write_line(root: Path, name: str, velocity_at: dict[str, float] | None = None) -> None:
    """A line of RECEIVERS receivers, a shot off each end: a wavelet moving out at 200 m/s, or,
    with `velocity_at` ({"split": x, "right": v}), at v past x."""
    rng = np.random.default_rng(1)
    folder = root / name
    folder.mkdir()
    ts = np.arange(int(SAMPLING)) / SAMPLING
    xs = np.arange(RECEIVERS) * SPACING
    for file, source in SOURCES.items():
        xt = rng.standard_normal((RECEIVERS, ts.size)) * 0.005
        for i, x in enumerate(xs):
            v = 200.0
            if velocity_at is not None and x >= velocity_at["split"]:
                v = velocity_at["right"]
            tau = ts - abs(x - source) / v
            pulse = np.where(tau >= 0, tau * np.exp(-60 * tau) * np.cos(2 * np.pi * 30 * tau), 0.0)
            # Its peak 1 (tau e^(-60 tau) reaches e^-1 / 60), decaying as 1/sqrt(offset).
            xt[i] += pulse / (np.exp(-1) / 60) / np.sqrt(abs(x - source))
        traces = [
            Trace(
                data=row.astype(np.float32),
                header={"sampling_rate": SAMPLING, "starttime": UTCDateTime(0), "station": f"R{k}"},
            )
            for k, row in enumerate(xt)
        ]
        ObspyStream(traces).write(str(folder / file), format="MSEED")
    (folder / "receiver_positions.yaml").write_text(
        yaml.safe_dump([{"x": float(x), "z": 0.0} for x in xs]), encoding="utf-8"
    )
    (folder / "source_positions.yaml").write_text(
        yaml.safe_dump({file: {"x": x, "z": 0.0} for file, x in SOURCES.items()}), encoding="utf-8"
    )


def _composed(tmp_path: Path, name: str, velocity_at: dict[str, float] | None = None) -> Path:
    inputs = tmp_path / "input"
    inputs.mkdir(exist_ok=True)
    _write_line(inputs, name, velocity_at)
    workspace = Folders(input_dir=inputs, output_dir=tmp_path / "output")
    profile = load_profile(name, workspace)
    preset = resolve_preset(make_preset("active", None), profile)
    run_folder = tmp_path / "output" / name / "run"
    run_folder.mkdir(parents=True)
    preprocess_records(preset, profile, run_folder, workers=1)
    compose_line(profile, preset, run_folder / RECORDS_FOLDER, run_folder, CompositeRules())
    return run_folder


@pytest.fixture(scope="module")
def homogeneous(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _composed(tmp_path_factory.mktemp("homogeneous"), "line")


def _windows(run_folder: Path) -> list[Path]:
    return sorted(run_folder.glob("xmid_*"), key=lambda folder: float(folder.name[5:]))


def test_every_receiver_gets_one_composite_image_in_pacs_layout(homogeneous: Path) -> None:
    windows = _windows(homogeneous)
    assert [float(one.name[5:]) for one in windows] == [float(x) for x in range(2, RECEIVERS - 2)]
    for folder in windows:
        assert (folder / "DispersionImage_0000.hdf5").exists()
        assert (folder / "DispersionImage_0000.png").exists()
        assert (folder / "window.json").exists()
        assert (folder / COMPOSITE_FILE).exists()
    line = json.loads((homogeneous / COMPOSITE_FILE).read_text())
    assert line["ladder"] == [5, 9, 17]


def test_the_composite_ridge_is_the_waves_velocity(homogeneous: Path) -> None:
    image = load_image(homogeneous / "xmid_20.00")
    band = (image.fs >= 20) & (image.fs <= 60)
    # Where a ridge can lie: wavelengths of a receiver spacing or more (under it, its aliases).
    searched = image.vs[None, :] >= SPACING * image.fs[band][:, None]
    peaks = image.vs[np.argmax(np.where(searched, image.fv_map[band], 0.0), axis=1)]
    assert np.allclose(peaks, 200.0, rtol=0.05)


def test_the_middle_reaches_the_longest_rung_and_the_ends_shorter_ones(homogeneous: Path) -> None:
    def top(x: float) -> int:
        return json.loads((homogeneous / f"xmid_{x:.2f}" / COMPOSITE_FILE).read_text())["top"]

    assert top(20.0) == 17
    assert top(3.0) == 5
    assert top(5.0) == 9


def test_a_lateral_change_lowers_the_longest_rung_across_it(tmp_path: Path) -> None:
    run_folder = _composed(tmp_path, "changing", {"split": 20.0, "right": 300.0})
    across = json.loads((run_folder / "xmid_20.00" / COMPOSITE_FILE).read_text())
    assert across["top"] < 17


def test_a_step_composes_every_step_th_position_alone(tmp_path: Path) -> None:
    inputs = tmp_path / "input"
    inputs.mkdir()
    _write_line(inputs, "stepped")
    profile = load_profile("stepped", Folders(input_dir=inputs, output_dir=tmp_path / "output"))
    preset = resolve_preset(make_preset("active", None), profile)
    run_folder = tmp_path / "output" / "stepped" / "run"
    run_folder.mkdir(parents=True)
    preprocess_records(preset, profile, run_folder, workers=1)

    composed = compose_line(
        profile, preset, run_folder / RECORDS_FOLDER, run_folder, CompositeRules(), step=8
    )

    assert [outcome.xmid for outcome in composed.outcomes] == [2.0, 10.0, 18.0, 26.0, 34.0]
    assert [float(one.name[5:]) for one in _windows(run_folder)] == [2.0, 10.0, 18.0, 26.0, 34.0]
    # Their halves' images were made for the comparison, not saved as positions of their own.
    assert json.loads((run_folder / "xmid_18.00" / COMPOSITE_FILE).read_text())["top"] == 17


def test_the_composite_is_the_same_every_time(homogeneous: Path, tmp_path: Path) -> None:
    again = _composed(tmp_path, "line")
    for first, second in zip(_windows(homogeneous), _windows(again), strict=True):
        assert np.array_equal(load_image(first).fv_map, load_image(second).fv_map)
