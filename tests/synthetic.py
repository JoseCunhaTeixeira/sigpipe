"""Synthetic profiles for the MASW layer, written as PAC keeps them: records (MiniSEED here), a
receiver_positions.yaml, and for shots a source_positions.yaml; a profile's processing in the
tests' windows, its steps changed, and run on them as PAC runs a profile."""

import threading
from pathlib import Path

import numpy as np
import yaml
from obspy import Stream as ObspyStream
from obspy import Trace, UTCDateTime

from sigpipe.applications.profile.manifest import RunManifest
from sigpipe.applications.profile.processing import ProfileProcessing
from sigpipe.applications.profile.runner import run_profile
from sigpipe.io.profile_folder import read_profile
from sigpipe.objects.acquisition.window import Windowing
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.files import Save
from sigpipe.pipelines.steps.records import Shift
from sigpipe.running.tasks import ProgressCallback

SAMPLING_FREQUENCY_HZ = 1_000.0  # Hz
N_RECEIVERS = 12
SPACING_M = 1.0  # m
VELOCITY_M_PER_S = 200.0  # m/s, the surface wave of the shots
FREQUENCY_HZ = 20.0  # Hz, the wavelet's center
SOURCES = {"1.mseed": -2.0, "2.mseed": 13.0}  # m, before the profile and past it


def _write(path: Path, xt: np.ndarray) -> None:
    traces = [
        Trace(
            data=row.astype(np.float32),
            header={
                "sampling_rate": SAMPLING_FREQUENCY_HZ,
                "starttime": UTCDateTime(0),
                "station": f"R{i:02d}",
            },
        )
        for i, row in enumerate(xt)
    ]
    ObspyStream(traces).write(str(path), format="MSEED")


def _wave(times_s: np.ndarray, source_x: float) -> np.ndarray:
    """A causal wavelet sent off at time 0 from `source_x`, moving out at VELOCITY: each
    receiver's trace over `times_s`."""
    offsets_m = np.abs(np.arange(N_RECEIVERS) * SPACING_M - source_x)
    xt = np.zeros((N_RECEIVERS, times_s.size))
    for i, offset_m in enumerate(offsets_m):
        tau_s = times_s - offset_m / VELOCITY_M_PER_S
        pulse = np.where(
            tau_s >= 0,
            tau_s * np.exp(-2 * FREQUENCY_HZ * tau_s) * np.cos(2 * np.pi * FREQUENCY_HZ * tau_s),
            0.0,
        )
        xt[i] = pulse / (np.exp(-1) / (2 * FREQUENCY_HZ)) / np.sqrt(offset_m)
    return xt


def _shot(source_x: float, rng: np.random.Generator) -> np.ndarray:
    """The wavelet moving out from `source_x`, over weak noise, 1 s long."""
    times_s = np.arange(int(SAMPLING_FREQUENCY_HZ)) / SAMPLING_FREQUENCY_HZ
    xt = rng.standard_normal((N_RECEIVERS, times_s.size)) * 0.01
    return xt + _wave(times_s, source_x)


def _ambient(rng: np.random.Generator) -> np.ndarray:
    """4 s of ambient noise: the wavelet sent off at random times from beyond the profile's start,
    as traffic at its end makes, its waves running one way (each segment's f-k ratio -0.29 to -0.36
    in the tests' windows), over weak noise."""
    times_s = np.arange(int(4 * SAMPLING_FREQUENCY_HZ)) / SAMPLING_FREQUENCY_HZ
    xt = rng.standard_normal((N_RECEIVERS, times_s.size)) * 0.01
    for start_s in rng.uniform(0.0, 3.9, size=16):
        xt += _wave(times_s - start_s, SOURCES["1.mseed"])
    return xt


def write_profiles(root: Path) -> None:
    """Two profiles in `root`: `shots` (active: two shots, one at each end) and `noise` (passive:
    4 s of ambient noise running one way, _ambient)."""
    rng = np.random.default_rng(0)
    receivers = [{"x_m": i * SPACING_M, "z_m": 0.0} for i in range(N_RECEIVERS)]

    shots = root / "shots"
    shots.mkdir()
    for name, x in SOURCES.items():
        _write(shots / name, _shot(x, rng))
    (shots / "receiver_positions.yaml").write_text(yaml.safe_dump(receivers), encoding="utf-8")
    (shots / "source_positions.yaml").write_text(
        yaml.safe_dump({name: {"x_m": x, "z_m": 0.0} for name, x in SOURCES.items()}),
        encoding="utf-8",
    )

    noise = root / "noise"
    noise.mkdir()
    _write(noise / "1.mseed", _ambient(rng))
    (noise / "receiver_positions.yaml").write_text(yaml.safe_dump(receivers), encoding="utf-8")


# The tests' windows: 6 receivers every 3, three windows on the 12 receivers.
WINDOWING = Windowing(receiver_count=6, receiver_step=3)
# The tests' profile processings, a YAML file a mode: <mode>.yaml.
PROCESSINGS = Path(__file__).parent / "processings"


def profile_processing(mode: str) -> ProfileProcessing:
    """The tests' processing of `mode`, in the tests' windows."""
    return ProfileProcessing.load(PROCESSINGS / f"{mode}.yaml").replace(windowing=WINDOWING)


def with_records(processing: ProfileProcessing, *steps: Step) -> ProfileProcessing:
    """`processing` with `steps` among its records' steps, as a muting adds them: a Shift first,
    the others after the detrending, before Save."""
    kept = processing.records.steps
    at = next(index for index, step in enumerate(kept) if isinstance(step, Save))
    shifts = tuple(step for step in steps if isinstance(step, Shift))
    others = tuple(step for step in steps if not isinstance(step, Shift))
    records = processing.records.replace(steps=(*shifts, *kept[:at], *others, *kept[at:]))
    return processing.replace(records=records)


def with_step(
    processing: ProfileProcessing, kind: type[Step], **changes: object
) -> ProfileProcessing:
    """`processing` with its steps of `kind` changed by `changes`."""

    def changed(pipeline: Pipeline) -> Pipeline:
        steps = pipeline.steps
        return pipeline.replace(
            steps=tuple(
                step.replace(**changes) if isinstance(step, kind) else step for step in steps
            )
        )

    return processing.replace(
        records=changed(processing.records), windows=changed(processing.windows)
    )


def run_synthetic_profile(
    records_folder: Path,
    processing_folder: Path,
    name: str,
    processing: ProfileProcessing,
    *,
    workers: int = 2,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> RunManifest:
    """`processing` run on profile `name` of `records_folder` into `processing_folder`, on `workers`
    processes, as PAC runs a profile."""
    return run_profile(
        processing,
        read_profile(records_folder / name),
        records_folder / name,
        processing_folder / name,
        workers=workers,
        on_progress=on_progress,
        stop=stop,
    )
