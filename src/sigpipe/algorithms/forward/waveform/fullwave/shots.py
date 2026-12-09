"""The full-wave shots: SPECFEM2D's (runs) for a line's shots, made together, their runs at once, the
records alone. SPECFEM2D is sigpipe's one waveform forward model, active shots only.

- A receiver reads the station at its offset from the shot, floored at half a spacing (a receiver
  at the shot: half a spacing on its right).
- Axisymmetric (the settings' geometry), a shot is a point source on the axis of one mesh
  (mesh.side_mesh), its ground spun round it: the line's, which must be the same all along
  (`unchanged`). A ground that changes along the line is refused before any run: it is run in
  plane strain.
- In plane strain, a shot is one run over the section around it (mesh.section_mesh), its source a
  force per metre across the section: its record is a line source's, and its waves spread less
  than a point source's (body waves as 1/√r, not 1/r; surface waves not at all, not as 1/√r: they
  fall by attenuation alone).
- A ground that is one column all along the line is run once: one run holds every distance the
  line's shots need.
- A run starts at the wavelet's onset, lead_time_s before its time zero (a band's: at it), and
  lasts the record's length from the time zero. Then TAPER_FRACTION of that more
  (MIN_TAPER_SAMPLE_COUNT samples at least), over which its waves are tapered out: they end at 0
  before they are differentiated and delayed, whether the record ends after them or not. A line's
  clean twin, its other noise draws and its other quantities read the same runs.
- The record is the run's vertical displacement at the receivers, or its velocity or acceleration
  (the record's quantity): the displacement differentiated there once or twice (`derivative`). It
  is delayed by the shot's time less the wavelet's lead (its spectrum shifted; nothing before the
  onset, what comes before the record's start dropped). Its amplitude is SPECFEM2D's own for a
  vertical force of 1 N (runs.AXISYMMETRIC_FORCE_FACTOR)."""

import math
import threading
from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import Mesh, section_mesh, side_mesh
from sigpipe.algorithms.forward.waveform.fullwave.runs import prepare, simulate
from sigpipe.objects.forward.modeling import ORDER, MotionQuantity, Specfem2D
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.grounds.drawing import ModelledGround
from sigpipe.objects.grounds.ground import Ground
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.running.tasks import ProgressCallback

# A run is tapered out over TAPER_FRACTION of the record's length after it, MIN_TAPER_SAMPLE_COUNT
# of the record's samples at least.
TAPER_FRACTION = 0.1
MIN_TAPER_SAMPLE_COUNT = 64
# Distances are rounded to this many decimals (m) to be read as one station.
_DISTANCE_DECIMAL_COUNT = 9
# The step (m) a ground is probed at to tell whether it is one column all along the line.
_PROBE_STEP_M = 0.25

# A run's ground (the one it meshes, read at its shot's position plus r), its shot's position (m
# along that ground) and its stations (m from the shot).
type _Plan = tuple[ModelledGround, float, np.ndarray]
# A column's layers, what its waves depend on (not its position nor its spread): their thicknesses,
# shear and compressional velocities and densities (None: not known), a value that tells columns
# apart.
type _Layers = tuple[
    tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...] | None
]


def synthesize_shots(
    ground: ModelledGround,
    source_positions_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    quality_factor: float | None,
    shot_times_s: Sequence[float],
    settings: Specfem2D,
    *,
    quantity: MotionQuantity,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[np.ndarray]:
    """The records (receivers, samples; float64) of the shots at `source_positions_m` (m along
    `ground`) at their `shot_times_s` (s), each `duration_s` (s) long at `sampling_frequency_hz`,
    their waves SPECFEM2D's by the `settings` (the module says how) and damped by `quality_factor`
    (None: elastic; runs.prepare), their runs made `workers` at once, their progress told and a
    stop heard (runs.simulate). ValueError before any run for an axisymmetric geometry on a ground that
    changes along the line."""
    plans, run_rows = shot_runs(ground, source_positions_m, receiver_positions_m, settings)
    taper_duration_s = _taper_duration(duration_s, sampling_frequency_hz)
    runs = [
        prepare(
            run_mesh(run_ground, shot_position_m, run_stations_m, wavelet, settings),
            run_stations_m,
            wavelet,
            quality_factor,
            sampling_frequency_hz,
            wavelet.lead_time_s + duration_s + taper_duration_s,
            settings,
        )
        for run_ground, shot_position_m, run_stations_m in plans
    ]
    seismograms = simulate(runs, workers, on_progress, stop)

    sample_count = round(duration_s * sampling_frequency_hz)
    records: list[np.ndarray] = []
    for shot_time_s, (run_index, rows) in zip(shot_times_s, run_rows, strict=True):
        traces = seismograms[run_index][rows].astype(np.float64)
        traces *= _taper(
            traces.shape[1],
            (wavelet.lead_time_s + duration_s) * sampling_frequency_hz,
            taper_duration_s * sampling_frequency_hz,
        )
        traces = derivative(traces, ORDER[quantity], sampling_frequency_hz)
        records.append(
            _delayed(
                traces,
                float(shot_time_s) - wavelet.lead_time_s,
                sample_count,
                sampling_frequency_hz,
            )
        )
    return records


def shot_runs(
    ground: ModelledGround,
    source_positions_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    settings: Specfem2D,
) -> tuple[list[_Plan], list[tuple[int, np.ndarray]]]:
    """The runs that make the shots at `source_positions_m` (m along `ground`) read at
    `receiver_positions_m`: each run's ground, its shot's position and its stations (m from the
    shot), and for each shot the run it is made by and the rows of that run's stations its
    receivers read. A ground that is one column
    all along the line is run once, its stations every distance the shots need; else, in plane
    strain, each shot is one run over the section around it. ValueError for an axisymmetric
    geometry on a ground that changes along the line: it is run in plane strain (the settings'
    geometry)."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    same_all_along = unchanged(ground)
    if settings.geometry == "axisymmetric" and not same_all_along:
        raise ValueError(
            "An axisymmetric run spins the ground round the shot, so the ground must be the same "
            "all along the line: a ground that changes is run in plane strain (the settings' "
            "geometry)"
        )
    stations_m = [station_positions(float(x), receiver_positions_m) for x in source_positions_m]
    if same_all_along:  # one ground: one run, its stations every distance needed
        run_stations_m = np.unique(np.abs(np.concatenate(stations_m)))
        plans: list[_Plan] = [(ground.column(0.0), 0.0, run_stations_m)]
        run_rows = [
            (0, np.searchsorted(run_stations_m, np.abs(shot_stations_m)))
            for shot_stations_m in stations_m
        ]
    else:  # plane strain: one run over the section around each shot
        plans = [
            (ground, float(x), np.unique(shot_stations_m))
            for x, shot_stations_m in zip(source_positions_m, stations_m, strict=True)
        ]
        run_rows = [
            (run_index, np.searchsorted(np.unique(shot_stations_m), shot_stations_m))
            for run_index, shot_stations_m in enumerate(stations_m)
        ]
    return plans, run_rows


def station_positions(source_position_m: float, receiver_positions_m: np.ndarray) -> np.ndarray:
    """The station each receiver at `receiver_positions_m` (m along the line) reads for the shot at
    `source_position_m` (m): its offset from the shot (m, signed: across a section, distances
    on a side), floored at half a receiver spacing (a receiver at the shot: half a spacing on its
    right) and rounded to be read as one station."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    receiver_spacing_m = float(np.median(np.diff(np.sort(receiver_positions_m))))
    offsets_m = receiver_positions_m - source_position_m
    return np.round(
        np.where(offsets_m >= 0, 1, -1) * np.maximum(np.abs(offsets_m), receiver_spacing_m / 2),
        _DISTANCE_DECIMAL_COUNT,
    )


def run_mesh(
    ground: ModelledGround,
    shot_position_m: float,
    station_positions_m: np.ndarray,
    wavelet: Wavelet,
    settings: Specfem2D,
) -> Mesh:
    """The mesh of a run of the shot at `shot_position_m` (m along `ground`) recording at
    `station_positions_m` (m from the shot), for the `wavelet`'s band: the shot's ground spun round
    it (mesh.side_mesh) in the settings' axisymmetric geometry, else its section (section_mesh)."""
    mesh_of = side_mesh if settings.geometry == "axisymmetric" else section_mesh
    return mesh_of(
        ground, shot_position_m, station_positions_m, wavelet.highest_frequency_hz,
        wavelet.min_frequency_hz, points_per_wavelength=settings.points_per_wavelength,
        pml_element_count=settings.pml_element_count,
    )  # fmt: skip


def unchanged(ground: Ground) -> bool:
    """Whether `ground` is one column all along the line, its layers and its surface's elevation:
    everywhere (no span), or at every _PROBE_STEP_M (m) over the span
    it changes within and a step past its ends."""
    span_m = ground.span_m
    if span_m is None:
        return True
    start_m, end_m = span_m
    positions_m = np.arange(start_m - _PROBE_STEP_M, end_m + 2 * _PROBE_STEP_M, _PROBE_STEP_M)

    def column_key(position_m: float) -> tuple[_Layers, float]:
        column = ground.column(position_m)
        return _layers(column), column.position.z_m

    first = column_key(float(positions_m[0]))
    return all(column_key(float(position_m)) == first for position_m in positions_m[1:])


def _layers(column: VelocityModel) -> _Layers:
    """`column`'s layers, as a value to compare."""
    return (
        tuple(column.thicknesses_m.tolist()),
        tuple(column.shear_velocities_m_per_s.tolist()),
        tuple(column.compressional_velocities_m_per_s.tolist()),
        None if column.densities_kg_per_m3 is None else tuple(column.densities_kg_per_m3.tolist()),
    )


def derivative(traces: np.ndarray, order: int, sampling_frequency_hz: float) -> np.ndarray:
    """`traces` (receivers, samples at `sampling_frequency_hz`) differentiated `order` times in
    time, as a periodic record: their spectrum times (i2πf)^order; the traces themselves where order
    is 0."""
    if order == 0:
        return traces
    sample_count = traces.shape[1]
    frequencies_hz = np.fft.rfftfreq(sample_count, 1 / sampling_frequency_hz)
    spectrum = np.fft.rfft(traces, axis=1) * (2j * np.pi * frequencies_hz) ** order
    return np.fft.irfft(spectrum, sample_count, axis=1)


def _taper_duration(kept_duration_s: float, sampling_frequency_hz: float) -> float:
    """How long (s) a run's waves are tapered out over after the first `kept_duration_s` of it:
    TAPER_FRACTION of that, or MIN_TAPER_SAMPLE_COUNT of the record's samples if more, so that
    the record resolves the taper (its derivative and its delay would ring round a sharper
    one)."""
    return max(TAPER_FRACTION * kept_duration_s, MIN_TAPER_SAMPLE_COUNT / sampling_frequency_hz)


def _taper(sample_count: int, kept_sample_count: float, taper_sample_count: float) -> np.ndarray:
    """1 up to sample `kept_sample_count`, a half cosine down to 0 over the `taper_sample_count`
    samples after it, 0 then."""
    fractions = np.clip(
        (np.arange(sample_count) - kept_sample_count) / max(taper_sample_count, 1.0), 0.0, 1.0
    )
    return 0.5 * (1 + np.cos(np.pi * fractions))


def _delayed(
    traces: np.ndarray, delay_s: float, sample_count: int, sampling_frequency_hz: float
) -> np.ndarray:
    """`traces` (receivers, samples from its start) delayed by `delay_s` (s; below 0, advanced) into
    a record of sample_count samples: its spectrum shifted, nothing before its start, what is
    advanced before the record's start dropped, cut at the record's end."""
    record = np.zeros((traces.shape[0], sample_count))
    if delay_s == 0:
        kept_count = min(sample_count, traces.shape[1])
        record[:, :kept_count] = traces[:, :kept_count]
        return record
    # what is shifted past either end lands there
    room_count = math.ceil(abs(delay_s) * sampling_frequency_hz) + 1
    padded_sample_count = traces.shape[1] + room_count
    frequencies_hz = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency_hz)
    spectrum = np.fft.rfft(traces, padded_sample_count, axis=1) * np.exp(
        -2j * np.pi * frequencies_hz * delay_s
    )
    shifted = np.fft.irfft(spectrum, padded_sample_count, axis=1)
    if delay_s > 0:
        shifted[:, : room_count - 1] = 0.0  # before its start
    else:
        shifted[:, traces.shape[1] + 1 :] = 0.0  # advanced before the record's start, wrapped round
    kept_count = min(sample_count, padded_sample_count)
    record[:, :kept_count] = shifted[:, :kept_count]
    return record
