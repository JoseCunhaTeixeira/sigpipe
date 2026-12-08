"""The full-wave shots: SPECFEM2D's (runs) for a line's shots, made together, their runs at
once. Each shot is made by the modal generator too (modal.shots), for its truth and its level.

- A receiver reads the station at its offset from the shot, floored at half a spacing as the
  modal generator floors it (a receiver at the shot: half a spacing on its right).
- Axisymmetric (the settings' geometry), a side of a shot is its receivers on one side of it: those
  at it and past it run on the ground at source_x + r, those before it on the ground at
  source_x - r, each side on its own mesh (mesh.side_mesh).
- In plane strain, a shot is one run over the section around it (mesh.section_mesh),
  and its record, a line source's, is turned into a point source's (point_source): each trace's
  spectrum times √(iω·p/(2π·r)) at its distance r, p the slowness of mode 0 along its path at each
  frequency (the modal generator's, at GRID's frequencies over the wavelet's band, held beyond
  them). That is the far-field ratio of a point source's surface waves to a line source's:
  within 1 % of a point source's past a wavelength of mode 0 at the band's low edge, 3.5 % at a
  quarter of one (a half-space); the other modes and the body waves are turned as mode 0 is.
- A ground that is one column all along the line is run once: one run holds every distance the
  line's shots need.
- A run starts at the wavelet's onset, lead_time before its time zero (a band's: at it), and lasts
  until the surface waves have passed: RUN_END_FACTOR times the latest end of the surface-wave
  windows of the modal shot at time 0 in displacement whose modes are the content's and mode 0
  over the wavelet's band (the slowest waves, whatever the content excites), or the record's
  length if that is less, from the time zero, then TAPER_FRACTION of that more
  (MIN_TAPER_SAMPLE_COUNT samples at least), over which its waves are tapered out: they end at 0
  before they are turned, differentiated and delayed, whether the record ends after them or not.
  A line's clean twin, its other noise draws and its other quantities read the same runs.
- The record is the run's vertical displacement at the receivers, or its velocity or acceleration
  (the record's quantity): the displacement differentiated there once or twice (its spectrum times
  (i2πf)^n, modal.shots.derivative), as the modal shot is. It is delayed by the shot's time less the
  wavelet's lead (its spectrum shifted; nothing before the onset, what comes before the record's
  start dropped), and scaled so that its level (surface_level) is the modal shot's in its quantity:
  the noise a line adds to it is the modal line's. Its force and its sign are the modal shot's
  (runs): its surface waves are the modal ones, in phase.
- Its truth: the modal shot's surface-wave windows, and the arrival times of every body wave
  of the ground under the shot (body_arrivals), whatever the content, since the physics excites
  them all; no air wave. Its surface and body waves cannot be told apart: both are NaN. Of the
  content only quality_factor applies; the modes and arrivals are the physics' own."""

import math
import threading
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.mesh import (
    PROBE_STEP,
    Mesh,
    section_mesh,
    side_mesh,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import Run, prepare, simulate
from sigpipe.algorithms.forward.waveform.modal.paths import GRID, slowness_along
from sigpipe.algorithms.forward.waveform.modal.shots import (
    body_arrivals,
    derivative,
    modal_shot,
    surface_level,
)
from sigpipe.objects.forward.modeling import (
    ORDER,
    ModeExcitation,
    MotionQuantity,
    ShotContent,
    ShotTruth,
    Specfem2D,
)
from sigpipe.objects.forward.wavelet import Wavelet
from sigpipe.objects.grounds.ground import AnyGround
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Array, Model
from sigpipe.running.tasks import ProgressCallback

# A run lasts RUN_END_FACTOR times the latest end of its surface-wave windows, then tapers out over
# TAPER_FRACTION of that, MIN_TAPER_SAMPLE_COUNT of the record's samples at least.
RUN_END_FACTOR = 1.5
TAPER_FRACTION = 0.1
MIN_TAPER_SAMPLE_COUNT = 64
# Distances are rounded to this many decimals (m) to be read as one station.
_DISTANCE_DECIMALS = 9

type ColumnAt = Callable[[float], VelocityModel]


class Part(Model):
    """A part of a shot's runs: the shot (its number among the line's, from 0), the
    `receiver_indices` it records (their numbers), their `station_positions` (m from the shot
    along its mesh: distances on a side, signed across a section) and its `side`: 1 the shot's
    right, -1 its left (a side, axisymmetric), 0 the section around it."""

    shot_index: int
    receiver_indices: Array
    station_positions: Array
    side: Literal[-1, 0, 1]


def synthesize_shots(
    ground: AnyGround,
    source_positions: Sequence[float],
    receiver_positions: np.ndarray,
    sampling_frequency: float,
    duration: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_times: Sequence[float],
    settings: Specfem2D,
    *,
    quantity: MotionQuantity,
    reach: float | None = None,
    path_step: float = 1.0,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[tuple[np.ndarray, ShotTruth]]:
    """The traces (receivers, samples; float64) and truth of the shots at `source_positions` (m
    along `ground`) at their `shot_times` (s), as modal.shots.modal_shot makes each from the same
    arguments, their waves SPECFEM2D's by the `settings` (the module says how), their runs made
    `workers` at once, their progress told and a stop heard (runs.simulate)."""
    receiver_positions = np.asarray(receiver_positions)

    def modal(
        position: float, time: float, shot_content: ShotContent, shot_quantity: MotionQuantity
    ) -> ShotTruth:
        return modal_shot(
            ground, position, receiver_positions, sampling_frequency, duration, wavelet,
            shot_content, time, reach=reach, path_step=path_step, quantity=shot_quantity,
        )[1]  # fmt: skip

    truths = [
        modal(float(x), float(shot_time), content, quantity)
        for x, shot_time in zip(source_positions, shot_times, strict=True)
    ]
    mode_0_band = ModeExcitation(
        mode=0,
        strength=1.0,
        min_frequency=wavelet.min_frequency,
        max_frequency=wavelet.max_frequency,
    )
    slowest_content = content.replace(
        mode_excitations=(mode_0_band, *content.mode_excitations),
        direct_p_wave=0.0,
        head_waves=0.0,
        reflections=0.0,
        air_wave=0.0,
    )
    window_ends = [
        modal(float(x), 0.0, slowest_content, "displacement").surface_window[:, 1]
        for x in source_positions
    ]
    needed_durations = [
        min(duration, RUN_END_FACTOR * float(np.nanmax(window_end))) for window_end in window_ends
    ]
    receiver_spacing = float(np.median(np.diff(np.sort(receiver_positions))))
    axisymmetric = settings.geometry == "axisymmetric"
    parts = shot_parts(source_positions, receiver_positions, axisymmetric)

    def run(column_at: ColumnAt, station_positions: np.ndarray, needed_duration: float) -> Run:
        mesh = part_mesh(column_at, station_positions, wavelet, settings)
        run_duration = (
            wavelet.lead_time
            + needed_duration
            + _taper_duration(needed_duration, sampling_frequency)
        )
        return prepare(
            mesh,
            station_positions,
            wavelet,
            content.quality_factor,
            sampling_frequency,
            run_duration,
            settings,
        )

    if _unchanged(ground):  # one ground: one run, its stations every distance needed
        column = ground.column(0.0)
        station_positions = np.unique(
            np.concatenate([np.abs(part.station_positions) for part in parts])
        )
        runs = [run(lambda _: column, station_positions, max(needed_durations))]
        run_rows = [
            (0, np.searchsorted(station_positions, np.abs(part.station_positions)))
            for part in parts
        ]
    else:
        runs = [
            run(along(ground, float(source_positions[part.shot_index]), part.side),
                np.unique(part.station_positions), needed_durations[part.shot_index])
            for part in parts
        ]  # fmt: skip
        run_rows = [
            (
                run_index,
                np.searchsorted(np.unique(part.station_positions), part.station_positions),
            )
            for run_index, part in enumerate(parts)
        ]
    seismograms = simulate(runs, workers, on_progress, stop)

    sample_count = round(duration * sampling_frequency)
    shots: list[tuple[np.ndarray, ShotTruth]] = []
    for i, (x, shot_time, truth) in enumerate(
        zip(source_positions, shot_times, truths, strict=True)
    ):
        own_traces = [
            (part.receiver_indices, seismograms[run_index][rows])
            for part, (run_index, rows) in zip(parts, run_rows, strict=True)
            if part.shot_index == i
        ]
        run_sample_count = max(traces.shape[1] for _, traces in own_traces)
        raw_traces = np.zeros((receiver_positions.size, run_sample_count))
        for receiver_indices, traces in own_traces:
            raw_traces[receiver_indices, : traces.shape[1]] = traces
        if not axisymmetric:
            distances = np.maximum(np.abs(receiver_positions - x), receiver_spacing / 2)
            frequencies, slownesses = _mode_0_slownesses(
                ground, float(x), receiver_positions, wavelet, path_step
            )
            raw_traces = point_source(
                raw_traces, distances, sampling_frequency, frequencies, slownesses
            )
        kept_sample_count = (wavelet.lead_time + needed_durations[i]) * sampling_frequency
        raw_traces *= _taper(
            run_sample_count,
            kept_sample_count,
            _taper_duration(needed_durations[i], sampling_frequency) * sampling_frequency,
        )
        raw_traces = derivative(raw_traces, ORDER[quantity], sampling_frequency)
        record = _delayed(
            raw_traces, float(shot_time) - wavelet.lead_time, sample_count, sampling_frequency
        )
        surface_window = truth.surface_window
        record_level = surface_level(record, surface_window, sampling_frequency)
        if not record_level > 0:
            raise ValueError(
                "A full-wave shot's record holds nothing within its surface waves' windows"
            )
        record *= surface_level(truth.surface, surface_window, sampling_frequency) / record_level
        offsets = np.abs(receiver_positions - x)
        arrivals = {
            name: float(shot_time) + onset
            for name, onset in body_arrivals(ground.column(float(x)), offsets).items()
            if name != "air"
        }
        unsplit = np.broadcast_to(np.nan, record.shape)
        shots.append(
            (
                record,
                ShotTruth(
                    surface_window=surface_window, arrivals=arrivals, surface=unsplit, body=unsplit
                ),
            )
        )
    return shots


def shot_parts(
    source_positions: Sequence[float], receiver_positions: np.ndarray, axisymmetric: bool
) -> list[Part]:
    """The parts of the runs of the shots at `source_positions` (m along the line) recorded at
    `receiver_positions` (m), shot by shot: axisymmetric, a shot's sides holding a receiver, its
    right first; else the section around it. A receiver reads the station at its offset from the
    shot, floored at half a spacing (at the shot: half a spacing on its right)."""
    receiver_positions = np.asarray(receiver_positions)
    receiver_spacing = float(np.median(np.diff(np.sort(receiver_positions))))
    parts: list[Part] = []
    for i, x in enumerate(source_positions):
        offsets = receiver_positions - x
        station_positions = np.round(
            np.where(offsets >= 0, 1, -1) * np.maximum(np.abs(offsets), receiver_spacing / 2),
            _DISTANCE_DECIMALS)  # fmt: skip
        if not axisymmetric:
            parts.append(Part(shot_index=i, receiver_indices=np.arange(receiver_positions.size),
                              station_positions=station_positions, side=0))  # fmt: skip
            continue
        for side in (1, -1):
            receiver_indices = np.flatnonzero(offsets >= 0 if side > 0 else offsets < 0)
            if receiver_indices.size:
                parts.append(Part(shot_index=i, receiver_indices=receiver_indices,
                                  station_positions=np.abs(station_positions[receiver_indices]),
                                  side=side))  # fmt: skip
    return parts


def along(ground: AnyGround, x: float, side: int) -> ColumnAt:
    """The column at r (m) from `x` along `ground`: to its right (`side` 1), its left (-1), or
    either way by r's sign across a section (0)."""
    if side >= 0:
        return lambda r: ground.column(x + r)
    return lambda r: ground.column(x - r)


def part_mesh(
    column_at: ColumnAt, station_positions: np.ndarray, wavelet: Wavelet, settings: Specfem2D
) -> Mesh:
    """The mesh of a run whose ground at r (m from the shot along it) is `column_at(r)`, recording
    at `station_positions` (m), for the `wavelet`'s band: a side's (mesh.side_mesh) in the
    settings' axisymmetric geometry, else a section's (section_mesh)."""
    mesh_of = side_mesh if settings.geometry == "axisymmetric" else section_mesh
    return mesh_of(
        column_at, station_positions, wavelet.highest_frequency, wavelet.min_frequency,
        points_per_wavelength=settings.points_per_wavelength,
        pml_element_count=settings.pml_element_count,
    )  # fmt: skip


def point_source(
    traces: np.ndarray,
    distances: np.ndarray,
    sampling_frequency: float,
    frequencies: np.ndarray,
    slownesses: np.ndarray,
) -> np.ndarray:
    """`traces` (receivers, samples from the shot) of a line source turned into a point
    source's: each trace's spectrum times √(iω·p/(2π·r)), r its distance (m) and p (s/m) its
    path's slowness at each frequency, `slownesses` (receivers, frequencies) given at
    `frequencies` (Hz, increasing) and held beyond them: the far-field ratio of a point source's
    surface waves to a line source's (numpy's e^(iωt): the point source's lead by π/4)."""
    sample_count = traces.shape[1]
    padded_sample_count = 2 * sample_count  # the turned waves' tails, which would wrap round
    spectrum_frequencies = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency)
    spectrum_slownesses = np.array(
        [np.interp(spectrum_frequencies, frequencies, row) for row in np.asarray(slownesses)]
    )
    factor = np.sqrt(
        1j * spectrum_frequencies * spectrum_slownesses / np.asarray(distances)[:, None]
    )
    return np.fft.irfft(
        np.fft.rfft(traces, padded_sample_count, axis=1) * factor, padded_sample_count, axis=1
    )[:, :sample_count]


def _mode_0_slownesses(
    ground: AnyGround,
    x: float,
    receiver_positions: np.ndarray,
    wavelet: Wavelet,
    path_step: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GRID's frequencies (Hz) over the wavelet's band, and mode 0's slowness there (s/m; receivers,
    frequencies) along the paths from a shot at `x` (m) to the receivers at `receiver_positions`."""
    frequencies = GRID[(wavelet.min_frequency <= GRID) & (wavelet.highest_frequency >= GRID)]
    span = (min(x, float(receiver_positions.min())), max(x, float(receiver_positions.max())))
    path_slownesses = slowness_along(ground, span, 0, frequencies, path_step)
    return frequencies, path_slownesses.mean(
        np.full(receiver_positions.size, x), receiver_positions
    )


def _unchanged(ground: AnyGround) -> bool:
    """Whether `ground` is one column all along the line, its layers and its surface's elevation:
    everywhere, or at every PROBE_STEP (the step the mesh probes a ground at) over the span it
    changes within and a step past its ends."""
    span = ground.span
    if span is None:
        return True
    start, end = span
    positions = np.arange(start - PROBE_STEP, end + 2 * PROBE_STEP, PROBE_STEP)

    def column_layers(position: float) -> tuple[tuple[tuple[float, ...] | None, ...], float]:
        column = ground.column(position)
        layers = (
            column.thicknesses,
            column.shear_velocities,
            column.compressional_velocities,
            column.densities,
        )
        return (
            tuple(None if values is None else tuple(values.tolist()) for values in layers),
            column.position.z,
        )

    first = column_layers(float(positions[0]))
    return all(column_layers(float(position)) == first for position in positions[1:])


def _taper_duration(kept_duration: float, sampling_frequency: float) -> float:
    """How long (s) a run's waves are tapered out over after the first `kept_duration` of it:
    TAPER_FRACTION of that, or MIN_TAPER_SAMPLE_COUNT of the record's samples if more, so that
    the record resolves the taper (its derivative and its delay would ring round a sharper
    one)."""
    return max(TAPER_FRACTION * kept_duration, MIN_TAPER_SAMPLE_COUNT / sampling_frequency)


def _taper(sample_count: int, kept_sample_count: float, taper_sample_count: float) -> np.ndarray:
    """1 up to sample `kept_sample_count`, a half cosine down to 0 over the `taper_sample_count`
    samples after it, 0 then."""
    shares = np.clip(
        (np.arange(sample_count) - kept_sample_count) / max(taper_sample_count, 1.0), 0.0, 1.0
    )
    return 0.5 * (1 + np.cos(np.pi * shares))


def _delayed(
    traces: np.ndarray, delay: float, sample_count: int, sampling_frequency: float
) -> np.ndarray:
    """`traces` (receivers, samples from its start) delayed by `delay` (s; below 0, advanced) into
    a record of sample_count samples: its spectrum shifted, nothing before its start, what is
    advanced before the record's start dropped, cut at the record's end."""
    record = np.zeros((traces.shape[0], sample_count))
    if delay == 0:
        kept_count = min(sample_count, traces.shape[1])
        record[:, :kept_count] = traces[:, :kept_count]
        return record
    # what is shifted past either end lands there
    room_count = math.ceil(abs(delay) * sampling_frequency) + 1
    padded_sample_count = traces.shape[1] + room_count
    frequencies = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency)
    spectrum = np.fft.rfft(traces, padded_sample_count, axis=1) * np.exp(
        -2j * np.pi * frequencies * delay
    )
    shifted = np.fft.irfft(spectrum, padded_sample_count, axis=1)
    if delay > 0:
        shifted[:, : room_count - 1] = 0.0  # before its start
    else:
        shifted[:, traces.shape[1] + 1 :] = 0.0  # advanced before the record's start, wrapped round
    kept_count = min(sample_count, padded_sample_count)
    record[:, :kept_count] = shifted[:, :kept_count]
    return record
