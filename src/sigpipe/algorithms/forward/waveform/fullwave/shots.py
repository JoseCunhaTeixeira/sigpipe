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
  frequency (the modal generator's, at the grid's frequencies over the wavelet's band, held beyond
  them). That is the far-field ratio of a point source's surface waves to a line source's:
  within 1 % of a point source's past a wavelength of mode 0 at the band's low edge, 3.5 % at a
  quarter of one (a half-space); the other modes and the body waves are turned as mode 0 is.
- A ground that is one column all along the line is run once: one run holds every distance the
  line's shots need.
- A run starts at the wavelet's onset, lead_time_s before its time zero (a band's: at it), and lasts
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
    PROBE_STEP_M,
    Mesh,
    section_mesh,
    side_mesh,
)
from sigpipe.algorithms.forward.waveform.fullwave.runs import Run, prepare, simulate
from sigpipe.algorithms.forward.waveform.modal.paths import GRID_FREQUENCIES_HZ, slowness_along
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
_DISTANCE_DECIMAL_COUNT = 9

type ColumnAt = Callable[[float], VelocityModel]


class Part(Model):
    """A part of a shot's runs: the shot (its number among the line's, from 0), the
    `receiver_indices` it records (their numbers), their `station_positions_m` (m from the shot
    along its mesh: distances on a side, signed across a section) and its `side`: 1 the shot's
    right, -1 its left (a side, axisymmetric), 0 the section around it."""

    shot_index: int
    receiver_indices: Array
    station_positions_m: Array
    side: Literal[-1, 0, 1]


def synthesize_shots(
    ground: AnyGround,
    source_positions_m: Sequence[float],
    receiver_positions_m: np.ndarray,
    sampling_frequency_hz: float,
    duration_s: float,
    wavelet: Wavelet,
    content: ShotContent,
    shot_times_s: Sequence[float],
    settings: Specfem2D,
    *,
    quantity: MotionQuantity,
    reach_m: float | None = None,
    path_step_m: float = 1.0,
    workers: int = 1,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> list[tuple[np.ndarray, ShotTruth]]:
    """The traces (receivers, samples; float64) and truth of the shots at `source_positions_m` (m
    along `ground`) at their `shot_times_s` (s), as modal.shots.modal_shot makes each from the same
    arguments, their waves SPECFEM2D's by the `settings` (the module says how), their runs made
    `workers` at once, their progress told and a stop heard (runs.simulate)."""
    receiver_positions_m = np.asarray(receiver_positions_m)

    def modal(
        position_m: float, time_s: float, shot_content: ShotContent, shot_quantity: MotionQuantity
    ) -> ShotTruth:
        return modal_shot(
            ground, position_m, receiver_positions_m, sampling_frequency_hz, duration_s, wavelet,
            shot_content, time_s, reach_m=reach_m, path_step_m=path_step_m, quantity=shot_quantity,
        )[1]  # fmt: skip

    truths = [
        modal(float(x), float(shot_time_s), content, quantity)
        for x, shot_time_s in zip(source_positions_m, shot_times_s, strict=True)
    ]
    mode_0_band = ModeExcitation(
        mode=0,
        strength=1.0,
        min_frequency_hz=wavelet.min_frequency_hz,
        max_frequency_hz=wavelet.max_frequency_hz,
    )
    slowest_content = content.replace(
        mode_excitations=(mode_0_band, *content.mode_excitations),
        direct_p_wave=0.0,
        head_waves=0.0,
        reflections=0.0,
        air_wave=0.0,
    )
    window_ends = [
        modal(float(x), 0.0, slowest_content, "displacement").surface_window_s[:, 1]
        for x in source_positions_m
    ]
    needed_durations_s = [
        min(duration_s, RUN_END_FACTOR * float(np.nanmax(window_end))) for window_end in window_ends
    ]
    receiver_spacing_m = float(np.median(np.diff(np.sort(receiver_positions_m))))
    axisymmetric = settings.geometry == "axisymmetric"
    parts = shot_parts(source_positions_m, receiver_positions_m, axisymmetric)

    def run(column_at: ColumnAt, station_positions_m: np.ndarray, needed_duration_s: float) -> Run:
        mesh = part_mesh(column_at, station_positions_m, wavelet, settings)
        run_duration_s = (
            wavelet.lead_time_s
            + needed_duration_s
            + _taper_duration(needed_duration_s, sampling_frequency_hz)
        )
        return prepare(
            mesh,
            station_positions_m,
            wavelet,
            content.quality_factor,
            sampling_frequency_hz,
            run_duration_s,
            settings,
        )

    if _unchanged(ground):  # one ground: one run, its stations every distance needed
        column = ground.column(0.0)
        station_positions_m = np.unique(
            np.concatenate([np.abs(part.station_positions_m) for part in parts])
        )
        runs = [run(lambda _: column, station_positions_m, max(needed_durations_s))]
        run_rows = [
            (0, np.searchsorted(station_positions_m, np.abs(part.station_positions_m)))
            for part in parts
        ]
    else:
        runs = [
            run(along(ground, float(source_positions_m[part.shot_index]), part.side),
                np.unique(part.station_positions_m), needed_durations_s[part.shot_index])
            for part in parts
        ]  # fmt: skip
        run_rows = [
            (
                run_index,
                np.searchsorted(np.unique(part.station_positions_m), part.station_positions_m),
            )
            for run_index, part in enumerate(parts)
        ]
    seismograms = simulate(runs, workers, on_progress, stop)

    sample_count = round(duration_s * sampling_frequency_hz)
    shots: list[tuple[np.ndarray, ShotTruth]] = []
    for i, (x, shot_time_s, truth) in enumerate(
        zip(source_positions_m, shot_times_s, truths, strict=True)
    ):
        own_traces = [
            (part.receiver_indices, seismograms[run_index][rows])
            for part, (run_index, rows) in zip(parts, run_rows, strict=True)
            if part.shot_index == i
        ]
        run_sample_count = max(traces.shape[1] for _, traces in own_traces)
        raw_traces = np.zeros((receiver_positions_m.size, run_sample_count))
        for receiver_indices, traces in own_traces:
            raw_traces[receiver_indices, : traces.shape[1]] = traces
        if not axisymmetric:
            distances_m = np.maximum(np.abs(receiver_positions_m - x), receiver_spacing_m / 2)
            frequencies_hz, slownesses_s_per_m = _mode_0_slownesses(
                ground, float(x), receiver_positions_m, wavelet, path_step_m
            )
            raw_traces = point_source(
                raw_traces, distances_m, sampling_frequency_hz, frequencies_hz, slownesses_s_per_m
            )
        kept_sample_count = (wavelet.lead_time_s + needed_durations_s[i]) * sampling_frequency_hz
        raw_traces *= _taper(
            run_sample_count,
            kept_sample_count,
            _taper_duration(needed_durations_s[i], sampling_frequency_hz) * sampling_frequency_hz,
        )
        raw_traces = derivative(raw_traces, ORDER[quantity], sampling_frequency_hz)
        record = _delayed(
            raw_traces,
            float(shot_time_s) - wavelet.lead_time_s,
            sample_count,
            sampling_frequency_hz,
        )
        surface_window_s = truth.surface_window_s
        record_level = surface_level(record, surface_window_s, sampling_frequency_hz)
        if not record_level > 0:
            raise ValueError(
                "A full-wave shot's record holds nothing within its surface waves' windows"
            )
        record *= (
            surface_level(truth.surface, surface_window_s, sampling_frequency_hz) / record_level
        )
        offsets_m = np.abs(receiver_positions_m - x)
        arrival_times_s = {
            name: float(shot_time_s) + onset
            for name, onset in body_arrivals(ground.column(float(x)), offsets_m).items()
            if name != "air"
        }
        unsplit = np.broadcast_to(np.nan, record.shape)
        shots.append(
            (
                record,
                ShotTruth(
                    surface_window_s=surface_window_s,
                    arrival_times_s=arrival_times_s,
                    surface=unsplit,
                    body=unsplit,
                ),
            )
        )
    return shots


def shot_parts(
    source_positions_m: Sequence[float], receiver_positions_m: np.ndarray, axisymmetric: bool
) -> list[Part]:
    """The parts of the runs of the shots at `source_positions_m` (m along the line) recorded at
    `receiver_positions_m` (m), shot by shot: axisymmetric, a shot's sides holding a receiver, its
    right first; else the section around it. A receiver reads the station at its offset from the
    shot, floored at half a spacing (at the shot: half a spacing on its right)."""
    receiver_positions_m = np.asarray(receiver_positions_m)
    receiver_spacing_m = float(np.median(np.diff(np.sort(receiver_positions_m))))
    parts: list[Part] = []
    for i, x_m in enumerate(source_positions_m):
        offsets_m = receiver_positions_m - x_m
        station_positions_m = np.round(
            np.where(offsets_m >= 0, 1, -1) * np.maximum(np.abs(offsets_m), receiver_spacing_m / 2),
            _DISTANCE_DECIMAL_COUNT)  # fmt: skip
        if not axisymmetric:
            parts.append(Part(shot_index=i, receiver_indices=np.arange(receiver_positions_m.size),
                              station_positions_m=station_positions_m, side=0))  # fmt: skip
            continue
        for side in (1, -1):
            receiver_indices = np.flatnonzero(offsets_m >= 0 if side > 0 else offsets_m < 0)
            if receiver_indices.size:
                parts.append(Part(shot_index=i, receiver_indices=receiver_indices,
                                  station_positions_m=np.abs(station_positions_m[receiver_indices]),
                                  side=side))  # fmt: skip
    return parts


def along(ground: AnyGround, x_m: float, side: int) -> ColumnAt:
    """The column at r (m) from `x_m` along `ground`: to its right (`side` 1), its left (-1), or
    either way by r's sign across a section (0)."""
    if side >= 0:
        return lambda r: ground.column(x_m + r)
    return lambda r: ground.column(x_m - r)


def part_mesh(
    column_at: ColumnAt, station_positions_m: np.ndarray, wavelet: Wavelet, settings: Specfem2D
) -> Mesh:
    """The mesh of a run whose ground at r (m from the shot along it) is `column_at(r)`, recording
    at `station_positions_m` (m), for the `wavelet`'s band: a side's (mesh.side_mesh) in the
    settings' axisymmetric geometry, else a section's (section_mesh)."""
    mesh_of = side_mesh if settings.geometry == "axisymmetric" else section_mesh
    return mesh_of(
        column_at, station_positions_m, wavelet.highest_frequency_hz, wavelet.min_frequency_hz,
        points_per_wavelength=settings.points_per_wavelength,
        pml_element_count=settings.pml_element_count,
    )  # fmt: skip


def point_source(
    traces: np.ndarray,
    distances_m: np.ndarray,
    sampling_frequency_hz: float,
    frequencies_hz: np.ndarray,
    slownesses_s_per_m: np.ndarray,
) -> np.ndarray:
    """`traces` (receivers, samples from the shot) of a line source turned into a point
    source's: each trace's spectrum times √(iω·p/(2π·r)), r its distance (m) and p (s/m) its
    path's slowness at each frequency, `slownesses_s_per_m` (receivers, frequencies) given at
    `frequencies_hz` (Hz, increasing) and held beyond them: the far-field ratio of a point source's
    surface waves to a line source's (numpy's e^(iωt): the point source's lead by π/4)."""
    sample_count = traces.shape[1]
    padded_sample_count = 2 * sample_count  # the turned waves' tails, which would wrap round
    spectrum_frequencies_hz = np.fft.rfftfreq(padded_sample_count, 1 / sampling_frequency_hz)
    spectrum_slownesses_s_per_m = np.array(
        [
            np.interp(spectrum_frequencies_hz, frequencies_hz, row)
            for row in np.asarray(slownesses_s_per_m)
        ]
    )
    factor = np.sqrt(
        1j
        * spectrum_frequencies_hz
        * spectrum_slownesses_s_per_m
        / np.asarray(distances_m)[:, None]
    )
    return np.fft.irfft(
        np.fft.rfft(traces, padded_sample_count, axis=1) * factor, padded_sample_count, axis=1
    )[:, :sample_count]


def _mode_0_slownesses(
    ground: AnyGround,
    x: float,
    receiver_positions_m: np.ndarray,
    wavelet: Wavelet,
    path_step_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The grid's frequencies (Hz) over the wavelet's band, and mode 0's slowness there (s/m;
    receivers, frequencies) along the paths from a shot at `x` (m) to the receivers at
    `receiver_positions_m`."""
    frequencies_hz = GRID_FREQUENCIES_HZ[
        (wavelet.min_frequency_hz <= GRID_FREQUENCIES_HZ)
        & (wavelet.highest_frequency_hz >= GRID_FREQUENCIES_HZ)
    ]
    span_m = (min(x, float(receiver_positions_m.min())), max(x, float(receiver_positions_m.max())))
    path_slownesses_s_per_m = slowness_along(ground, span_m, 0, frequencies_hz, path_step_m)
    return frequencies_hz, path_slownesses_s_per_m.mean(
        np.full(receiver_positions_m.size, x), receiver_positions_m
    )


def _unchanged(ground: AnyGround) -> bool:
    """Whether `ground` is one column all along the line, its layers and its surface's elevation:
    everywhere, or at every PROBE_STEP_M (the step the mesh probes a ground at) over the span it
    changes within and a step past its ends."""
    span_m = ground.span_m
    if span_m is None:
        return True
    start_m, end_m = span_m
    positions_m = np.arange(start_m - PROBE_STEP_M, end_m + 2 * PROBE_STEP_M, PROBE_STEP_M)

    def column_layers(position_m: float) -> tuple[tuple[tuple[float, ...] | None, ...], float]:
        column = ground.column(position_m)
        layers = (
            column.thicknesses_m,
            column.shear_velocities_m_per_s,
            column.compressional_velocities_m_per_s,
            column.densities_kg_per_m3,
        )
        return (
            tuple(None if values is None else tuple(values.tolist()) for values in layers),
            column.position.z_m,
        )

    first = column_layers(float(positions_m[0]))
    return all(column_layers(float(position)) == first for position in positions_m[1:])


def _taper_duration(kept_duration_s: float, sampling_frequency_hz: float) -> float:
    """How long (s) a run's waves are tapered out over after the first `kept_duration_s` of it:
    TAPER_FRACTION of that, or MIN_TAPER_SAMPLE_COUNT of the record's samples if more, so that
    the record resolves the taper (its derivative and its delay would ring round a sharper
    one)."""
    return max(TAPER_FRACTION * kept_duration_s, MIN_TAPER_SAMPLE_COUNT / sampling_frequency_hz)


def _taper(sample_count: int, kept_sample_count: float, taper_sample_count: float) -> np.ndarray:
    """1 up to sample `kept_sample_count`, a half cosine down to 0 over the `taper_sample_count`
    samples after it, 0 then."""
    shares = np.clip(
        (np.arange(sample_count) - kept_sample_count) / max(taper_sample_count, 1.0), 0.0, 1.0
    )
    return 0.5 * (1 + np.cos(np.pi * shares))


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
