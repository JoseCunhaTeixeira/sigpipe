"""The modelling steps: a line's acquisitions (LinearAcquisition, its source and receivers along
x) to its records, Streams (float32, from time 0): the modal shots over a ground (ModalShots), the
full-wave shots over it, SPECFEM2D's (FullWaveShots), and the modal passive records of a noise
field around it (ModalPassiveRecords)."""

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, override

import numpy as np

from sigpipe.algorithms.forward.waveform.fullwave.shots import synthesize_shots
from sigpipe.algorithms.forward.waveform.modal.passive import passive_record
from sigpipe.algorithms.forward.waveform.modal.shots import modal_shot
from sigpipe.algorithms.tasks import ProgressCallback, threaded
from sigpipe.objects.acquisition import Acquisition, LinearAcquisition
from sigpipe.objects.ground import AnyGround
from sigpipe.objects.modeling import MotionQuantity, PassiveField, ShotContent, ShotTruth, Specfem2D
from sigpipe.objects.stream import Arrival, Stream
from sigpipe.objects.wavelet import AnyWavelet
from sigpipe.pipelines.step import Step
from sigpipe.pipelines.steps.seeds import Draw, generator


class ModalShots(Step):
    """Each acquisition's shot over `ground` (algorithms.forward.waveform.modal.shots.modal_shot),
    at its time in its record (`shot_times`, one an acquisition), padded for `reach` (m; the same
    for a line's shots, so that they share the modes' curves), its paths' columns taken every
    `path_step` (m), the records the ground's `quantity`. Each stream's arrivals are its shot's
    arrival times on each trace (those it holds, the wavelet's time zero), each with the record's
    envelope there."""

    step: Literal["ModalShots"] = "ModalShots"
    ground: AnyGround
    sampling_frequency: float
    duration: float
    wavelet: AnyWavelet
    content: ShotContent
    shot_times: tuple[float, ...]
    quantity: MotionQuantity
    reach: float | None = None
    path_step: float = 1.0

    @override
    def run(self, items: Sequence[LinearAcquisition], folder: Path | None = None) -> list[Stream]:
        return [stream for stream, _ in self.shots(items)]

    def shots(
        self,
        data: Sequence[LinearAcquisition],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[tuple[Stream, ShotTruth]]:
        """The streams of `run`, each with its shot's truth: the shots made `workers` at once
        (threads, which share the modes' curves), their progress told and a stop heard
        (sigpipe.algorithms.tasks.threaded)."""

        def shot(given: tuple[LinearAcquisition, float]) -> tuple[np.ndarray, ShotTruth]:
            acquisition, shot_time = given
            return modal_shot(
                self.ground,
                acquisition.source.x,
                receiver_positions(acquisition),
                self.sampling_frequency,
                self.duration,
                self.wavelet,
                self.content,
                shot_time,
                reach=self.reach,
                path_step=self.path_step,
                quantity=self.quantity,
            )

        given = list(zip(data, _times(self.shot_times, data), strict=True))
        made = threaded(shot, given, workers, on_progress, stop)
        return _streams(made, self.sampling_frequency, data)


class FullWaveShots(Step):
    """The acquisitions' shots over `ground` as ModalShots makes them (its fields alike), their
    waves SPECFEM2D's by the `settings` (algorithms.forward.waveform.fullwave.shots
    .synthesize_shots), made together: the acquisitions share their receivers, as a line's do."""

    step: Literal["FullWaveShots"] = "FullWaveShots"
    ground: AnyGround
    sampling_frequency: float
    duration: float
    wavelet: AnyWavelet
    content: ShotContent
    settings: Specfem2D
    shot_times: tuple[float, ...]
    quantity: MotionQuantity
    reach: float | None = None
    path_step: float = 1.0

    @override
    def run(self, items: Sequence[LinearAcquisition], folder: Path | None = None) -> list[Stream]:
        return [stream for stream, _ in self.shots(items)]

    def shots(
        self,
        data: Sequence[LinearAcquisition],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[tuple[Stream, ShotTruth]]:
        """The streams of `run`, each with its shot's truth: SPECFEM2D's runs made `workers` at
        once (a core each), their progress told and a stop heard
        (algorithms.forward.waveform.fullwave.runs.simulate)."""
        shot_times = _times(self.shot_times, data)
        if not data:
            return []
        if any(acquisition.receivers != data[0].receivers for acquisition in data):
            raise ValueError("SPECFEM2D's shots of a line share their receivers: these do not")
        made = synthesize_shots(
            self.ground,
            [acquisition.source.x for acquisition in data],
            receiver_positions(data[0]),
            self.sampling_frequency,
            self.duration,
            self.wavelet,
            self.content,
            shot_times,
            self.settings,
            quantity=self.quantity,
            reach=self.reach,
            path_step=self.path_step,
            workers=workers,
            on_progress=on_progress,
            stop=stop,
        )
        return _streams(made, self.sampling_frequency, data)


class ModalPassiveRecords(Step):
    """Each acquisition's record (its receivers': a passive record has no source) of the noise
    `field` around `ground` (algorithms.forward.waveform.modal.passive.passive_record: its waves
    through mode 0 and mode 1 at `quality_factor`, the columns taken every `path_step`, the records
    the ground's `quantity`), record i drawn from the stream (seed, FIELD, i)."""

    step: Literal["ModalPassiveRecords"] = "ModalPassiveRecords"
    ground: AnyGround
    sampling_frequency: float
    duration: float
    field: PassiveField
    quality_factor: float
    seed: int
    quantity: MotionQuantity
    path_step: float = 1.0

    @override
    def run(self, items: Sequence[Acquisition], folder: Path | None = None) -> list[Stream]:
        return [
            record(
                passive_record(
                    self.ground,
                    receiver_positions(acquisition),
                    self.sampling_frequency,
                    self.duration,
                    self.field,
                    generator(self.seed, Draw.FIELD, index),
                    quality_factor=self.quality_factor,
                    quantity=self.quantity,
                    path_step=self.path_step,
                ),
                self.sampling_frequency,
                acquisition,
            )
            for index, acquisition in enumerate(items)
        ]


def receiver_positions(acquisition: Acquisition) -> np.ndarray:
    """The receivers' positions (m along the line)."""
    return np.array([receiver.x for receiver in acquisition.receivers])


def record(traces: np.ndarray, sampling_frequency: float, acquisition: Acquisition) -> Stream:
    """`traces` (receivers, samples) as a Stream from time 0."""
    return Stream(
        amplitudes=traces,
        times=np.arange(traces.shape[1]) / sampling_frequency,
        sampling_frequency=sampling_frequency,
        acquisition=acquisition,
    )


def _times(given: tuple[float, ...], data: Sequence[Acquisition]) -> tuple[float, ...]:
    """Each acquisition's shot time, one given each."""
    if len(given) != len(data):
        raise ValueError(f"{len(given)} shot times for {len(data)} acquisitions")
    return given


def _streams(
    made: Sequence[tuple[np.ndarray, ShotTruth]],
    sampling_frequency: float,
    data: Sequence[LinearAcquisition],
) -> list[tuple[Stream, ShotTruth]]:
    """Each shot's traces as its acquisition's stream, its truth's arrivals its own, with its
    truth."""
    found: list[tuple[Stream, ShotTruth]] = []
    for (traces, truth), acquisition in zip(made, data, strict=True):
        stream = record(traces, sampling_frequency, acquisition)
        found.append((stream.replace(arrivals=_arrivals(truth, stream)), truth))
    return found


def _arrivals(truth: ShotTruth, stream: Stream) -> tuple[tuple[Arrival, ...], ...]:
    """Each trace's arrival times in `truth` (those it holds, in the truth's order), each with the
    stream's envelope at it."""
    envelope = stream.envelopes
    return tuple(
        tuple(
            Arrival(
                label=name,
                time=float(times[trace]),
                amplitude=float(np.interp(times[trace], stream.times, envelope[trace])),
            )
            for name, times in truth.arrivals.items()
            if np.isfinite(times[trace])
        )
        for trace in range(stream.trace_count)
    )
