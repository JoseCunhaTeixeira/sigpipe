"""The modellers: a line's acquisitions (LinearAcquisition, its source and receivers along x) to
its records, Streams (float32, from time 0): the modal shots over a ground (ModalShots) and the
passive records of a noise field around it (PassiveRecords)."""

import threading
from collections.abc import Sequence

import numpy as np

from sigpipe.algorithms.forward.modal import modal_shot
from sigpipe.algorithms.forward.passive import passive_record
from sigpipe.base.threads import ProgressCallback, threaded
from sigpipe.base.transformer import Transformer
from sigpipe.objects.acquisition import Acquisition, LinearAcquisition
from sigpipe.objects.ground import AnyGround
from sigpipe.objects.modeling import PassiveField, Quantity, ShotContent, ShotTruth
from sigpipe.objects.stream import Arrival, Stream
from sigpipe.objects.wavelet import AnyWavelet
from sigpipe.transformers.seeds import Draw, generator


class ModalShots(Transformer[LinearAcquisition, Stream]):
    """Each acquisition's shot over `ground` (algorithms.forward.modal.modal_shot), at its time in
    its record (`shot_times`, one an acquisition), padded for `reach` (m; the
    same for a line's shots, so that they share the modes' curves), its paths' columns taken
    every `path_step` (m), the records the ground's `quantity`. Each stream's arrivals are its
    shot's arrival times on each trace (those it holds, the wavelet's time zero), each with the
    record's envelope there."""

    ground: AnyGround
    sampling_frequency: float
    duration: float
    wavelet: AnyWavelet
    content: ShotContent
    shot_times: tuple[float, ...]
    quantity: Quantity
    reach: float | None = None
    path_step: float = 1.0

    def transform(self, data: Sequence[LinearAcquisition]) -> list[Stream]:
        return [stream for stream, _ in self.shots(data)]

    def shots(
        self,
        data: Sequence[LinearAcquisition],
        workers: int = 1,
        on_progress: ProgressCallback | None = None,
        stop: threading.Event | None = None,
    ) -> list[tuple[Stream, ShotTruth]]:
        """The streams of `transform`, each with its shot's truth: the shots made `workers` at
        once (threads, which share the modes' curves), their progress told and a stop heard
        (base.threads.threaded)."""
        self.validate_sequence(data, LinearAcquisition)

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


class PassiveRecords(Transformer[Acquisition, Stream]):
    """Each acquisition's record (its receivers': a passive record has no source) of the noise
    `field` around `ground` (algorithms.forward.passive.passive_record: its waves through mode 0
    and mode 1 at `quality_factor`, the columns taken every `path_step`, the records the ground's
    `quantity`), record i drawn from the stream (seed, FIELD, i)."""

    ground: AnyGround
    sampling_frequency: float
    duration: float
    field: PassiveField
    quality_factor: float
    seed: int
    quantity: Quantity
    path_step: float = 1.0

    def transform(self, data: Sequence[Acquisition]) -> list[Stream]:
        self.validate_sequence(data, Acquisition)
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
            for index, acquisition in enumerate(data)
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
