"""A line modelled: its description (LineDescription), read from YAML with each error said where it
is; its records, SPECFEM2D's active shots (sigpipe's one waveform forward model) with what the
description adds to them (`model_line`); the profile sigpipe reads that holds them, with the
description, the ground's file where it has one and what the line drew and applied beside it
(`write_line`, `read_line_files`): a folder that makes the line again wherever it is moved.

The description, every key but the noise (adding nothing unless it says) and the seed required:

    ground: {kind: column, column: {...}}
    quality_factor: 30.0        # the ground's, in every layer: null for an elastic line
    receivers: {count: 48, spacing_m: 1.0}
    shots: {every: 4}
    record: {duration_s: 1.0, sampling_frequency_hz: 1_000.0, quantity: displacement}
    source: {wavelet: {kind: band, min_frequency_hz: 4.0, max_frequency_hz: 80.0}}
    noise: {snr_db: 15.0, burst_count: 2, bad_traces: [[dead, 7]]}
    specfem2d: {geometry: plane_strain, source_type: vertical}
    seed: 3

A line's geometry (x in m along a straight line, z the ground's surface):
- The receivers stand at the positions given, or at 0, spacing, 2·spacing, ...; each on the
  ground's surface.
- The shots are the shots of the active line: one past each end of the receivers, 1 to 10
  spacings out (drawn from the seed), the interior ones at each receiver `every` (or, `between`,
  between receivers), or at the positions given. Each is a record, `<n>.mseed` (n from 1 in the
  order of the shots' positions, zero-padded to the count's width so that the names sort as the
  shots do), at its time in its record: its trigger error, drawn from the seed or given.

What the description adds to the records, in this order: white noise (where it gives a
signal-to-noise ratio), bursts, spikes, the bad traces, each relative to the records' level (the
median trace's RMS). Every random part draws from a stream of its own (sigpipe.pipelines.seeds):
the end shots' places, the trigger errors, the bad traces, and each record's noise, bursts and
spikes (keyed by the noise's draw too). A description and its seed give the same records to the
last bit, and one option's draws never move another's.

What the line drew and applied is stated (DrawnLine), never computed: the line's truth, what the
records' waves are made of, is its user's."""

import shutil
import threading
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from sigpipe.algorithms.acquisition.receivers import median_spacing_m, row_positions_m
from sigpipe.algorithms.acquisition.shots import (
    interior_shot_positions_m,
    trigger_errors_s,
)
from sigpipe.algorithms.acquisition.shots import shot_positions_m as drawn_shot_positions_m
from sigpipe.algorithms.forward.waveform.fullwave.runs import (
    check_par_file_entries,
    check_quality_factor,
)
from sigpipe.algorithms.grounds.drawing import drawn_ground
from sigpipe.algorithms.grounds.surface import surface_coordinate
from sigpipe.io.profile_folder import write_profile
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.forward.modeling import MotionQuantity, Specfem2D
from sigpipe.objects.forward.wavelet import AnyWavelet
from sigpipe.objects.grounds.drawing import DrawingFile, ModelledGround
from sigpipe.objects.grounds.ground import GridFile, LineGround, SectionFile
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Finite, Model, NonNegative, Positive, load_yaml, save_yaml
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.seeds import Draw, generator
from sigpipe.pipelines.steps.forward import (
    SPIKE_STRENGTH,
    BadKind,
    BadTraces,
    Bursts,
    Defect,
    FullWaveShots,
    WhiteNoise,
)
from sigpipe.running.tasks import ProgressCallback

DESCRIPTION_FILE = "line.yaml"
DRAWN_FILE = "drawn.json"
# A written line's copy of its ground's file, by the kind of file the description names.
GROUND_FILES = {"grid": "ground.hdf5", "section": "ground.json", "drawing": "drawing.json"}
# A written line's copy of its drawing's background (the drawing's own file is renamed to hold it).
BACKGROUND_FILE = "background"


class ColumnGround(Model):
    """One column under every position: a VelocityModel, the top layer first and the half-space
    last (its thickness, 0 or the depth it is drawn to, is ignored), at its position's
    elevation."""

    kind: Literal["column"] = "column"
    column: VelocityModel


class ChangingGround(Model):
    """A ground that changes along the line: a LineGround, its two columns, the change between
    them and its variation."""

    kind: Literal["changing"] = "changing"
    ground: LineGround


class Receivers(Model):
    """The receivers along the line: at the `positions_m` given (m, increasing, two at least), or
    `count` of them `spacing_m` apart from x = 0. Placed, their count is theirs (None, or the
    positions' count) and their spacing the median of their gaps unless given: the unit the end
    shots stand out by (Shots)."""

    positions_m: tuple[Finite, ...] | None = None
    count: int | None = Field(default=None, ge=2)
    spacing_m: Positive | None = None

    @model_validator(mode="after")
    def _placed_or_in_a_row(self) -> Self:
        placed_m = self.positions_m
        if placed_m is None:
            if self.count is None or self.spacing_m is None:
                raise ValueError(
                    "receivers need positions_m, or count and spacing_m for a row from x = 0"
                )
            return self
        if len(placed_m) < 2:
            raise ValueError(f"positions_m must place two receivers at least, got {placed_m}")
        if any(b <= a for a, b in pairwise(placed_m)):
            raise ValueError(
                f"positions_m must be increasing, a receiver at each place, got {placed_m}"
            )
        if self.count is not None and self.count != len(placed_m):
            raise ValueError(
                f"count is the receivers positions_m places ({len(placed_m)}), got {self.count}: "
                "leave it out"
            )
        return self


class Shots(Model):
    """Where a line's shots stand: one past each end, 1 to 10 spacings out (drawn for each end),
    and the interior shots at each receiver `every`, 2·`every`, ... inside the line (None: none);
    or, `between`, every shot between receivers (the end shots k - 1/2 spacings out, the interior
    ones half-way through the gap before each such receiver); or at the `positions_m` given (m
    along the line, in order). Each shot at its time in its record, `times_s` (s, one a shot;
    None: its trigger error, drawn from noise.min_trigger_error_s to
    noise.max_trigger_error_s)."""

    every: int | None = Field(default=None, ge=1)
    between: bool = False
    positions_m: tuple[Finite, ...] | None = None
    times_s: tuple[NonNegative, ...] | None = None

    @model_validator(mode="after")
    def _placed(self) -> Self:
        if self.positions_m is not None:
            if not self.positions_m:
                raise ValueError("positions_m must give one shot at least")
            if list(self.positions_m) != sorted(self.positions_m):
                raise ValueError(
                    f"positions_m must be in order along the line, got {self.positions_m}"
                )
            if self.every is not None:
                raise ValueError("every and positions_m place the shots: give one or the other")
        return self


class Recording(Model):
    """Each record: `duration_s` (s) long from time 0, sampled at `sampling_frequency_hz` (Hz),
    holding the ground's vertical displacement, velocity or acceleration (`quantity`)."""

    duration_s: Positive
    sampling_frequency_hz: Positive
    quantity: MotionQuantity

    @model_validator(mode="after")
    def _a_sample(self) -> Self:
        if self.duration_s * self.sampling_frequency_hz < 1:
            raise ValueError(
                f"duration_s must hold a sample at least, got {self.duration_s} s at "
                f"{self.sampling_frequency_hz} Hz"
            )
        return self


class ShotSource(Model):
    """Each shot's source: its `wavelet`, of any kind (sigpipe's objects.forward.wavelet: a
    band's, a Ricker, an Ormsby or a Klauder)."""

    wavelet: AnyWavelet


class LineNoise(Model):
    """What a line adds to its records' waves.

    - snr_db, min_frequency_hz, max_frequency_hz: white noise `snr_db` (dB) under each record's
      level (its median trace's RMS), flat to the Nyquist frequency, or within the band from
      `min_frequency_hz` to `max_frequency_hz` (Hz, both or neither: a band needs the noise) at
      the same power; None: no white noise;
    - burst_count, spike_count: in each record, bursts (3 levels, 32 samples) and spikes (10
      levels, one sample), each on 2 to 5 neighbouring traces;
    - bad_traces: (kind, receiver from 0) each, the same in every record, applied ringing,
      reversed, clipped, dead;
    - min_trigger_error_s, max_trigger_error_s: the range (s) each shot's trigger error is drawn
      in;
    - clean: none of these (the line's clean twin): no noise, no burst, no spike, no bad trace,
      every shot at time 0;
    - draw: 0 for the noise, bursts and spikes the seed draws; another number draws them anew,
      the rest of the line as it is."""

    snr_db: Finite | None = None
    min_frequency_hz: Positive | None = None
    max_frequency_hz: Positive | None = None
    burst_count: int = Field(default=0, ge=0)
    spike_count: int = Field(default=0, ge=0)
    bad_traces: tuple[tuple[BadKind, int], ...] = ()
    min_trigger_error_s: NonNegative = 0.0
    max_trigger_error_s: NonNegative = 0.0
    clean: bool = False
    draw: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        low_hz, high_hz = self.min_frequency_hz, self.max_frequency_hz
        if (low_hz is None) != (high_hz is None):
            raise ValueError(
                "A noise band needs both min_frequency_hz and max_frequency_hz, or neither, got "
                f"{low_hz} and {high_hz}"
            )
        if low_hz is not None and high_hz is not None and not low_hz < high_hz:
            raise ValueError(
                f"A noise band must be min_frequency_hz < max_frequency_hz, got {low_hz} and "
                f"{high_hz}"
            )
        if low_hz is not None and self.snr_db is None:
            raise ValueError(
                "A noise band is the white noise's: it needs snr_db, got min_frequency_hz "
                f"{low_hz} and no snr_db"
            )
        if not self.min_trigger_error_s <= self.max_trigger_error_s:
            raise ValueError(
                "A trigger error's range must be min_trigger_error_s <= max_trigger_error_s, got "
                f"{self.min_trigger_error_s} and {self.max_trigger_error_s}"
            )
        return self


class LineDescription(Model):
    """A line's description, its sections each a model: the `ground` (a column, a changing
    ground, a grid file, a section file or a drawing file, tagged by its `kind`) and its
    `quality_factor` (the shear one of every layer, which SPECFEM2D's standard linear solids make
    at the runs' Q_REFERENCE_FREQUENCY_HZ: a medium's property, not a source's; None: an elastic
    line, no attenuation), the `receivers`, `shots`, `record` and `source`, what is added to the
    records (`noise`: nothing unless it says), SPECFEM2D's settings (`specfem2d`: an axisymmetric
    run takes only a ground the same all along, a ground that changes runs in plane strain; a
    bulk quality factor is refused on an elastic line), and the `seed` every random part draws
    from."""

    ground: Annotated[
        ColumnGround | ChangingGround | GridFile | SectionFile | DrawingFile,
        Field(discriminator="kind"),
    ]
    quality_factor: Positive | None
    receivers: Receivers
    shots: Shots
    record: Recording
    source: ShotSource
    noise: LineNoise = LineNoise()
    specfem2d: Specfem2D
    seed: int = Field(default=0, ge=0)

    @field_validator("specfem2d", mode="after")
    @classmethod
    def _par_file_entries(cls, settings: Specfem2D) -> Specfem2D:
        check_par_file_entries(settings.par_file_entries)
        return settings

    @model_validator(mode="after")
    def _a_line(self) -> Self:
        check_quality_factor(self.quality_factor, self.specfem2d)
        nyquist_hz = self.record.sampling_frequency_hz / 2
        highest_hz = self.noise.max_frequency_hz
        if highest_hz is not None and not highest_hz < nyquist_hz:
            raise ValueError(
                "noise.max_frequency_hz must be under the Nyquist frequency "
                f"({nyquist_hz:g} Hz), got {highest_hz}"
            )
        receiver_count = len(receiver_positions_m(self.receivers))
        for kind, receiver in self.noise.bad_traces:
            if not 0 <= receiver < receiver_count:
                raise ValueError(
                    f"A bad trace's receiver must be from 0 to {receiver_count - 1}, got "
                    f"{receiver} ({kind})"
                )
        latest_s = self.noise.max_trigger_error_s
        if not latest_s < self.record.duration_s:
            raise ValueError(
                "noise.max_trigger_error_s must be within the record "
                f"({self.record.duration_s:g} s), got {latest_s}"
            )
        times_s = self.shots.times_s
        if times_s is not None:
            count = shot_count(self)
            if len(times_s) != count:
                raise ValueError(
                    f"shots.times_s must give each of the {count} shots its time, got "
                    f"{len(times_s)}"
                )
            if max(times_s) >= self.record.duration_s:
                raise ValueError(f"shots.times_s must be within the record, got {times_s}")
        return self


class DrawnShot(Model):
    """A shot the line made: the `record` (its file's name) it is, its `position_m` along the
    line and its `time_s` in the record (s): its trigger error, which the record's file does not
    say."""

    record: str
    position_m: float
    time_s: float


class DrawnLine(Model):
    """What a line drew and applied, as it states it: its `shots` (in the order of their
    positions: the order of their records) and its `bad_traces` (in the order they are applied,
    each its kind, its receiver's index and what its kind drew)."""

    shots: tuple[DrawnShot, ...]
    bad_traces: tuple[Defect, ...]


class ModeledLine(Model):
    """A line modelled: its `description`, its `records` by file name (a Stream each, float32,
    from time 0, on its shot's acquisition) and what it `drew`."""

    description: LineDescription
    records: dict[str, Stream]
    drew: DrawnLine


def read_description(path: Path) -> LineDescription:
    """The line described in `path` (YAML), its ground's file beside it where its path is
    relative (sigpipe's load_yaml's ValueError where it describes no line)."""
    description = load_yaml(path, LineDescription, "line description")
    ground = description.ground
    if isinstance(ground, GridFile | SectionFile | DrawingFile) and not ground.path.is_absolute():
        return description.replace(ground=ground.replace(path=path.parent / ground.path))
    return description


def described_ground(description: LineDescription) -> ModelledGround:
    """The ground `description` gives: its column, its changing ground, its grid's or section's
    file read, or its drawing's file read and painted (its background read beside it where its
    path is relative; ValueError where the drawing cannot be painted)."""
    match description.ground:
        case ColumnGround(column=column):
            return column
        case ChangingGround(ground=ground):
            return ground
        case GridFile() | SectionFile() as file:
            return file.read()
        case DrawingFile() as drawing:
            return drawn_ground(drawing.read(), drawing.path.parent)


def receiver_positions_m(receivers: Receivers) -> tuple[float, ...]:
    """The receivers' positions (m along the line), in order: those given, or a row from 0."""
    if receivers.positions_m is not None:
        return receivers.positions_m
    assert receivers.count is not None and receivers.spacing_m is not None  # validated: a row
    return row_positions_m(receivers.count, receivers.spacing_m)


def receiver_spacing_m(receivers: Receivers) -> float:
    """The receivers' spacing (m): that given, or the median gap between those placed."""
    if receivers.spacing_m is not None:
        return receivers.spacing_m
    return median_spacing_m(receiver_positions_m(receivers))


def shot_positions_m(description: LineDescription) -> tuple[float, ...]:
    """The shots' positions (m along the line) in order: those given, or drawn from the stream
    Draw.SHOTS of the seed (algorithms.acquisition.shots)."""
    shots = description.shots
    if shots.positions_m is not None:
        return shots.positions_m
    return drawn_shot_positions_m(
        receiver_positions_m(description.receivers),
        receiver_spacing_m(description.receivers),
        shots.every,
        shots.between,
        generator(description.seed, Draw.SHOTS),
    )


def shot_count(description: LineDescription) -> int:
    """How many shots the line has (the positions given, or the end shots and the interior
    ones)."""
    shots = description.shots
    if shots.positions_m is not None:
        return len(shots.positions_m)
    interior_m = (
        ()
        if shots.every is None
        else interior_shot_positions_m(
            receiver_positions_m(description.receivers), shots.every, shots.between
        )
    )
    return 2 + len(interior_m)


def shot_times_s(description: LineDescription) -> tuple[float, ...]:
    """Each shot's time (s) in its record: 0 on a clean line; those given; or its trigger error,
    drawn from noise.min_trigger_error_s to noise.max_trigger_error_s from the stream
    Draw.TRIGGERS of the seed."""
    count = shot_count(description)
    noise = description.noise
    if noise.clean:
        return (0.0,) * count
    if description.shots.times_s is not None:
        return description.shots.times_s
    return trigger_errors_s(
        count,
        noise.min_trigger_error_s,
        noise.max_trigger_error_s,
        generator(description.seed, Draw.TRIGGERS),
    )


def model_line(
    description: LineDescription,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
) -> ModeledLine:
    """The line `description` describes (the module says how): each shot SPECFEM2D's, `workers`
    runs at once, `on_progress(done, total)` told first and as each is made; `stop`, once set,
    stops it (sigpipe.running.tasks.Stopped). ValueError where the physics refuses it (a ground
    that changes under an axisymmetric geometry, a wavelet SPECFEM2D's mesh cannot hold, a noise
    band holding no frequency of the records)."""
    ground = described_ground(description)
    record, source = description.record, description.source
    stations = tuple(
        surface_coordinate(ground, position_m)
        for position_m in receiver_positions_m(description.receivers)
    )
    positions_m = shot_positions_m(description)
    times_s = shot_times_s(description)
    shots = FullWaveShots(
        ground=ground,
        sampling_frequency_hz=record.sampling_frequency_hz,
        duration_s=record.duration_s,
        wavelet=source.wavelet,
        quality_factor=description.quality_factor,
        settings=description.specfem2d,
        shot_times_s=times_s,
        quantity=record.quantity,
    )
    acquisitions = [
        LinearAcquisition(source=surface_coordinate(ground, position_m), receivers=stations)
        for position_m in positions_m
    ]
    streams = shots.shots(acquisitions, workers, on_progress, stop)
    width = len(str(len(positions_m)))  # the names sort as the shots do
    names = [f"{number + 1:0{width}d}.mseed" for number in range(len(positions_m))]
    noise = description.noise
    bad_traces: tuple[Defect, ...] = ()
    if not noise.clean:
        streams = _noises(description).run(streams)
        if noise.bad_traces:
            bad_traces = BadTraces(traces=noise.bad_traces, seed=description.seed).drawn(
                record.sampling_frequency_hz
            )
    return ModeledLine(
        description=description,
        records=dict(zip(names, streams, strict=True)),
        drew=DrawnLine(
            shots=tuple(
                DrawnShot(record=name, position_m=position_m, time_s=time_s)
                for name, position_m, time_s in zip(names, positions_m, times_s, strict=True)
            ),
            bad_traces=bad_traces,
        ),
    )


def _noises(description: LineDescription) -> Pipeline:
    """What `description` adds to its records, in order: white noise (where it gives a
    signal-to-noise ratio), bursts, spikes, the bad traces."""
    noise, seed = description.noise, description.seed
    steps: list[WhiteNoise | Bursts | BadTraces] = []
    if noise.snr_db is not None:
        steps.append(
            WhiteNoise(
                snr_db=noise.snr_db,
                min_frequency_hz=noise.min_frequency_hz,
                max_frequency_hz=noise.max_frequency_hz,
                seed=seed,
                key=(Draw.NOISE, noise.draw),
            )
        )
    if noise.burst_count:
        steps.append(
            Bursts(burst_count=noise.burst_count, seed=seed, key=(Draw.BURSTS, noise.draw))
        )
    if noise.spike_count:
        steps.append(
            Bursts(
                burst_count=noise.spike_count,
                strength=SPIKE_STRENGTH,
                burst_sample_count=1,
                seed=seed,
                key=(Draw.SPIKES, noise.draw),
            )
        )
    if noise.bad_traces:
        steps.append(BadTraces(traces=noise.bad_traces, seed=seed))
    return Pipeline(steps=tuple(steps))


def write_line(line: ModeledLine, folder: Path) -> None:
    """`line` written into `folder` (made where missing; FileExistsError where it holds anything:
    a line is written into a new or empty folder): the profile its records make (sigpipe's
    write_profile: each record a MiniSEED file, the receivers' and the shots' places on the
    ground's surface), DESCRIPTION_FILE (the description, every key: it makes the line again) and
    DRAWN_FILE (what the line drew and applied). A ground's file (a grid's, a section's or a
    drawing's) is copied in, as GROUND_FILES names it, and the description names it by that; a
    drawing's background file is copied beside it, as BACKGROUND_FILE, the drawing naming it so: the
    folder holds all that makes the line again, and no path outside it."""
    write_profile(folder, line.records)
    description = line.description
    ground = description.ground
    if isinstance(ground, GridFile | SectionFile):
        copied = Path(GROUND_FILES[ground.kind])
        shutil.copyfile(ground.path, folder / copied)
        description = description.replace(ground=ground.replace(path=copied))
    elif isinstance(ground, DrawingFile):
        shapes = ground.read()
        if (background := shapes.background) is not None:
            copied_background = Path(f"{BACKGROUND_FILE}{background.path.suffix}")
            shutil.copyfile(ground.path.parent / background.path, folder / copied_background)
            shapes = shapes.replace(background=background.replace(path=copied_background))
        copied = Path(GROUND_FILES[ground.kind])
        shapes.save(folder / copied)
        description = description.replace(ground=ground.replace(path=copied))
    save_yaml(description, folder / DESCRIPTION_FILE)
    line.drew.save(folder / DRAWN_FILE)


def read_line_files(folder: Path) -> tuple[LineDescription, DrawnLine]:
    """The description and what the line drew that `write_line` wrote into `folder`
    (read_description's and Model.load's errors)."""
    return read_description(folder / DESCRIPTION_FILE), DrawnLine.load(folder / DRAWN_FILE)
