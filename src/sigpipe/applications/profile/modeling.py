"""A profile modeled: its description (ProfileDescription), read from YAML with each error said
where it is, the files it names by a relative path read beside it (`located_in`); its records,
SPECFEM2D's active shots (sigpipe's one waveform forward model) with what the description adds to
them (`model_profile`), and where asked each run's waves over its section, frame by frame; the run
that models one shot, modeled alone with its waves (`shot_run_waves`); the profile sigpipe reads
that holds them, with the description, the
ground's and the wavelet's files where it has them (as `model_profile` read them: named_files), what
the profile drew and applied and its runs' meshes beside it (`write_modeled_profile`,
`read_profile_files`): a folder that models the profile again wherever it is moved.

The description, every key but the noise (adding nothing unless it says) and the seed required:

    ground: {kind: column, column: {...}}
    quality_factor: 30.0        # the ground's, in every layer: null for an elastic profile
    receivers: {count: 48, spacing_m: 1.0}
    shots: {every: 4}
    record: {duration_s: 1.0, sampling_frequency_hz: 1_000.0, quantity: displacement}
    source: {wavelet: {kind: band, min_frequency_hz: 4.0, max_frequency_hz: 80.0}}
    noise: {snr_db: 15.0, burst_count: 2, bad_traces: [[dead, 7]]}
    specfem2d: {geometry: plane_strain, source_type: vertical}
    seed: 3

A profile's geometry (x in m along a straight line, z the elevation; profile_acquisitions):
- The receivers stand at the positions given, or at 0, spacing, 2·spacing, ...; each on the
  ground's surface, or at its depth below it where the receivers' depths_m give one each. A profile
  may have none placed yet, or no shot given yet: it is described, not modeled (`unplaced`).
- The shots are the shots of the active profile: one past each end of the receivers, the spacings
  out given, or 1 to 10 drawn from the seed, the interior ones at each receiver `every` (or,
  `between`, between receivers), or at the positions given, each on the surface or at its depth
  below it
  (the shots' depths_m, given with their positions: a rule's shots are drawn). Each is a record,
  `<n>.mseed` (n from 1 in the order of the shots' positions, zero-padded to the count's width so
  that the names sort as the shots do), at its time in its record: its trigger error, drawn from
  the seed or given.

What the description adds to the records, in this order: white noise (where it gives a
signal-to-noise ratio), bursts, spikes, the bad traces, each relative to the records' level (the
median trace's RMS). Every random part draws from a stream of its own
(sigpipe.algorithms.forward.waveform.seeds):
the end shots' places, the trigger errors, the bad traces, and each record's noise, bursts and
spikes (keyed by the noise's draw too). A description and its seed give the same records to the
last bit, and one option's draws never move another's.

A receiver at a shot's point (its place and depth: full_wave_shots) is left out of that shot's
record, which its drawn shot says (DrawnShot.left_out_receiver_indices): a profile's record holding
a trace each receiver, its trace there is zeros, whatever the profile adds to the others.

What the profile drew and applied is stated (DrawnProfile), never computed: the profile's truth,
what the records' waves are made of, is its user's."""

import re
import threading
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

import matplotlib.pyplot as plt
import numpy as np
from pydantic import Field, field_validator, model_validator

from sigpipe.algorithms.acquisition.receivers import median_spacing_m, row_positions_m
from sigpipe.algorithms.acquisition.shots import (
    interior_shot_positions_m,
    trigger_errors_s,
)
from sigpipe.algorithms.acquisition.shots import shot_positions_m as drawn_shot_positions_m
from sigpipe.algorithms.forward.waveform.fullwave.checks import check_shots, grid_check
from sigpipe.algorithms.forward.waveform.fullwave.mesh import write_msh
from sigpipe.algorithms.forward.waveform.fullwave.runs import (
    check_par_file_entries,
    check_quality_factor,
)
from sigpipe.algorithms.forward.waveform.fullwave.shots import (
    full_wave_run_waves,
    full_wave_shots,
    shot_places,
)
from sigpipe.algorithms.forward.waveform.noises import SPIKE_STRENGTH, drawn_bad_traces
from sigpipe.algorithms.forward.waveform.seeds import Draw, generator
from sigpipe.algorithms.grounds.drawing.ground import drawn_ground, painted_ground
from sigpipe.algorithms.grounds.drawing.picture import (
    background_cells,
    background_ground,
    painted,
)
from sigpipe.algorithms.grounds.surface import coordinate_at_depth
from sigpipe.figures.forward import plot_run_mesh
from sigpipe.figures.style import save_figure
from sigpipe.io.profile_folder import write_profile
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.acquisition.profile import Profile, ProfileKind
from sigpipe.objects.coordinate import POSITION_MARGIN_M, Coordinate
from sigpipe.objects.forward.checks import Check, ProfileCheck
from sigpipe.objects.forward.mesh import MeshedRun
from sigpipe.objects.forward.modeling import Specfem2D
from sigpipe.objects.forward.noises import Defect
from sigpipe.objects.forward.wavefield import Wavefield
from sigpipe.objects.forward.wavelet import AnyWavelet, FileWavelet
from sigpipe.objects.grounds.drawing import Drawing, DrawingFile, ModeledGround
from sigpipe.objects.grounds.ground import GridFile, ProfileGround, SectionFile
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.model import Finite, Model, NonNegative, Positive, load_yaml, save_yaml
from sigpipe.objects.records.stream import MotionQuantity, Stream
from sigpipe.pipelines.pipeline import Pipeline
from sigpipe.pipelines.steps.forward import (
    BadKind,
    BadTraces,
    Bursts,
    WhiteNoise,
)
from sigpipe.running.tasks import ProgressCallback

DESCRIPTION_FILE = "profile.yaml"
DRAWN_FILE = "drawn.json"
# A written profile's copy of its ground's file, by the kind of file the description names.
GROUND_FILES = {"grid": "ground.hdf5", "section": "ground.json", "drawing": "drawing.json"}
# A written profile's copy of its drawing's background (the drawing's own file is renamed to hold
# it), and of its wavelet's file, each with its file's suffix.
BACKGROUND_FILE = "background"
WAVELET_FILE = "wavelet"
# The folder of a profile's runs' meshes, each a picture and Gmsh's file (write_modeled_profile).
MESH_FOLDER = "meshes"
# The folder of the files a profile's description names, as model_profile read them
# (write_modeled_profile).
MODEL_FOLDER = "model"


class ColumnGround(Model):
    """One column under every position: a VelocityModel, the top layer first and the half-space
    last (its thickness, 0 or the depth it is drawn to, is ignored), at its position's
    elevation."""

    kind: Literal["column"] = "column"
    column: VelocityModel


class ChangingGround(Model):
    """A ground that changes along the profile: a ProfileGround, its two columns, the change between
    them and its variation."""

    kind: Literal["changing"] = "changing"
    ground: ProfileGround


class Receivers(Model):
    """The receivers along the profile: at the `positions_m` given (m, increasing, two at least), or
    `count` of them `spacing_m` apart from x = 0. Placed, their count is theirs (None, or the
    positions' count) and their spacing the median of their gaps unless given: the unit the end
    shots stand out by (Shots). Each at its depth below the ground's surface where it stands,
    `depths_m` (m, one a receiver; None: each on the surface)."""

    positions_m: tuple[Finite, ...] | None = None
    count: int | None = Field(default=None, ge=2)
    spacing_m: Positive | None = None
    depths_m: tuple[NonNegative, ...] | None = None

    @model_validator(mode="after")
    def _placed_or_in_a_row(self) -> Self:
        placed_m = self.positions_m
        if placed_m is None:
            if self.count is None or self.spacing_m is None:
                raise ValueError(
                    "receivers need positions_m, or count and spacing_m for a row from x = 0"
                )
            return self._at_depths(self.count)
        if len(placed_m) < 2:
            raise ValueError(f"positions_m needs at least two receivers. Got {placed_m}.")
        if any(b <= a for a, b in pairwise(placed_m)):
            raise ValueError(
                f"positions_m must increase, with one receiver per place. Got {placed_m}."
            )
        if self.count is not None and self.count != len(placed_m):
            raise ValueError(
                f"positions_m places {len(placed_m)} receivers, but count is {self.count}. Remove "
                "count."
            )
        return self._at_depths(len(placed_m))

    def _at_depths(self, count: int) -> Self:
        """Itself, its depths one for each of its `count` receivers (ValueError where not)."""
        if self.depths_m is not None and len(self.depths_m) != count:
            raise ValueError(
                f"depths_m must give each of the {count} receivers its depth, got "
                f"{len(self.depths_m)}"
            )
        return self


class Shots(Model):
    """Where a profile's shots stand: one past each end, `end_spacing_count` spacings out (None: 1
    to 10, drawn for each end), and the interior shots at each receiver `every`, 2·`every`, ...
    inside the profile (None: none); or, `between`, every shot between receivers (the end shots half
    a spacing less out, the interior ones half-way through the gap before each such receiver); or
    at the `positions_m` given (m along the profile, in order; none yet: an empty tuple). Each shot
    at its time in its record, `times_s` (s, one a shot;
    None: its trigger error, drawn from noise.min_trigger_error_s to
    noise.max_trigger_error_s). Each at its depth below the ground's surface where it stands,
    `depths_m` (m, one a shot; None: each on the surface): given with the shots' positions_m, since
    a rule's shots are drawn."""

    every: int | None = Field(default=None, ge=1)
    between: bool = False
    end_spacing_count: int | None = Field(default=None, ge=1)
    positions_m: tuple[Finite, ...] | None = None
    times_s: tuple[NonNegative, ...] | None = None
    depths_m: tuple[NonNegative, ...] | None = None

    @model_validator(mode="after")
    def _placed(self) -> Self:
        if self.positions_m is not None:
            if list(self.positions_m) != sorted(self.positions_m):
                raise ValueError(
                    f"positions_m must be in order, left to right. Got {self.positions_m}."
                )
            if self.every is not None:
                raise ValueError("Give every or positions_m to place the shots, not both.")
            if self.end_spacing_count is not None:
                raise ValueError(
                    "end_spacing_count places a rule's end shots, but positions_m places the "
                    "shots here. Remove end_spacing_count."
                )
        if self.depths_m is not None:
            if self.positions_m is None:
                raise ValueError(
                    "depths_m needs the shots' positions_m: the shots a rule places (every, "
                    "between) are drawn, not known in advance"
                )
            if len(self.depths_m) != len(self.positions_m):
                raise ValueError(
                    f"depths_m must give each of the {len(self.positions_m)} shots its depth, "
                    f"got {len(self.depths_m)}"
                )
        return self


class Recording(Model):
    """Each record: from time 0 to `duration_s` (s, its last sample's time, as a read record's),
    sampled at `sampling_frequency_hz` (Hz), holding the ground's vertical displacement, velocity
    or acceleration (`quantity`)."""

    duration_s: Positive
    sampling_frequency_hz: Positive
    quantity: MotionQuantity

    @model_validator(mode="after")
    def _a_sample(self) -> Self:
        if self.duration_s * self.sampling_frequency_hz < 1:
            raise ValueError(
                f"duration_s must cover at least one sample. Got {self.duration_s} s at "
                f"{self.sampling_frequency_hz} Hz."
            )
        return self


class ShotSource(Model):
    """Each shot's source: its `wavelet`, of any kind (sigpipe's objects.forward.wavelet: a
    band's, a Ricker, an Ormsby, a Klauder, a sinusoid or a file's, its path relative to the
    description's file or absolute)."""

    wavelet: AnyWavelet


class ProfileNoise(Model):
    """What a profile adds to its records' waves.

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
    - clean: none of these (the profile's clean twin): no noise, no burst, no spike, no bad trace,
      every shot at time 0;
    - draw: 0 for the noise, bursts and spikes the seed draws; another number draws them anew,
      the rest of the profile as it is."""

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
                "A noise band needs both min_frequency_hz and max_frequency_hz, or neither. Got "
                f"{low_hz} and {high_hz}."
            )
        if low_hz is not None and high_hz is not None and not low_hz < high_hz:
            raise ValueError(
                f"The noise band needs min_frequency_hz below max_frequency_hz. Got {low_hz} and "
                f"{high_hz}."
            )
        if low_hz is not None and self.snr_db is None:
            raise ValueError(
                f"A noise band needs snr_db. Got min_frequency_hz {low_hz} and no snr_db."
            )
        if not self.min_trigger_error_s <= self.max_trigger_error_s:
            raise ValueError(
                "min_trigger_error_s must be at most max_trigger_error_s. Got "
                f"{self.min_trigger_error_s} and {self.max_trigger_error_s}."
            )
        return self


class ProfileDescription(Model):
    """A profile's description, its sections each a model: the `ground` (a column, a changing
    ground, a grid file, a section file or a drawing file, tagged by its `kind`) and its
    `quality_factor` (the shear one of every layer, which SPECFEM2D's standard linear solids model
    at the runs' Q_REFERENCE_FREQUENCY_HZ: a medium's property, not a source's; None: an elastic
    profile, no attenuation), the `receivers` (None: none placed yet), `shots`, `record` and
    `source`, what is added to the
    records (`noise`: nothing unless it says), SPECFEM2D's settings (`specfem2d`: an axisymmetric
    run takes only a ground the same all along, a ground that changes runs in plane strain; a
    bulk quality factor is refused on an elastic profile), and the `seed` every random part draws
    from."""

    ground: Annotated[
        ColumnGround | ChangingGround | GridFile | SectionFile | DrawingFile,
        Field(discriminator="kind"),
    ]
    quality_factor: Positive | None
    receivers: Receivers | None
    shots: Shots
    record: Recording
    source: ShotSource
    noise: ProfileNoise = ProfileNoise()
    specfem2d: Specfem2D
    seed: int = Field(default=0, ge=0)

    @field_validator("specfem2d", mode="after")
    @classmethod
    def _par_file_entries(cls, settings: Specfem2D) -> Specfem2D:
        check_par_file_entries(settings.par_file_entries)
        return settings

    @model_validator(mode="after")
    def _a_profile(self) -> Self:
        check_quality_factor(self.quality_factor, self.specfem2d)
        nyquist_hz = self.record.sampling_frequency_hz / 2
        highest_hz = self.noise.max_frequency_hz
        if highest_hz is not None and not highest_hz < nyquist_hz:
            raise ValueError(
                f"noise.max_frequency_hz must be below the Nyquist frequency ({nyquist_hz:g} Hz). "
                f"Got {highest_hz}."
            )
        receiver_count = len(receiver_positions_m(self.receivers))
        if self.noise.bad_traces and not receiver_count:
            raise ValueError("noise.bad_traces needs receivers. Place them first.")
        for kind, receiver in self.noise.bad_traces:
            if not 0 <= receiver < receiver_count:
                raise ValueError(
                    f"A bad trace needs a receiver from 0 to {receiver_count - 1}. Got {receiver} "
                    f"({kind})."
                )
        latest_s = self.noise.max_trigger_error_s
        if not latest_s < self.record.duration_s:
            raise ValueError(
                "noise.max_trigger_error_s must be less than the record length "
                f"({self.record.duration_s:g} s). Got {latest_s}."
            )
        times_s = self.shots.times_s
        if times_s is not None:
            count = shot_count(self)
            if len(times_s) != count:
                raise ValueError(
                    f"shots.times_s needs one time for each of the {count} shots. Got "
                    f"{len(times_s)}."
                )
            if max(times_s) >= self.record.duration_s:
                raise ValueError(f"shots.times_s must be below the record length. Got {times_s}.")
        return self


class DrawnShot(Model):
    """A shot the profile modeled: the `record` (its file's name) it is, its `position_m` along the
    profile, its `time_s` in the record (s): its trigger error, which the record's file does not
    say, and the receivers left out of its record (`left_out_receiver_indices`, from 0 in the
    profile's receivers: one at its point, whose trace in the record's file is zeros)."""

    record: str
    position_m: float
    time_s: float
    left_out_receiver_indices: tuple[int, ...]


class DrawnProfile(Model):
    """What a profile drew and applied, as it states it: its `shots` (in the order of their
    positions: the order of their records) and its `bad_traces` (in the order they are applied,
    each its kind, its receiver's index and what its kind drew)."""

    shots: tuple[DrawnShot, ...]
    bad_traces: tuple[Defect, ...]


class ModeledProfile(Model):
    """A profile modeled: its `description`, its `records` by file name (a Stream each, float32,
    from time 0, on its shot's acquisition, a trace of zeros for a receiver left out of it), what
    it `drew`, the `meshes` of the SPECFEM2D runs
    that modeled its shots, each placed along the profile with the shots it models, and the `files`
    its description names as model_profile read them (named_files: each one's bytes by its path),
    which write_modeled_profile writes, reading none."""

    description: ProfileDescription
    records: dict[str, Stream]
    drew: DrawnProfile
    meshes: tuple[MeshedRun, ...]
    files: dict[Path, bytes]


def read_description(path: Path) -> ProfileDescription:
    """The profile described in `path` (YAML), the files it names by a relative path beside it
    (located_in; sigpipe's load_yaml's ValueError where it describes no profile)."""
    return located_in(load_yaml(path, ProfileDescription, "profile description"), path.parent)


def located_in(description: ProfileDescription, folder: Path) -> ProfileDescription:
    """`description` with each file it names by a relative path, its ground's and its wavelet's,
    read in `folder` (where its own file is), resolved (a path up out of a folder not made yet
    holds, as a drawing's background does: background_cells); an absolute path kept."""
    ground, source = description.ground, description.source
    if isinstance(ground, GridFile | SectionFile | DrawingFile) and not ground.path.is_absolute():
        description = description.replace(
            ground=ground.replace(path=(folder / ground.path).resolve())
        )
    wavelet = source.wavelet
    if isinstance(wavelet, FileWavelet) and not wavelet.path.is_absolute():
        description = description.replace(
            source=source.replace(wavelet=wavelet.replace(path=(folder / wavelet.path).resolve()))
        )
    return description


def described_ground(description: ProfileDescription) -> ModeledGround:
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


def named_files(description: ProfileDescription) -> dict[Path, bytes]:
    """The files `description` names, read now, each one's bytes by its path as named: its
    ground's (a grid's, a section's or a drawing's file), a drawing's background (its path read
    in the drawing's folder) and its wavelet's; none for a column, a changing ground or a wavelet
    of no file. OSError where one cannot be read, and Drawing's ValidationError where the drawing's
    file holds no drawing."""
    files: dict[Path, bytes] = {}
    ground, wavelet = description.ground, description.source.wavelet
    if isinstance(ground, GridFile | SectionFile | DrawingFile):
        files[ground.path] = ground.path.read_bytes()
    if isinstance(ground, DrawingFile):
        background = Drawing.model_validate_json(files[ground.path]).background
        if background is not None:
            background_path = ground.path.parent / background.path
            files[background_path] = background_path.read_bytes()
    if isinstance(wavelet, FileWavelet):
        files[wavelet.path] = wavelet.path.read_bytes()
    return files


def receiver_positions_m(receivers: Receivers | None) -> tuple[float, ...]:
    """The receivers' positions (m along the profile), in order: those given, or a row from 0; none
    where none are placed."""
    if receivers is None:
        return ()
    if receivers.positions_m is not None:
        return receivers.positions_m
    assert receivers.count is not None and receivers.spacing_m is not None  # validated: a row
    return row_positions_m(receivers.count, receivers.spacing_m)


def receiver_depths_m(receivers: Receivers | None) -> tuple[float, ...]:
    """The receivers' depths (m below the ground's surface where each stands), in order: those
    given, or 0 each (on the surface); none where none are placed."""
    if receivers is not None and receivers.depths_m is not None:
        return receivers.depths_m
    return (0.0,) * len(receiver_positions_m(receivers))


def receiver_spacing_m(receivers: Receivers) -> float:
    """The receivers' spacing (m): that given, or the median gap between those placed."""
    if receivers.spacing_m is not None:
        return receivers.spacing_m
    return median_spacing_m(receiver_positions_m(receivers))


def shot_positions_m(description: ProfileDescription) -> tuple[float, ...]:
    """The shots' positions (m along the profile) in order: those given; or the rule's, its end
    shots drawn from the stream Draw.SHOTS of the seed where their spacings out are not given
    (algorithms.acquisition.shots), none without receivers."""
    shots, receivers = description.shots, description.receivers
    if shots.positions_m is not None:
        return shots.positions_m
    if receivers is None:
        return ()
    return drawn_shot_positions_m(
        receiver_positions_m(receivers),
        receiver_spacing_m(receivers),
        shots.every,
        shots.between,
        shots.end_spacing_count,
        generator(description.seed, Draw.SHOTS),
    )


def shot_depths_m(description: ProfileDescription) -> tuple[float, ...]:
    """The shots' depths (m below the ground's surface where each stands), in the order of their
    positions: those given, or 0 each (on the surface)."""
    if description.shots.depths_m is not None:
        return description.shots.depths_m
    return (0.0,) * shot_count(description)


def shot_count(description: ProfileDescription) -> int:
    """How many shots the profile has (the positions given, or the end shots and the interior
    ones; none of the rule's without receivers)."""
    shots = description.shots
    if shots.positions_m is not None:
        return len(shots.positions_m)
    if description.receivers is None:
        return 0
    interior_m = (
        ()
        if shots.every is None
        else interior_shot_positions_m(
            receiver_positions_m(description.receivers), shots.every, shots.between
        )
    )
    return 2 + len(interior_m)


def shot_times_s(description: ProfileDescription) -> tuple[float, ...]:
    """Each shot's time (s) in its record: 0 on a clean profile; those given; or its trigger error,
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


def unplaced(description: ProfileDescription) -> str | None:
    """What `description`'s profile lacks to be modeled, said for its user: its receivers, then a
    shot; None where it has both."""
    if description.receivers is None:
        return "Place the receivers first"
    if not shot_count(description):
        return "Place a shot first"
    return None


def placed_as(description: ProfileDescription, profile: Profile) -> ProfileDescription:
    """`description` placed as `profile` stands: its receivers at the profile's places along it;
    for an active profile, a shot at each place its records' shots stood and its records' length
    (the longest's) and sampling; a passive profile's records hold no shot: no shot then, the
    record `description`'s. Places within POSITION_MARGIN_M of the one before are one
    (_places_m). The rest is `description`'s."""
    receivers = Receivers(positions_m=_places_m(receiver.x_m for receiver in profile.receivers))
    if profile.kind == ProfileKind.PASSIVE:
        return description.replace(receivers=receivers, shots=Shots(positions_m=()))
    shots = Shots(
        positions_m=_places_m(one.source.x_m for one in profile.records if one.source is not None)
    )
    record = description.record.replace(
        duration_s=max(one.duration_s for one in profile.records),
        sampling_frequency_hz=profile.sampling_frequency_hz,
    )
    return description.replace(receivers=receivers, shots=shots, record=record)


def _places_m(positions_m: Iterable[float]) -> tuple[float, ...]:
    """`positions_m` (m along the profile) in order, those within POSITION_MARGIN_M of the one kept
    before one place."""
    places_m: list[float] = []
    for position_m in sorted(positions_m):
        if not places_m or position_m - places_m[-1] > POSITION_MARGIN_M:
            places_m.append(position_m)
    return tuple(places_m)


def model_profile(
    description: ProfileDescription,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
    *,
    frame_count: int | None = None,
    on_waves: Callable[[MeshedRun, Wavefield], None] | None = None,
) -> ModeledProfile:
    """The profile `description` describes (the module says how): each shot SPECFEM2D's, modeled on
    the `workers` cores (full_wave_shots shares them), `on_progress(done, total)` told first and
    as each is modeled; `stop`, once set, stops it (sigpipe.running.tasks.Stopped). Called from a
    script, its call under `if __name__ == "__main__":` (its meshing's worker processes import the
    script again). Where `frame_count` is given, each run's waves, that many frames of the
    records' quantity, handed to `on_waves(run, waves)` with its mesh once the runs are modeled
    (full_wave_shots: its waves from its shot, at their times from its start; a shot's:
    wavefields.shot_waves, at its DrawnShot's position and time). The files the
    description names are read at its start (named_files), before the profile is modeled from them,
    and held as read (`files`): write_modeled_profile writes them so, whatever becomes of the files
    since. ValueError where the physics refuses it (a ground that changes under an axisymmetric
    geometry, a wavelet SPECFEM2D's mesh cannot hold, a noise band holding no frequency of the
    records), a profile lacks its receivers or a shot (unplaced's sentence), or for a frame count
    without on_waves or on_waves without one; named_files' errors."""
    missing = unplaced(description)
    if missing is not None:
        raise ValueError(missing)
    files = named_files(description)
    ground = described_ground(description)
    record = description.record
    positions_m = shot_positions_m(description)
    times_s = shot_times_s(description)
    acquisitions = profile_acquisitions(description, ground)
    modeled, meshes = full_wave_shots(
        acquisitions,
        ground,
        record.sampling_frequency_hz,
        record.duration_s,
        description.source.wavelet,
        description.quality_factor,
        description.specfem2d,
        times_s,
        record.quantity,
        workers=workers,
        on_progress=on_progress,
        stop=stop,
        frame_count=frame_count,
        on_waves=on_waves,
    )
    filled = [_on_every_receiver(stream, acquisitions[0].receivers) for stream in modeled]
    streams = [stream for stream, _ in filled]
    width = len(str(len(positions_m)))  # the names sort as the shots do
    names = [f"{number + 1:0{width}d}.mseed" for number in range(len(positions_m))]
    noise = description.noise
    bad_traces: tuple[Defect, ...] = ()
    if not noise.clean:
        streams = [
            _zeroed(stream, left_out)
            for stream, (_, left_out) in zip(_noises(description).run(streams), filled, strict=True)
        ]
        if noise.bad_traces:
            bad_traces = drawn_bad_traces(
                noise.bad_traces, description.seed, record.sampling_frequency_hz
            )
    return ModeledProfile(
        description=description,
        records=dict(zip(names, streams, strict=True)),
        drew=DrawnProfile(
            shots=tuple(
                DrawnShot(
                    record=name,
                    position_m=position_m,
                    time_s=time_s,
                    left_out_receiver_indices=left_out,
                )
                for name, position_m, time_s, (_, left_out) in zip(
                    names, positions_m, times_s, filled, strict=True
                )
            ),
            bad_traces=bad_traces,
        ),
        meshes=tuple(meshes),
        files=files,
    )


def check_profile(
    description: ProfileDescription,
    workers: int,
    on_progress: ProgressCallback | None = None,
    stop: threading.Event | None = None,
    *,
    timed: bool = True,
    frame_count: int | None = None,
    on_timing: ProgressCallback | None = None,
) -> ProfileCheck:
    """The Check of the profile `description` describes, modeled by model_profile on the `workers`
    cores (checks.check_shots, on the runs model_profile models): a drawing's grid checked first
    (checks.grid_check), the runs neither meshed nor checked where it fails; its runs meshed and
    checked, then, where `timed`, their modeling tried (their waves `frame_count` frames where
    given); `on_progress(done, total)` told over the meshes, `on_timing(done, total)` over the
    trials. `stop`, once set, stops it
    (sigpipe.running.tasks.Stopped). Called from a script, under its guard as model_profile.
    ValueError as model_profile's for a profile that lacks its receivers or a shot, or that the
    physics refuses."""
    missing = unplaced(description)
    if missing is not None:
        raise ValueError(missing)
    grid: tuple[Check, ...] = ()
    if isinstance(description.ground, DrawingFile):
        drawing = description.ground.read()
        background = background_ground(drawing, description.ground.path.parent)
        cells = painted(drawing, background_cells(drawing, background))
        grid = (grid_check(drawing, cells),)
        if grid[0].verdict == "fails":
            return ProfileCheck(checks=grid, modeling_time=None)
        ground: ModeledGround = painted_ground(drawing, background, cells)
    else:
        ground = described_ground(description)
    record = description.record
    checked = check_shots(
        ground,
        *shot_places(ground, profile_acquisitions(description, ground)),
        record.sampling_frequency_hz,
        record.duration_s,
        description.source.wavelet,
        description.quality_factor,
        description.specfem2d,
        quantity=record.quantity,
        timed=timed,
        frame_count=frame_count,
        workers=workers,
        on_progress=on_progress,
        on_timing=on_timing,
        stop=stop,
    )
    return checked.replace(checks=(*grid, *checked.checks))


def shot_run_waves(
    description: ProfileDescription,
    shot_index: int,
    frame_count: int,
    stop: threading.Event | None = None,
    workers: int = 1,
) -> tuple[MeshedRun, Wavefield]:
    """The run that models the profile's shot `shot_index` (from 0, its records' order), modeled
    alone with its waves, `frame_count` frames of its records' quantity, on the `workers` cores (a
    run split over them with Open MPI: runs.simulate), as model_profile hands them over:
    its mesh placed along the profile (one of the profile's meshes) and its waves over its section
    from its shot, at their times from its start (full_wave_run_waves; the shot's, at its place and
    time in its record: wavefields.shot_waves). `stop`, once set, stops it
    (sigpipe.running.tasks.Stopped). ValueError for a shot the profile does not hold, and
    model_profile's."""
    ground = described_ground(description)
    record = description.record
    return full_wave_run_waves(
        profile_acquisitions(description, ground),
        shot_index,
        frame_count,
        ground,
        record.sampling_frequency_hz,
        record.duration_s,
        description.source.wavelet,
        description.quality_factor,
        description.specfem2d,
        record.quantity,
        stop=stop,
        workers=workers,
    )


def _on_every_receiver(
    stream: Stream, receivers: tuple[Coordinate, ...]
) -> tuple[Stream, tuple[int, ...]]:
    """`stream`, a shot's record on the receivers that record it, on every one of the profile's
    `receivers` (a profile's record holds a trace each), a receiver left out of it a trace of
    zeros; and the indices of those left out (from 0)."""
    acquisition = known_acquisition(stream.acquisition)
    rows = [
        next(
            (
                row
                for row, one in enumerate(acquisition.receivers)
                if one.distance_to(receiver) <= POSITION_MARGIN_M
            ),
            None,
        )
        for receiver in receivers
    ]
    amplitudes = np.zeros((len(receivers), stream.sample_count), dtype=np.float32)
    for index, row in enumerate(rows):
        if row is not None:
            amplitudes[index] = stream.amplitudes[row]
    return stream.replace(
        amplitudes=amplitudes, acquisition=acquisition.replace(receivers=receivers)
    ), tuple(index for index, row in enumerate(rows) if row is None)


def _zeroed(stream: Stream, receiver_indices: tuple[int, ...]) -> Stream:
    """`stream` with the traces of `receiver_indices` zeros: those left out of it."""
    if not receiver_indices:
        return stream
    amplitudes = stream.amplitudes.copy()
    amplitudes[list(receiver_indices)] = 0.0
    return stream.replace(amplitudes=amplitudes)


def profile_acquisitions(
    description: ProfileDescription, ground: ModeledGround
) -> list[LinearAcquisition]:
    """Each shot's acquisition over `ground` (the description's: described_ground), in the order
    of the shots' positions: its source and the receivers, each at its place along the profile and
    its elevation, its depth below the ground's surface there (coordinate_at_depth)."""
    receivers = description.receivers
    stations = tuple(
        coordinate_at_depth(ground, position_m, depth_m)
        for position_m, depth_m in zip(
            receiver_positions_m(receivers), receiver_depths_m(receivers), strict=True
        )
    )
    return [
        LinearAcquisition(
            source=coordinate_at_depth(ground, position_m, depth_m), receivers=stations
        )
        for position_m, depth_m in zip(
            shot_positions_m(description), shot_depths_m(description), strict=True
        )
    ]


def _noises(description: ProfileDescription) -> Pipeline:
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


def write_modeled_profile(profile: ModeledProfile, folder: Path) -> None:
    """`profile` written into `folder` (made where missing; FileExistsError where it holds anything:
    a profile is written into a new or empty folder): the profile its records make (sigpipe's
    write_profile: each record a MiniSEED file, the receivers' and the shots' places, their z the
    elevation, the surface's less their depth), DESCRIPTION_FILE (the description, every key: it
    models the profile again), DRAWN_FILE (what the profile drew and applied) and MESH_FOLDER: each
    run's mesh (.hdf5, the MeshedRun itself: MeshedRun.load reads it), a picture of it (.png,
    plot_run_mesh) and Gmsh's file of it (.msh, write_msh: `gmsh <file>` opens it), named for the
    shot it models (shot<n>, n from 1 zero-padded to the shot count's width, as the records are),
    all_shots for a run that models every shot (a ground the same all along), shots_<depth>_m_down
    for one that models every shot at one depth, shots<n>_<m>... for one that models some
    (run_name). The files the description names are written into
    MODEL_FOLDER as model_profile read them (the profile's `files`: write_modeled_profile reads no
    file), which a profile's reading leaves as it leaves MESH_FOLDER (its records are the folder's
    own files): a ground's file (a grid's, a section's or a drawing's) as GROUND_FILES names it, the
    description naming it there; a drawing's background file beside it, as BACKGROUND_FILE, the
    drawing naming it so; a wavelet's file, as WAVELET_FILE, the description naming it so. The
    folder holds all that models the profile again, and no path outside it."""
    write_profile(folder, profile.records)
    (folder / MESH_FOLDER).mkdir()
    for run in profile.meshes:
        name = run_name(run, profile.description)
        run.save(folder / MESH_FOLDER / f"{name}.hdf5")
        figure = plot_run_mesh(run)
        save_figure(figure, folder / MESH_FOLDER / f"{name}.png")
        plt.close(figure)
        write_msh(run, folder / MESH_FOLDER / f"{name}.msh")
    description, files = profile.description, profile.files
    source = description.source
    if isinstance(wavelet := source.wavelet, FileWavelet):
        copied_wavelet = _in_model(folder, f"{WAVELET_FILE}{wavelet.path.suffix}")
        (folder / copied_wavelet).write_bytes(files[wavelet.path])
        description = description.replace(
            source=source.replace(wavelet=wavelet.replace(path=copied_wavelet))
        )
    ground = description.ground
    if isinstance(ground, GridFile | SectionFile):
        copied = _in_model(folder, GROUND_FILES[ground.kind])
        (folder / copied).write_bytes(files[ground.path])
        description = description.replace(ground=ground.replace(path=copied))
    elif isinstance(ground, DrawingFile):
        drawing = Drawing.model_validate_json(files[ground.path])
        if (background := drawing.background) is not None:
            copied_background = _in_model(folder, f"{BACKGROUND_FILE}{background.path.suffix}")
            (folder / copied_background).write_bytes(files[ground.path.parent / background.path])
            drawing = drawing.replace(  # beside the drawing
                background=background.replace(path=Path(copied_background.name))
            )
        copied = _in_model(folder, GROUND_FILES[ground.kind])
        drawing.save(folder / copied)
        description = description.replace(ground=ground.replace(path=copied))
    save_yaml(description, folder / DESCRIPTION_FILE)
    profile.drew.save(folder / DRAWN_FILE)


def _in_model(folder: Path, name: str) -> Path:
    """Where `name` lies in `folder`'s MODEL_FOLDER (made where missing), relative to `folder`."""
    (folder / MODEL_FOLDER).mkdir(exist_ok=True)
    return Path(MODEL_FOLDER, name)


def run_name(run: MeshedRun, description: ProfileDescription) -> str:
    """The name of `run`'s files in MESH_FOLDER, `run` one of the runs of the profile `description`
    describes: shot<n> for a run modeling one shot, all_shots for one modeling every shot,
    shots_<depth>_m_down for one modeling every shot at one depth (within POSITION_MARGIN_M), and
    shots<n>_<m>... for one modeling some of them, its shots' numbers (free edges spun about each
    shot: those as far from the model's far end); n as write_modeled_profile numbers the shots."""
    return _shots_name(run.shot_indices, np.asarray(shot_depths_m(description)))


def run_shot_indices(name: str, description: ProfileDescription) -> tuple[int, ...]:
    """The shots (from 0, in their order) that the run of the profile `description` describes whose
    files are named `name` models: run_name read back, without the run's mesh. ValueError for a
    name run_name gives none of the profile's runs."""
    depths_m = np.asarray(shot_depths_m(description))
    count = depths_m.size
    # Every shot, every shot at one depth, and the shots the name numbers (shot<n>, shots<n>_<m>),
    # each named as run_name names it: the one named so.
    candidates = [tuple(range(count))]
    candidates += [
        tuple(np.flatnonzero(np.abs(depths_m - depth_m) <= POSITION_MARGIN_M).tolist())
        for depth_m in depths_m
    ]
    if numbered := re.fullmatch(r"shots?(\d+(?:_\d+)*)", name):
        candidates.append(tuple(int(number) - 1 for number in numbered[1].split("_")))
    for shots in candidates:
        if all(0 <= shot < count for shot in shots) and _shots_name(shots, depths_m) == name:
            return shots
    raise ValueError(f"No run of the profile is named {name!r}.")


def _shots_name(shots: tuple[int, ...], depths_m: np.ndarray) -> str:
    """The name run_name gives a run modeling `shots` of a profile whose shots stand at
    `depths_m`."""
    count = depths_m.size
    width = len(str(count))
    if len(shots) == 1:
        return f"shot{shots[0] + 1:0{width}d}"
    if len(shots) == count:
        return "all_shots"
    depth_m = float(depths_m[shots[0]])
    if np.count_nonzero(np.abs(depths_m - depth_m) <= POSITION_MARGIN_M) == len(shots):
        return f"shots_{depth_m:g}_m_down"
    return "shots" + "_".join(f"{shot + 1:0{width}d}" for shot in shots)


def read_profile_files(folder: Path) -> tuple[ProfileDescription, DrawnProfile]:
    """The description and what the profile drew that `write_modeled_profile` wrote into `folder`
    (read_description's and Model.load's errors)."""
    return read_description(folder / DESCRIPTION_FILE), DrawnProfile.load(folder / DRAWN_FILE)
