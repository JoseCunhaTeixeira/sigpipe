"""A record's first steps, on the whole record: trace editing, mute and filter, saved as a stream
for the windows to read."""

from pathlib import Path
from typing import Any

from sigpipe.algorithms.presets import (
    ActivePreset,
    PassivePreset,
    Preset,
    stage_kwargs,
    transformer_kwargs,
)
from sigpipe.base.transformer import Pipeline, Transformer
from sigpipe.objects.acquisition import LinearAcquisition
from sigpipe.objects.profile import Profile, Record
from sigpipe.objects.stream import Stream
from sigpipe.objects.window import Window
from sigpipe.transformers.detrending import Detrend
from sigpipe.transformers.filtering import Filter
from sigpipe.transformers.loading import Load
from sigpipe.transformers.muting import Mute
from sigpipe.transformers.plotting import Plot
from sigpipe.transformers.saving import Save
from sigpipe.transformers.shifting import Shift

# A preprocessed record, as sigpipe's Save names a single stream.
PREPROCESSED = "Stream_0000.hdf5"


class RecordPreprocessing(Transformer[object, Stream]):
    """One record of `profile`, its file in the profile's folder under `input_dir`, preprocessed
    as `preset` says, written to `output_folder` (None: in memory):
    the same for every window that uses the record, since each step works trace by trace. In the
    modes that process shots, the shot's time origin is corrected first (trigger_shift_s): the
    trigger is part of the muting. Not `muted`, the record before its muting: neither its trigger
    shifted nor muted. A passive line has neither (presets.yaml)."""

    preset: Preset
    record: Record
    profile: Profile
    input_dir: Path
    output_folder: Path | None = None
    muted: bool = True

    def pipeline(self) -> Pipeline:
        """Its steps."""
        preset, muted = self.preset, self.muted
        load = load_record(self.record, self.profile, self.input_dir)
        # The presets with a trigger stage: active and passive-active.
        head = (
            load >> Shift(params={"trigger_time": trigger_shift_s(preset, self.record)})
            if "trigger" in type(preset).model_fields and muted
            else Pipeline(steps=[load])
        )
        # A muting of the trigger alone (no bound): the shift, and nothing muted.
        muting = _muting(preset)
        bounds = ("min_time", "max_time", "min_velocity", "max_velocity")
        bounded = any(muting.get(bound) is not None for bound in bounds)
        chain = (
            head
            >> Detrend(method="constant")
            >> Detrend(method="linear")
            >> (
                Mute(**transformer_kwargs(preset, "muting"))
                if bounded and muted
                else Mute(method="none")
            )
            >> Filter(**transformer_kwargs(preset, "filtering"))
        )
        if self.output_folder is None:
            return chain
        # Saved, and its figure.
        return chain >> Save(folder_path=self.output_folder) >> Plot(folder_path=self.output_folder)

    def transform(self, data: object = None) -> list[Stream]:  # noqa: ARG002
        streams: list[Stream] = self.pipeline().run(show_log=False)
        return streams


def _muting(preset: ActivePreset | PassivePreset) -> dict[str, Any]:
    fields = type(preset).model_fields
    return stage_kwargs(preset, "muting") if "muting" in fields else {"method": "none"}


def muting_on(preset: ActivePreset | PassivePreset) -> bool:
    """Whether `preset`'s preprocessing mutes its records, the trigger's shift with it (a
    passive line has neither)."""
    return _muting(preset)["method"] != "none" and "trigger" in type(preset).model_fields


def trigger_shift_s(preset: ActivePreset | PassivePreset, record: Record) -> float:
    """The shift `preset`'s preprocessing gives `record`'s time origin, s: with its muting on,
    the trigger's time or, left to None, the record's own trigger from its file; off, none, the
    record left as recorded (a passive line has no trigger)."""
    if not muting_on(preset):
        return 0.0
    given = stage_kwargs(preset, "trigger")["trigger_time"]
    return float(given if given is not None else record.trigger_time or 0.0)


def shot_time_s(preset: ActivePreset | PassivePreset, record: Record) -> float:
    """Where `record`'s shot is on it as recorded, s: where its muting's shift puts the time
    origin (trigger_shift_s), else its file's trigger, else 0."""
    if muting_on(preset):
        return trigger_shift_s(preset, record)
    return float(record.trigger_time or 0.0)


def unmuted_record(
    preset: ActivePreset | PassivePreset, record: Record, profile: Profile, input_dir: Path
) -> Stream:
    """`record` (its file in `profile`'s folder under `input_dir`) preprocessed as `preset` has
    it but before its muting, in memory: neither its trigger shifted (part of the muting) nor
    muted, its times the file's, its shot at shot_time_s. What its signal checks measure: a
    muting zeroes their noise window after the slowest arrival, a trigger's shift drops the one
    before the trigger."""
    return RecordPreprocessing(
        preset=preset, record=record, profile=profile, input_dir=input_dir, muted=False
    ).transform()[0]


def record_folder(records_folder: Path, name: str) -> Path:
    """Where the record of file name `name` has its preprocessed stream and figure:
    <records_folder>/<its name's stem>."""
    return records_folder / Path(name).stem


def load_record(record: Record, profile: Profile, input_dir: Path) -> Load:
    """Load a whole record, its file in `profile`'s folder under `input_dir`: every receiver of
    the profile."""
    # A passive record has no source: the first receiver stands in, as in build_windows.
    source = record.source if record.source is not None else profile.receivers[0]
    acquisition = LinearAcquisition(source=source, receivers=profile.receivers)
    return Load(
        file_paths=[input_dir / profile.name / record.name],
        data_type="seismic",
        params={"acquisitions": [acquisition]},
    )


def load_preprocessed(window: Window, records_folder: Path) -> Load:
    """The window's records, preprocessed, cut to the window's receivers (each record its own,
    when some of its traces are excluded): what Load does on raw records with
    receivers_to_load."""
    paths = [record_folder(records_folder, name) / PREPROCESSED for name in window.records]
    return Load(
        file_paths=paths,
        data_type="stream",
        params={
            "acquisitions": window.acquisitions,
            "receivers_to_load": window.receiver_indices_by_record or window.receiver_indices,
        },
    )
