"""Who made a window's curves: an automatic picker, or a person, by hand.

Each change a person makes to a mode's curve is recorded (picks_edited.json in the window's
folder: the time of each mode's last change), and each automatic pick of each mode
(picks_auto.json: the line's mode picker labels higher modes too); a caller may know of other
automatic picks of the fundamental mode, at times it gives. A curve changed by hand after its
mode's last automatic pick is the person's, verified by them: nothing automatic changes it. A mode
no picker is known to have picked is a person's. The records name each mode with its wave
(mode_name: rayleigh_0, rayleigh_1)."""

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from sigpipe.objects.dispersion import WaveType, mode_name
from sigpipe.objects.model import write_atomic

EDITS_FILE = "picks_edited.json"
AUTO_FILE = "picks_auto.json"
# A record of changes without modes (older ones): its one time stands for every mode.
EVERY_MODE = "*"

type Origin = Literal["auto", "hand"]


def mark_edited(window: Path, *, wave_type: WaveType, mode: int) -> None:
    """Record that a person changed the curve of `wave_type` waves' mode `mode` in window folder
    `window`, now."""
    now = datetime.now(UTC).isoformat()
    modes = {**_edits(window), mode_name(wave_type, mode): now}
    write_atomic(window / EDITS_FILE, json.dumps({"edited_at": now, "modes": modes}))


def mark_auto(window: Path, *, wave_type: WaveType, modes: Iterable[int]) -> None:
    """Record that an automatic picker picked `wave_type` waves' `modes` in window folder
    `window`, now, the other modes' times kept."""
    now = datetime.now(UTC).isoformat()
    times = {**_autos(window, wave_type), **{mode_name(wave_type, mode): now for mode in modes}}
    write_atomic(window / AUTO_FILE, json.dumps({"picked_at": now, "modes": times}))


def edited_at(window: Path, *, wave_type: WaveType, mode: int) -> datetime | None:
    """When a person last changed the curve of `wave_type` waves' mode `mode` in window folder
    `window`; None when nobody did."""
    edits = _edits(window)
    names = (mode_name(wave_type, mode), EVERY_MODE)
    known = [datetime.fromisoformat(edits[name]) for name in names if name in edits]
    return max(known) if known else None


def auto_at(window: Path, *, wave_type: WaveType, mode: int) -> datetime | None:
    """When an automatic picker last picked `wave_type` waves' mode `mode` in window folder
    `window`; None when none did."""
    value = _autos(window, wave_type).get(mode_name(wave_type, mode))
    return datetime.fromisoformat(value) if value else None


def curve_origin(
    window: Path, *, wave_type: WaveType, mode: int, picked_at: datetime | None
) -> Origin:
    """Who made the curve of `wave_type` waves' mode `mode` in window folder `window`: automatic
    when its last automatic pick (one at `picked_at`, the fundamental mode's alone, or one
    recorded for the mode) came after any change by hand, else a person's, as a curve no picker
    is known to have made (a run from before the records)."""
    recorded = auto_at(window, wave_type=wave_type, mode=mode)
    picks = [at for at in (picked_at if mode == 0 else None, recorded) if at is not None]
    if not picks:
        return "hand"
    edited = edited_at(window, wave_type=wave_type, mode=mode)
    return "hand" if edited is not None and edited > max(picks) else "auto"


def _autos(window: Path, wave_type: WaveType) -> dict[str, str]:
    """The window's record of automatic picks: each mode's time, or an older record's one time,
    the fundamental mode's (of `wave_type` waves, the window's)."""
    path = window / AUTO_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("modes")
    if isinstance(modes, dict):
        return {str(name): str(at) for name, at in modes.items()}
    at = data.get("picked_at")
    return {mode_name(wave_type, 0): at} if isinstance(at, str) else {}


def _edits(window: Path) -> dict[str, str]:
    """The window's record of changes by hand: each mode's time, or an older record's one time
    for every mode."""
    path = window / EDITS_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("modes")
    if isinstance(modes, dict):
        return {str(name): str(at) for name, at in modes.items()}
    at = data.get("edited_at")
    return {EVERY_MODE: at} if isinstance(at, str) else {}
