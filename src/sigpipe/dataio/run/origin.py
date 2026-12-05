"""Who made a window's curves: an automatic picker, or a person, by hand.

Each change a person makes to a mode's curve is recorded (picks_edited.json in the window's
folder: the time of each mode's last change), and each automatic pick of each mode
(picks_auto.json: the line's mode picker labels higher modes too); a caller may know of other
automatic picks of M0, at times it gives. A curve changed by hand after its mode's last automatic
pick is the person's, verified by them: nothing automatic changes it. A mode no picker is known
to have picked is a person's."""

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.run.writing import write_atomic

EDITS_FILE = "picks_edited.json"
AUTO_FILE = "picks_auto.json"
M0 = Mode(wave="M", number=0)
# A record of changes without modes (older ones): its one time stands for every mode.
EVERY_MODE = "*"

type Origin = Literal["auto", "hand"]


def mark_edited(window: Path, mode: Mode) -> None:
    """Record that a person changed `mode`'s curve in window folder `window`, now."""
    now = datetime.now(UTC).isoformat()
    modes = {**_edits(window), mode.label: now}
    write_atomic(window / EDITS_FILE, json.dumps({"edited_at": now, "modes": modes}))


def mark_auto(window: Path, modes: Iterable[Mode] = (M0,)) -> None:
    """Record that an automatic picker picked `modes` in window folder `window`, now, the other
    modes' times kept."""
    now = datetime.now(UTC).isoformat()
    times = {**_autos(window), **{mode.label: now for mode in modes}}
    write_atomic(window / AUTO_FILE, json.dumps({"picked_at": now, "modes": times}))


def edited_at(window: Path, mode: Mode | None = None) -> datetime | None:
    """When a person last changed `mode`'s curve in window folder `window` (any mode's, None);
    None when nobody did."""
    edits = _edits(window)
    labels = list(edits) if mode is None else [mode.label, EVERY_MODE]
    known = [datetime.fromisoformat(edits[label]) for label in labels if label in edits]
    return max(known) if known else None


def auto_at(window: Path, mode: Mode = M0) -> datetime | None:
    """When an automatic picker last picked `mode` in window folder `window`; None when none
    did."""
    value = _autos(window).get(mode.label)
    return datetime.fromisoformat(value) if value else None


def curve_origin(window: Path, mode: Mode, picked_at: datetime | None) -> Origin:
    """Who made `mode`'s curve in window folder `window`: automatic when its last automatic pick
    (one at `picked_at`, M0's alone, or one recorded for the mode) came after any change by
    hand, else a person's, as a curve no picker is known to have made (a run from before the
    records)."""
    picks = [
        at for at in (picked_at if mode == M0 else None, auto_at(window, mode)) if at is not None
    ]
    if not picks:
        return "hand"
    edited = edited_at(window, mode)
    return "hand" if edited is not None and edited > max(picks) else "auto"


def _autos(window: Path) -> dict[str, str]:
    """The window's record of automatic picks: each mode's time, or an older record's one time,
    M0's."""
    path = window / AUTO_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("modes")
    if isinstance(modes, dict):
        return {str(label): str(at) for label, at in modes.items()}
    at = data.get("picked_at")
    return {M0.label: at} if isinstance(at, str) else {}


def _edits(window: Path) -> dict[str, str]:
    """The window's record of changes by hand: each mode's time, or an older record's one time
    for every mode."""
    path = window / EDITS_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    modes = data.get("modes")
    if isinstance(modes, dict):
        return {str(label): str(at) for label, at in modes.items()}
    at = data.get("edited_at")
    return {EVERY_MODE: at} if isinstance(at, str) else {}
