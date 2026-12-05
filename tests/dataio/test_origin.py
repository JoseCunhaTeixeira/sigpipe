"""Who made a window's curves: an automatic picker, or a person in PAC; and whether a QC
process's checks of its M0 are of the curve it holds now."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sigpipe.base.dispersion_curve import Mode
from sigpipe.dataio.run.origin import (
    AUTO_FILE,
    EDITS_FILE,
    auto_at,
    checks_current,
    curve_origin,
    edited_at,
    mark_auto,
    mark_edited,
)

M0, M1 = Mode(wave="M", number=0), Mode(wave="M", number=1)


def test_a_higher_mode_picked_automatically_is_automatic_until_changed_by_hand(
    tmp_path: Path,
) -> None:
    mark_auto(tmp_path, (M0, M1))
    assert curve_origin(tmp_path, M1, None) == "auto"
    mark_edited(tmp_path, M1)
    assert curve_origin(tmp_path, M1, None) == "hand"
    assert curve_origin(tmp_path, M0, None) == "auto"


def test_a_higher_mode_without_an_automatic_pick_of_its_own_is_a_persons(tmp_path: Path) -> None:
    mark_auto(tmp_path)  # M0 alone
    # The automatic pick of M0 says nothing of M1.
    assert curve_origin(tmp_path, M1, datetime.now(UTC)) == "hand"


def test_marking_some_modes_keeps_the_others_times(tmp_path: Path) -> None:
    mark_auto(tmp_path, (M0, M1))
    first = auto_at(tmp_path, M1)
    mark_auto(tmp_path, (M0,))
    again = auto_at(tmp_path, M0)
    assert auto_at(tmp_path, M1) == first
    assert again is not None and first is not None and again >= first


def test_an_older_automatic_record_stands_for_m0_alone(tmp_path: Path) -> None:
    at = datetime.now(UTC) - timedelta(minutes=5)
    (tmp_path / AUTO_FILE).write_text(json.dumps({"picked_at": at.isoformat()}), encoding="utf-8")
    assert auto_at(tmp_path, M0) == at
    assert auto_at(tmp_path) == at
    assert auto_at(tmp_path, M1) is None


def test_a_mode_changed_by_hand_after_its_automatic_pick_is_the_persons(tmp_path: Path) -> None:
    picked = datetime.now(UTC) - timedelta(hours=1)

    assert curve_origin(tmp_path, M0, picked) == "auto"
    mark_edited(tmp_path, M1)
    # M1, with no automatic pick of its own, is a person's; M0, left as it was picked automatically,
    # stays its own.
    assert curve_origin(tmp_path, M1, picked) == "hand"
    assert curve_origin(tmp_path, M0, picked) == "auto"
    mark_edited(tmp_path, M0)
    assert curve_origin(tmp_path, M0, picked) == "hand"
    # Picked automatically again afterwards: the picker's again.
    assert curve_origin(tmp_path, M0, datetime.now(UTC) + timedelta(seconds=1)) == "auto"


def test_a_curve_no_picker_is_known_to_have_made_is_a_persons(tmp_path: Path) -> None:
    assert curve_origin(tmp_path, M0, None) == "hand"
    mark_auto(tmp_path)
    assert curve_origin(tmp_path, M0, None) == "auto"


def test_an_older_record_without_modes_stands_for_every_mode(tmp_path: Path) -> None:
    before = datetime.now(UTC) - timedelta(minutes=5)
    (tmp_path / EDITS_FILE).write_text(
        json.dumps({"edited_at": before.isoformat()}), encoding="utf-8"
    )

    mark_edited(tmp_path, M1)

    # M0's change by hand, from the older record, is kept beside M1's.
    assert edited_at(tmp_path, M0) == before
    edited = edited_at(tmp_path, M1)
    assert edited is not None and edited > before
    assert edited_at(tmp_path) == edited_at(tmp_path, M1)


def test_a_qc_processs_checks_hold_until_the_curve_changes_by_hand(tmp_path: Path) -> None:
    checked = datetime.now(UTC) - timedelta(seconds=1)

    assert checks_current(tmp_path, checked)
    assert not checks_current(tmp_path, None)
    mark_edited(tmp_path, M1)  # another mode: M0's checks stand
    assert checks_current(tmp_path, checked)
    mark_auto(tmp_path)  # M0 picked again in PAC, automatically: another curve
    assert not checks_current(tmp_path, checked)
    assert checks_current(tmp_path, datetime.now(UTC) + timedelta(seconds=1))
    mark_edited(tmp_path, M0)
    assert not checks_current(tmp_path, checked)
