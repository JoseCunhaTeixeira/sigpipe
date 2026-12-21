"""A profile's windows: the windowing that builds them, a window naming its records, with an
acquisition a record, written as JSON by Model, and what a run leaves out."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.acquisition.window import Exclusions, Window, Windowing
from sigpipe.objects.coordinate import Coordinate

RECEIVERS = tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=0.0) for x in range(6))


def _acquisition(source: float) -> LinearAcquisition:
    return LinearAcquisition(source=Coordinate(x_m=source, y_m=0.0, z_m=0.0), receivers=RECEIVERS)


def _window(**changes: object) -> Window:
    values: dict[str, object] = {
        "xmid_m": 2.5,
        "records": ("a.dat", "b.dat"),
        "receiver_indices": tuple(range(6)),
        "acquisitions": (_acquisition(-3.0), _acquisition(6.5)),
    }
    return Window.model_validate(values | changes)


def test_a_window_saved_is_read_back_as_it_was(tmp_path: Path) -> None:
    window = _window(
        receiver_indices_by_record=((0, 2, 3, 5), (0, 1, 2, 3, 4, 5)),
        min_distance_m=1.0,
        max_distance_m=12.0,
    )
    window.save(tmp_path / "window.json")
    assert Window.load(tmp_path / "window.json") == window
    saved = json.loads((tmp_path / "window.json").read_text(encoding="utf-8"))
    assert saved["records"] == ["a.dat", "b.dat"]
    assert "/" not in json.dumps(saved)


def test_a_window_refuses_acquisitions_or_receivers_not_one_a_record() -> None:
    with pytest.raises(ValidationError, match="Got 2 records and 1 acquisitions"):
        _window(acquisitions=(_acquisition(-3.0),))
    with pytest.raises(ValidationError, match="Got 2 records and 3 tuples"):
        _window(receiver_indices_by_record=((0, 1, 2),) * 3)


def test_a_window_and_exclusions_refuse_an_unknown_key() -> None:
    old = _window().model_dump(mode="json") | {"selected_files": ["/data/profile/a.dat"]}
    with pytest.raises(ValidationError, match="selected_files"):
        Window.model_validate(old)
    with pytest.raises(ValidationError, match="files"):
        Exclusions.model_validate({"records": ["a.dat"], "files": []})


@pytest.mark.parametrize(
    "overrides",
    [
        {"receiver_count": 2},
        {"receiver_step": 0},
        {"min_distance_m": -1.0},
        {"max_distance_m": 0.0},
        {"min_distance_m": 5.0, "max_distance_m": 5.0},
    ],
)
def test_windowing_refuses_a_max_distance_not_past_its_min_distance(
    overrides: dict[str, float],
) -> None:
    valid = {
        "receiver_count": 24,
        "receiver_step": 12,
        "min_distance_m": 1.0,
        "max_distance_m": 10.0,
    }
    Windowing.model_validate(valid)
    with pytest.raises(ValidationError):
        Windowing.model_validate(valid | overrides)


def test_the_nearest_offset_is_from_the_nearest_shot_to_the_nearest_receiver() -> None:
    # 3 m before the first receiver, 1.5 m past the last.
    assert _window().nearest_offset_m == 1.5
    assert _window(records=(), acquisitions=()).nearest_offset_m is None


def test_a_windows_nearest_offset_is_measured_along_the_ground_as_its_offsets() -> None:
    # A cliff between the shot and the first receiver: straight across, the second receiver is
    # nearer; along the ground, the first.
    receivers = (Coordinate(x_m=1.0, y_m=0.0, z_m=10.0), Coordinate(x_m=2.0, y_m=0.0, z_m=0.0))
    shot = LinearAcquisition(source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=receivers)
    window = _window(receiver_indices=(0, 1), records=("a.dat",), acquisitions=(shot,), xmid_m=1.5)

    assert window.nearest_offset_m == pytest.approx(float(shot.offsets_m.min()))
    assert window.nearest_offset_m == pytest.approx(101**0.5)
