"""A profile: its records, each named by its file, and its receivers; its sampling
frequency, Nyquist frequency, receiver spacing and modes read from them."""

import pytest
from pydantic import ValidationError

from sigpipe.objects.acquisition.profile import Profile, ProfileKind, Record
from sigpipe.objects.coordinate import Coordinate


def _record(name: str, **changes: object) -> Record:
    values: dict[str, object] = {
        "name": name,
        "trace_count": 4,
        "sampling_frequency_hz": 500.0,
        "duration_s": 1.998,
        "source": Coordinate(x_m=-1.5, y_m=0.0, z_m=0.0),
        "trigger_time_s": None,
    }
    return Record.model_validate(values | changes)


def profile() -> Profile:
    """An active profile of two records at 500 Hz and four receivers 1.5 m apart."""
    return Profile(
        name="profile",
        kind=ProfileKind.ACTIVE,
        records=(_record("1.dat"), _record("2.dat", source=Coordinate(x_m=6.0, y_m=0.0, z_m=0.0))),
        receivers=tuple(Coordinate(x_m=x, y_m=0.0, z_m=0.0) for x in (0.0, 1.5, 3.0, 4.5)),
        trace_indices=(0, 1, 2, 3),
    )


def test_a_profile_says_its_rate_nyquist_and_spacing() -> None:
    active = profile()
    assert active.receiver_spacing_m == 1.5
    assert (active.sampling_frequency_hz, active.nyquist_frequency_hz) == (500.0, 250.0)


def test_a_profile_finds_a_record_by_its_files_name() -> None:
    active = profile()

    assert active.record("2.dat").source == Coordinate(x_m=6.0, y_m=0.0, z_m=0.0)
    with pytest.raises(
        ValueError,
        match=r"Profile 'profile' has no record '3\.dat'\. Its records are 1\.dat, 2\.dat\.",
    ):
        active.record("3.dat")


@pytest.mark.parametrize("field", ["source", "trigger_time_s"])
def test_a_record_says_its_shot_and_its_trigger(field: str) -> None:
    values = _record("1.dat").model_dump()
    del values[field]
    with pytest.raises(ValidationError, match=field):
        Record.model_validate(values)
    assert getattr(_record("1.dat", **{field: None}), field) is None


def _three_receivers(trace_indices: tuple[int, ...]) -> Profile:
    return Profile(
        name="profile",
        kind=ProfileKind.ACTIVE,
        records=(_record("1.dat"),),
        receivers=tuple(Coordinate(x_m=x, y_m=0.0, z_m=0.0) for x in (0.0, 1.5, 3.0)),
        trace_indices=trace_indices,
    )


@pytest.mark.parametrize("trace_indices", [(0, 0, 1), (0, 1), (0, 1, 3), (0, 1, 2, 2)])
def test_trace_indices_are_a_permutation_of_the_traces(trace_indices: tuple[int, ...]) -> None:
    with pytest.raises(
        ValidationError, match=r"trace_indices must hold each trace from 0 to 2 once"
    ):
        _three_receivers(trace_indices)


def test_a_receiver_may_have_any_trace() -> None:
    # Receiver i is trace trace_indices[i] of every record, whatever the order of the traces.
    assert _three_receivers((2, 0, 1)).trace_indices == (2, 0, 1)
