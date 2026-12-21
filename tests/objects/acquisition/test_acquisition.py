"""An acquisition: its sources and receivers, of a kind (any, planar or linear) that says how
its offsets and middle are measured, and that its JSON keeps."""

import json

import numpy as np
import pytest

from sigpipe.objects.acquisition.acquisition import (
    Acquisition,
    AnyAcquisition,
    LinearAcquisition,
    PlanarAcquisition,
)
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.model import Model


def test_base_offsets_and_mid_position_not_implemented() -> None:
    acquisition = Acquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),),
    )
    with pytest.raises(NotImplementedError):
        _ = acquisition.offsets_m
    with pytest.raises(NotImplementedError):
        _ = acquisition.mid_position_m


def test_planar_offsets_are_straight_chords() -> None:
    acquisition = PlanarAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=3.0, y_m=4.0, z_m=0.0), Coordinate(x_m=0.0, y_m=5.0, z_m=0.0)),
    )
    np.testing.assert_allclose(acquisition.offsets_m, [5.0, 5.0])


def test_planar_mid_position_is_centroid() -> None:
    acquisition = PlanarAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=2.0, y_m=0.0, z_m=0.0),),
    )
    mid_m = acquisition.mid_position_m
    assert mid_m.x_m == pytest.approx(1.0)


def test_planar_requires_equal_z() -> None:
    with pytest.raises(ValueError, match="z coordinates"):
        PlanarAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=1.0),),
        )


def test_linear_offsets_follow_flat_profile() -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0), Coordinate(x_m=2.0, y_m=0.0, z_m=0.0)),
    )
    np.testing.assert_allclose(acquisition.offsets_m, [1.0, 2.0])


def test_linear_offsets_follow_topographic_profile() -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=3.0, y_m=0.0, z_m=4.0),),
    )
    np.testing.assert_allclose(acquisition.offsets_m, [5.0])


def test_linear_requires_equal_y() -> None:
    with pytest.raises(ValueError, match="y coordinates"):
        LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=(Coordinate(x_m=1.0, y_m=1.0, z_m=0.0),),
        )


def test_linear_mid_position_single_receiver() -> None:
    receiver = Coordinate(x_m=1.0, y_m=0.0, z_m=0.0)
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=(receiver,)
    )
    assert acquisition.mid_position_m == receiver


def test_linear_mid_position_splits_its_receivers_in_half() -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=-1.0, y_m=0.0, z_m=0.0),
        receivers=(
            Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            Coordinate(x_m=10.0, y_m=0.0, z_m=0.0),
        ),
    )
    mid_m = acquisition.mid_position_m
    assert mid_m.x_m == pytest.approx(5.0)
    assert mid_m.z_m == pytest.approx(0.0)


def test_a_profiles_middle_is_free_of_float_noise() -> None:
    # 0.4 + (0.8 - 0.4) / 2 is 0.6000000000000001 in floats: its place read, written and sent
    # as 0.6, as the receivers' positions are.
    receivers = (Coordinate(x_m=0.4, y_m=0.0, z_m=0.0), Coordinate(x_m=0.8, y_m=0.0, z_m=0.0))
    acquisition = LinearAcquisition(source=receivers[0], receivers=receivers)

    assert repr(acquisition.xmid_m) == "0.6"


def test_xmid_matches_mid_position_x() -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), Coordinate(x_m=4.0, y_m=0.0, z_m=0.0)),
    )
    assert acquisition.xmid_m == pytest.approx(acquisition.mid_position_m.x_m)


def test_equality_compares_source_and_receivers() -> None:
    a = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),),
    )
    b = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),),
    )
    c = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=2.0, y_m=0.0, z_m=0.0),),
    )
    assert a == b
    assert a != c
    assert a != "not an acquisition"


class Holding(Model):
    acquisition: AnyAcquisition


PROFILE = LinearAcquisition(
    source=Coordinate(x_m=-2.0, y_m=0.0, z_m=0.0),
    receivers=(Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), Coordinate(x_m=1.0, y_m=0.0, z_m=0.5)),
)
PLANE = PlanarAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=(Coordinate(x_m=1.0, y_m=2.0, z_m=0.0),),
)
ANY = Acquisition(source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), receivers=PROFILE.receivers)


@pytest.mark.parametrize("acquisition", [PROFILE, PLANE, ANY])
def test_an_acquisition_is_read_back_of_its_class(acquisition: Acquisition) -> None:
    text = Holding(acquisition=acquisition).model_dump_json()

    read = Holding.model_validate_json(text)

    assert type(read.acquisition) is type(acquisition)
    assert read.model_dump_json() == text


def test_a_window_from_before_reads_its_acquisitions_as_linear() -> None:
    """A window.json written before an acquisition named its kind."""
    acquisition = {
        "source": {"x_m": -1.0, "y_m": 0.0, "z_m": 0.0},
        "receivers": [{"x_m": 1.0, "y_m": 0.0, "z_m": 0.0}, {"x_m": 2.0, "y_m": 0.0, "z_m": 0.0}],
    }
    text = json.dumps(
        {
            "xmid_m": 1.5,
            "records": ["a.segy"],
            "receiver_indices": [0, 1],
            "acquisitions": [acquisition],
        }
    )

    window = Window.model_validate_json(text)

    assert type(window.acquisitions[0]) is LinearAcquisition
    assert json.loads(window.model_dump_json())["acquisitions"][0]["kind"] == "linear"


def _points(*xs_m: float) -> tuple[Coordinate, ...]:
    return tuple(Coordinate(x_m=x_m, y_m=0.0, z_m=0.0) for x_m in xs_m)


def test_an_acquisition_equals_one_of_its_own_kind_on_the_same_points_only() -> None:
    source, receivers = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), _points(1.0, 2.0)
    linear = LinearAcquisition(source=source, receivers=receivers)

    assert linear == LinearAcquisition(source=source, receivers=receivers)
    assert hash(linear) == hash(LinearAcquisition(source=source, receivers=receivers))
    assert linear != PlanarAcquisition(source=source, receivers=receivers)
    assert linear != Acquisition(source=source, receivers=receivers)


def test_a_profiles_middle_is_its_receivers_whatever_the_order_they_are_given_in() -> None:
    """Receivers by offset, as read_streams(by_offset=True) gives a shot inside the profile."""
    source = Coordinate(x_m=2.5, y_m=0.0, z_m=0.0)
    by_x = LinearAcquisition(source=source, receivers=_points(0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    by_offset = LinearAcquisition(source=source, receivers=_points(3.0, 2.0, 1.0, 4.0, 0.0, 5.0))

    assert by_offset.xmid_m == pytest.approx(by_x.xmid_m)
    assert by_offset.xmid_m == pytest.approx(2.5)
