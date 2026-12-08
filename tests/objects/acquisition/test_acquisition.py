"""An acquisition: its sources and receivers, of a kind (any, planar or linear) that says how
its offsets and middle are measured, and that its JSON keeps."""

import json

import numpy as np
import pytest

from sigpipe.objects.acquisition.acquisition import (
    UNKNOWN_ACQUISITION,
    Acquisition,
    AnyAcquisition,
    LinearAcquisition,
    PlanarAcquisition,
)
from sigpipe.objects.acquisition.window import Window
from sigpipe.objects.coordinate import UNKNOWN_COORDINATE, Coordinate
from sigpipe.objects.model import Model


def test_base_offsets_and_mid_position_not_implemented() -> None:
    acquisition = Acquisition(
        source=UNKNOWN_COORDINATE,
        receivers=(UNKNOWN_COORDINATE,),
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


def test_planar_requires_known_positions() -> None:
    with pytest.raises(ValueError, match="known positions"):
        PlanarAcquisition(
            source=UNKNOWN_COORDINATE,
            receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),),
        )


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


def test_linear_requires_known_positions() -> None:
    with pytest.raises(ValueError, match="known positions"):
        LinearAcquisition(
            source=UNKNOWN_COORDINATE,
            receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),),
        )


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


def test_linear_mid_position_splits_line_in_half() -> None:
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


def test_xmid_matches_mid_position_x() -> None:
    acquisition = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), Coordinate(x_m=4.0, y_m=0.0, z_m=0.0)),
    )
    assert acquisition.xmid_m == pytest.approx(acquisition.mid_position_m.x_m)


def test_is_unknown() -> None:
    known = LinearAcquisition(
        source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
        receivers=(Coordinate(x_m=1.0, y_m=0.0, z_m=0.0),),
    )
    assert not known.is_unknown

    unknown = Acquisition(source=UNKNOWN_COORDINATE, receivers=(UNKNOWN_COORDINATE,))
    assert unknown.is_unknown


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


LINE = LinearAcquisition(
    source=Coordinate(x_m=-2.0, y_m=0.0, z_m=0.0),
    receivers=(Coordinate(x_m=0.0, y_m=0.0, z_m=0.0), Coordinate(x_m=1.0, y_m=0.0, z_m=0.5)),
)
PLANE = PlanarAcquisition(
    source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
    receivers=(Coordinate(x_m=1.0, y_m=2.0, z_m=0.0),),
)


@pytest.mark.parametrize("acquisition", [LINE, PLANE, UNKNOWN_ACQUISITION])
def test_an_acquisition_is_read_back_of_its_class(acquisition: Acquisition) -> None:
    text = Holding(acquisition=acquisition).model_dump_json()

    read = Holding.model_validate_json(text)

    assert type(read.acquisition) is type(acquisition)
    assert read.model_dump_json() == text  # its positions, the unknown ones (NaN) too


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
