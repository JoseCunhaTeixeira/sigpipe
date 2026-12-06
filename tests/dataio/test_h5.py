"""An acquisition in the HDF5 files of streams and beams: named by its class
(`acquisition_kind`), read back of that class (`acquisition_from_kind`)."""

import pytest

from sigpipe.dataio._h5 import acquisition_from_kind, acquisition_kind
from sigpipe.objects.acquisition import Acquisition, LinearAcquisition, PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate


@pytest.mark.parametrize(
    ("cls", "kind"),
    [
        (Acquisition, "Acquisition"),
        (PlanarAcquisition, "PlanarAcquisition"),
        (LinearAcquisition, "LinearAcquisition"),
    ],
)
def test_acquisition_kind_roundtrip(cls: type[Acquisition], kind: str) -> None:
    source = Coordinate(x=0.0, y=0.0, z=0.0)
    receivers = (Coordinate(x=1.0, y=0.0, z=0.0),)
    acquisition = cls(source=source, receivers=receivers)

    assert acquisition_kind(acquisition) == kind

    rebuilt = acquisition_from_kind(kind, source, receivers)
    assert type(rebuilt) is cls
    assert rebuilt == acquisition


def test_acquisition_from_kind_falls_back_to_base_for_unknown_kind() -> None:
    source = Coordinate(x=0.0, y=0.0, z=0.0)
    receivers = (Coordinate(x=1.0, y=0.0, z=0.0),)
    rebuilt = acquisition_from_kind("SomeFutureKind", source, receivers)
    assert type(rebuilt) is Acquisition
