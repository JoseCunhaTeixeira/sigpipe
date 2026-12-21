"""The float rule in objects and io: floats a computation gives are compared within a
named margin, never by ==: points and positions within POSITION_MARGIN_M, a grid's cells within
PROPERTY_MARGIN_FRACTION, a file's sampling frequency within SAMPLING_FREQUENCY_MARGIN_FRACTION."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from layered_grounds import SOFT
from pydantic import ValidationError

from sigpipe.io.profile_folder import write_profile
from sigpipe.io.seismic_files import read_gero_passive
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.drawing import Outline
from sigpipe.objects.grounds.velocity_model import Elastic, VelocityGrid, VelocitySection
from sigpipe.objects.records.stream import Stream

ROUNDED = 0.1 + 0.2  # 0.30000000000000004: 0.3 to the sum's rounding


def _receivers(z_m: float = 0.0) -> tuple[Coordinate, ...]:
    return tuple(Coordinate(x_m=float(x), y_m=0.0, z_m=z_m) for x in range(1, 4))


def test_a_plane_is_flat_to_rounding_and_not_a_millimetre_off() -> None:
    PlanarAcquisition(source=Coordinate(x_m=0.0, y_m=0.0, z_m=ROUNDED), receivers=_receivers(0.3))
    with pytest.raises(ValidationError, match="all z coordinates"):
        PlanarAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=100.001), receivers=_receivers(100.0)
        )


def test_an_outline_does_not_pass_a_point_twice_in_a_row_to_rounding() -> None:
    material = Elastic(
        shear_velocity_m_per_s=200.0,
        compressional_velocity_m_per_s=400.0,
        density_kg_per_m3=1_800.0,
    )
    with pytest.raises(ValidationError, match="twice in a row"):
        Outline(
            name="lens",
            material=material,
            points_m=((0.0, 1.0), (ROUNDED, 1.0), (0.3, 1.0), (1.0, 2.0)),
        )


def test_sections_stand_one_a_position_positions_a_rounding_apart_one() -> None:
    there = SOFT.replace(position=SOFT.position.replace(x_m=0.3))
    rounded = SOFT.replace(position=SOFT.position.replace(x_m=ROUNDED))

    with pytest.raises(ValidationError, match="must have different positions"):
        VelocitySection(models=(there, rounded))


def test_a_grids_cells_a_float32_rounding_apart_are_one_layer() -> None:
    shear_velocities_m_per_s = np.array([[200.0, 200.0, 200.0 * (1 + 1e-7), 400.0]])
    grid = VelocityGrid(
        positions_m=np.array([0.0]),
        elevations_m=np.array([0.0, -1.0, -2.0, -3.0]),
        shear_velocities_m_per_s=shear_velocities_m_per_s,
        compressional_velocities_m_per_s=2.0 * shear_velocities_m_per_s,
        ground_elevations_m=np.zeros(1),
        floor_elevations_m=np.full(1, -3.0),
    )

    assert grid.column(0.0).shear_velocities_m_per_s.tolist() == pytest.approx([200.0, 400.0])


def test_a_files_sampling_frequency_is_the_one_given_to_its_rounding_only(tmp_path: Path) -> None:
    path = tmp_path / "passive.hdf5"
    with h5py.File(path, "w") as file:
        file.create_dataset("signal", data=np.ones((3, 20))).attrs["fs"] = np.float32(1_000.0 / 3)

    (stream,) = read_gero_passive([path], sampling_frequency_hz=1_000.0 / 3, acquisition=None)

    assert stream.sampling_frequency_hz == pytest.approx(1_000.0 / 3)
    with pytest.raises(ValueError, match="differs from the file's"):
        read_gero_passive([path], sampling_frequency_hz=1_000.0 / 3 * (1 + 5e-6), acquisition=None)


def test_records_share_their_receivers_to_rounding(tmp_path: Path) -> None:
    def shot(x_m: float, receivers: tuple[Coordinate, ...]) -> Stream:
        return Stream(
            amplitudes=np.zeros((3, 10)),
            times_s=np.arange(10) / 100.0,
            sampling_frequency_hz=100.0,
            acquisition=LinearAcquisition(
                source=Coordinate(x_m=x_m, y_m=0.0, z_m=0.0), receivers=receivers
            ),
        )

    rounded = tuple(receiver.replace(x_m=receiver.x_m + ROUNDED - 0.3) for receiver in _receivers())

    write_profile(
        tmp_path / "profile", {"1.mseed": shot(0.0, _receivers()), "2.mseed": shot(5.0, rounded)}
    )

    assert (tmp_path / "profile" / "2.mseed").is_file()
