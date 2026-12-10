"""The floats' rule (the spec's The objects, Floats): an object's field says its type. float32 for
the values sampled in time or on a grid (a record's amplitudes, an image's energies, a beam's
powers); float64 for everything else, their axes too, whatever an object is given or its file
holds."""

from pathlib import Path

import h5py
import numpy as np

from sigpipe.algorithms.dispersion.sections import pseudo_section
from sigpipe.algorithms.grounds.sections.petro import petro_grid
from sigpipe.algorithms.grounds.sections.velocity import velocity_grid
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, PlanarAcquisition
from sigpipe.objects.beams.beam import Beam
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve, DispersionImage
from sigpipe.objects.grounds.petro_model import PetroModel, PetroSection, SoilType
from sigpipe.objects.grounds.velocity_model import VelocityModel, VelocitySection
from sigpipe.objects.model import Array, Model
from sigpipe.objects.records.stream import Stream

SINGLE = np.float32


def _acquisition(xmid_m: float = 10.0) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x_m=xmid_m - 3.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=xmid_m - 1.5 + i, y_m=0.0, z_m=0.0) for i in range(4)),
    )


def _curve(xmid_m: float = 10.0) -> DispersionCurve:
    return DispersionCurve(
        frequencies_hz=np.array([10.0, 20.0, 30.3], dtype=SINGLE),
        velocities_m_per_s=np.array([300.1, 250.2, 200.3], dtype=SINGLE),
        velocity_stds_m_per_s=np.array([5.5, 4.4, 3.3], dtype=SINGLE),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=_acquisition(xmid_m),
        position=_acquisition(xmid_m).mid_position_m,
    )


def _image() -> DispersionImage:
    return DispersionImage(
        energies=np.ones((3, 4)),
        frequencies_hz=np.array([10.0, 20.0, 30.3], dtype=SINGLE),
        velocities_m_per_s=np.array([100.1, 200.2, 300.3, 400.4], dtype=SINGLE),
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=_acquisition(),
        position=_acquisition().mid_position_m,
    )


def test_a_curve_holds_float64_whatever_it_is_given() -> None:
    curve = _curve()
    for values in (curve.frequencies_hz, curve.velocities_m_per_s, curve.velocity_stds_m_per_s):
        assert values is not None and values.dtype == np.float64
    np.testing.assert_array_equal(
        curve.velocities_m_per_s, np.array([300.1, 250.2, 200.3], dtype=SINGLE)
    )


def test_an_image_holds_float32_energies_on_float64_axes() -> None:
    image = _image()
    assert image.energies.dtype == np.float32
    assert image.frequencies_hz.dtype == image.velocities_m_per_s.dtype == np.float64


def test_a_record_holds_float32_amplitudes_at_float64_times() -> None:
    stream = Stream(
        amplitudes=np.ones((4, 5)),
        times_s=np.arange(5, dtype=SINGLE) / 3,
        sampling_frequency_hz=3.0,
        acquisition=_acquisition(),
    )
    assert stream.amplitudes.dtype == np.float32 and stream.times_s.dtype == np.float64


def test_a_beam_holds_float32_powers_on_float64_axes() -> None:
    beam = Beam(
        powers=np.ones((2, 3)),
        x_positions_m=np.array([0.1, 0.2], dtype=SINGLE),
        y_positions_m=np.array([0.1, 0.2, 0.3], dtype=SINGLE),
        acquisition=PlanarAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=(
                Coordinate(x_m=3.0, y_m=4.0, z_m=0.0),
                Coordinate(x_m=0.0, y_m=5.0, z_m=0.0),
            ),
        ),
    )
    assert beam.powers.dtype == np.float32
    assert beam.x_positions_m.dtype == beam.y_positions_m.dtype == np.float64


def test_an_image_saved_with_float32_axes_loads_float64_axes(tmp_path: Path) -> None:
    path = tmp_path / "image.h5"
    _image().save(path)
    with h5py.File(path, "r+") as file:  # the axes as files saved before held them
        for name in ("frequencies_hz", "velocities_m_per_s"):
            values = file[name][()]  # pyright: ignore[reportIndexIssue]
            del file[name]
            file.create_dataset(name, data=np.asarray(values, dtype=SINGLE))
    loaded = DispersionImage.load(path)
    assert loaded.energies.dtype == np.float32
    assert loaded.frequencies_hz.dtype == loaded.velocities_m_per_s.dtype == np.float64
    np.testing.assert_array_equal(loaded.velocities_m_per_s, _image().velocities_m_per_s)


def test_grids_hold_float32_values_on_float64_axes() -> None:
    velocity_models = tuple(
        VelocityModel(
            thicknesses_m=np.array([2.0, 3.0]),
            shear_velocities_m_per_s=np.array([200.0, 400.0]),
            compressional_velocities_m_per_s=np.array([600.0, 1_200.0]),
            densities_kg_per_m3=np.array([1_800.0, 2_000.0]),
            shear_velocity_stds_m_per_s=np.array([20.0, 40.0]),
            position=Coordinate(x_m=x, y_m=0.0, z_m=100.0),
        )
        for x in (0.0, 4.4)
    )
    velocities_m_per_s = velocity_grid(VelocitySection(models=velocity_models))
    soils = petro_grid(
        PetroSection(
            models=tuple(
                PetroModel(
                    thicknesses_m=np.array([1.0, 2.0]),
                    soils=(SoilType.CLAY, SoilType.SAND),
                    coordination_numbers=np.array([10, 30]),
                    non_slipping_fractions=np.array([0.3, 0.3]),
                    water_table_depth_m=1.5,
                    position=Coordinate(x_m=x, y_m=0.0, z_m=10.0),
                )
                for x in (0.0, 4.4)
            )
        )
    )
    pseudo = pseudo_section([10.0, 14.4], [_curve(10.0), _curve(14.4)])
    values = [
        velocities_m_per_s.shear_velocities_m_per_s,
        velocities_m_per_s.shear_velocity_stds_m_per_s,
        velocities_m_per_s.compressional_velocities_m_per_s,
        velocities_m_per_s.densities_kg_per_m3,
        soils.coordination_numbers,
        pseudo.phase_velocities_by_frequency_m_per_s,
        pseudo.phase_velocities_by_wavelength_m_per_s,
    ]
    axes = [
        velocities_m_per_s.positions_m,
        velocities_m_per_s.elevations_m,
        velocities_m_per_s.ground_elevations_m,
        velocities_m_per_s.floor_elevations_m,
        soils.positions_m,
        soils.elevations_m,
        soils.water_table_elevations_m,
        pseudo.positions_m,
        pseudo.frequencies_hz,
        pseudo.wavelengths_m,
    ]
    assert {one.dtype for one in values if one is not None} == {np.dtype(np.float32)}
    assert {one.dtype for one in axes} == {np.dtype(np.float64)}


def test_acquisitions_and_columns_hold_float64() -> None:
    column = VelocityModel(
        thicknesses_m=np.array([2.0, 3.0], dtype=SINGLE),
        shear_velocities_m_per_s=np.array([200.0, 400.0]),
        compressional_velocities_m_per_s=np.array([600.0, 1_200.0]),
        densities_kg_per_m3=np.array([1_800.0, 2_000.0]),
        position=Coordinate(x_m=0.0, y_m=0.0, z_m=100.0),
    )
    floats = [
        _acquisition().offsets_m,
        column.thicknesses_m,
        column.sample_shear_velocities(np.array([99.0, 97.5], dtype=SINGLE)),
    ]
    assert {values.dtype for values in floats} == {np.dtype(np.float64)}


class _Held(Model):
    values: Array


def test_any_array_field_holds_floats_as_float64_and_the_rest_as_given() -> None:
    assert _Held(values=np.arange(3, dtype=SINGLE)).values.dtype == np.float64
    assert _Held(values=np.array([1, 2])).values.dtype.kind == "i"
    assert _Held(values=np.array([True, False])).values.dtype == np.bool_
    assert _Held(values=np.array(["clay", "sand"])).values.dtype.kind == "U"
