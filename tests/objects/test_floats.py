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


def _acquisition(xmid: float = 10.0) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x=xmid - 3.0, y=0.0, z=0.0),
        receivers=tuple(Coordinate(x=xmid - 1.5 + i, y=0.0, z=0.0) for i in range(4)),
    )


def _curve(xmid: float = 10.0) -> DispersionCurve:
    return DispersionCurve(
        frequencies=np.array([10.0, 20.0, 30.3], dtype=SINGLE),
        velocities=np.array([300.1, 250.2, 200.3], dtype=SINGLE),
        velocity_stds=np.array([5.5, 4.4, 3.3], dtype=SINGLE),
        wave_type="rayleigh",
        velocity_type="phase",
        mode=0,
        acquisition=_acquisition(xmid),
    )


def _image() -> DispersionImage:
    return DispersionImage(
        energies=np.ones((3, 4)),
        frequencies=np.array([10.0, 20.0, 30.3], dtype=SINGLE),
        velocities=np.array([100.1, 200.2, 300.3, 400.4], dtype=SINGLE),
        wave_type="rayleigh",
        velocity_type="phase",
        acquisition=_acquisition(),
    )


def test_a_curve_holds_float64_whatever_it_is_given() -> None:
    curve = _curve()
    for values in (curve.frequencies, curve.velocities, curve.velocity_stds):
        assert values is not None and values.dtype == np.float64
    np.testing.assert_array_equal(curve.velocities, np.array([300.1, 250.2, 200.3], dtype=SINGLE))


def test_an_image_holds_float32_energies_on_float64_axes() -> None:
    image = _image()
    assert image.energies.dtype == np.float32
    assert image.frequencies.dtype == image.velocities.dtype == np.float64


def test_a_record_holds_float32_amplitudes_at_float64_times() -> None:
    stream = Stream(
        amplitudes=np.ones((4, 5)),
        times=np.arange(5, dtype=SINGLE) / 3,
        sampling_frequency=3.0,
        acquisition=_acquisition(),
    )
    assert stream.amplitudes.dtype == np.float32 and stream.times.dtype == np.float64


def test_a_beam_holds_float32_powers_on_float64_axes() -> None:
    beam = Beam(
        powers=np.ones((2, 3)),
        x_positions=np.array([0.1, 0.2], dtype=SINGLE),
        y_positions=np.array([0.1, 0.2, 0.3], dtype=SINGLE),
        acquisition=PlanarAcquisition(
            source=Coordinate(x=0.0, y=0.0, z=0.0),
            receivers=(Coordinate(x=3.0, y=4.0, z=0.0), Coordinate(x=0.0, y=5.0, z=0.0)),
        ),
    )
    assert beam.powers.dtype == np.float32
    assert beam.x_positions.dtype == beam.y_positions.dtype == np.float64


def test_an_image_saved_with_float32_axes_loads_float64_axes(tmp_path: Path) -> None:
    path = tmp_path / "image.h5"
    _image().save(path)
    with h5py.File(path, "r+") as file:  # the axes as files saved before held them
        for name in ("frequencies", "velocities"):
            values = file[name][()]  # pyright: ignore[reportIndexIssue]
            del file[name]
            file.create_dataset(name, data=np.asarray(values, dtype=SINGLE))
    loaded = DispersionImage.load(path)
    assert loaded.energies.dtype == np.float32
    assert loaded.frequencies.dtype == loaded.velocities.dtype == np.float64
    np.testing.assert_array_equal(loaded.velocities, _image().velocities)


def test_grids_hold_float32_values_on_float64_axes() -> None:
    velocity_models = tuple(
        VelocityModel(
            thicknesses=np.array([2.0, 3.0]),
            shear_velocities=np.array([200.0, 400.0]),
            compressional_velocities=np.array([600.0, 1_200.0]),
            densities=np.array([1_800.0, 2_000.0]),
            shear_velocity_stds=np.array([20.0, 40.0]),
            position=Coordinate(x=x, y=0.0, z=100.0),
        )
        for x in (0.0, 4.4)
    )
    velocities = velocity_grid(VelocitySection(models=velocity_models))
    soils = petro_grid(
        PetroSection(
            models=tuple(
                PetroModel(
                    thicknesses=np.array([1.0, 2.0]),
                    soils=(SoilType.CLAY, SoilType.SAND),
                    coordination_numbers=np.array([10, 30]),
                    non_slipping_fractions=np.array([0.3, 0.3]),
                    water_table_depth=1.5,
                    position=Coordinate(x=x, y=0.0, z=10.0),
                )
                for x in (0.0, 4.4)
            )
        )
    )
    pseudo = pseudo_section([10.0, 14.4], [_curve(10.0), _curve(14.4)])
    values = [
        velocities.shear_velocities,
        velocities.shear_velocity_stds,
        velocities.compressional_velocities,
        velocities.densities,
        soils.coordination_numbers,
        pseudo.phase_velocities_by_frequency,
        pseudo.phase_velocities_by_wavelength,
    ]
    axes = [
        velocities.positions,
        velocities.elevations,
        velocities.ground_elevations,
        velocities.floor_elevations,
        soils.positions,
        soils.elevations,
        soils.water_table_elevations,
        pseudo.positions,
        pseudo.frequencies,
        pseudo.wavelengths,
    ]
    assert {one.dtype for one in values if one is not None} == {np.dtype(np.float32)}
    assert {one.dtype for one in axes} == {np.dtype(np.float64)}


def test_acquisitions_and_columns_hold_float64() -> None:
    column = VelocityModel(
        thicknesses=np.array([2.0, 3.0], dtype=SINGLE),
        shear_velocities=np.array([200.0, 400.0]),
        compressional_velocities=np.array([600.0, 1_200.0]),
        densities=np.array([1_800.0, 2_000.0]),
        position=Coordinate(x=0.0, y=0.0, z=100.0),
    )
    floats = [
        _acquisition().offsets,
        column.thicknesses,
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
