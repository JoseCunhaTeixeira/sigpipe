"""A dispersion image: the energies by frequency and velocity of one wave (Rayleigh or Love), by
phase or group velocity, as it says, under its acquisition, saved as HDF5. A dispersion curve: the
velocities of one mode (a number, named with its wave: rayleigh_0) of one wave at its frequencies,
phase or group velocities as it says, their spread when known, under its acquisition; a window's
curves, a mode each, of one wave and one velocity type (DispersionCurves), saved as their JSON; a
mode's energy integrals at its frequencies (EnergyIntegrals), which give its group velocities; a
mode's curves along a profile (DispersionSection)."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from pydantic import ValidationError

from sigpipe.io.seismic_files import dataset
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import (
    DispersionCurve,
    DispersionCurves,
    DispersionImage,
    EnergyIntegrals,
    VelocityType,
    WaveType,
    mode_name,
)
from sigpipe.objects.dispersion.sections import DispersionSection


def _acquisition(xmid_m: float) -> LinearAcquisition:
    return LinearAcquisition(
        source=Coordinate(x_m=xmid_m - 3.0, y_m=0.0, z_m=0.0),
        receivers=tuple(Coordinate(x_m=xmid_m - 1.5 + i, y_m=0.0, z_m=0.0) for i in range(4)),
    )


def _curve(
    mode: int = 0,
    xmid_m: float = 10.0,
    velocity_m_per_s: float = 300.0,
    stds: bool = False,
    velocity_type: VelocityType = "phase",
    wave_type: WaveType = "rayleigh",
) -> DispersionCurve:
    return DispersionCurve(
        frequencies_hz=np.array([10.0, 20.0, 30.0]),
        velocities_m_per_s=np.full(3, velocity_m_per_s),
        velocity_stds_m_per_s=np.full(3, 5.0) if stds else None,
        wave_type=wave_type,
        velocity_type=velocity_type,
        mode=mode,
        acquisition=_acquisition(xmid_m),
        position=_acquisition(xmid_m).mid_position_m,
    )


def _image(
    wave_type: WaveType = "rayleigh", velocity_type: VelocityType = "phase"
) -> DispersionImage:
    return DispersionImage(
        energies=np.arange(24.0).reshape(4, 6) / 24,
        frequencies_hz=np.linspace(5.0, 50.0, 4),
        velocities_m_per_s=np.linspace(100.0, 600.0, 6),
        wave_type=wave_type,
        velocity_type=velocity_type,
        acquisition=_acquisition(10.0),
        position=_acquisition(10.0).mid_position_m,
    )


def test_an_image_file_is_its_hdf5(tmp_path: Path) -> None:
    image = _image()

    image.save(tmp_path / "DispersionImage_0000.hdf5")

    loaded = DispersionImage.load(tmp_path / "DispersionImage_0000.hdf5")
    assert loaded.model_dump_json() == image.model_dump_json()
    assert type(loaded.acquisition) is LinearAcquisition
    with h5py.File(tmp_path / "DispersionImage_0000.hdf5", "r") as file:
        assert sorted(file) == ["energies", "frequencies_hz", "velocities_m_per_s"]
        assert dataset(file, "energies").dtype == np.float32
        assert (
            dataset(file, "frequencies_hz").dtype
            == dataset(file, "velocities_m_per_s").dtype
            == np.float64
        )


def test_an_images_energies_are_by_frequency_and_velocity() -> None:
    image = _image()

    with pytest.raises(ValidationError, match="energies"):
        image.replace(energies=image.energies.T)


def test_an_image_file_from_before_does_not_read(tmp_path: Path) -> None:
    path = tmp_path / "DispersionImage_0000.hdf5"
    with h5py.File(path, "w") as file:
        file.create_dataset("fv_map", data=np.zeros((4, 6), dtype=np.float32))
        file.create_dataset("fs", data=np.linspace(5.0, 50.0, 4, dtype=np.float32))
        file.create_dataset("vs", data=np.linspace(100.0, 600.0, 6, dtype=np.float32))
        file.create_dataset("type", data="phase")
        file.create_dataset("source", data=(7.0, 0.0, 0.0))
        file.create_dataset("receivers", data=[(8.5 + i, 0.0, 0.0) for i in range(4)])
        file.create_dataset("acquisition_kind", data="linear")

    with pytest.raises(ValidationError):
        DispersionImage.load(path)


def test_an_image_and_a_curve_say_their_wave_type_and_velocity_type(tmp_path: Path) -> None:
    for made in (_image(), _curve()):
        for kind in ("wave_type", "velocity_type"):
            values = made.model_dump()
            del values[kind]
            with pytest.raises(ValidationError, match=kind):
                type(made).model_validate(values)

    _image("love", "group").save(tmp_path / "DispersionImage_0000.hdf5")
    DispersionCurves(curves=(_curve(wave_type="love", velocity_type="group"),)).save(
        tmp_path / "DispersionCurves_0000.json"
    )

    image = DispersionImage.load(tmp_path / "DispersionImage_0000.hdf5")
    (curve,) = DispersionCurves.load(tmp_path / "DispersionCurves_0000.json").curves
    assert (image.wave_type, image.velocity_type) == ("love", "group")
    assert (curve.wave_type, curve.velocity_type) == ("love", "group")


def test_a_wave_sigpipe_does_not_model_is_refused() -> None:
    for wave in ("lamb", "R"):
        with pytest.raises(ValidationError, match="'rayleigh' or 'love'"):
            _curve(wave_type=wave)  # pyright: ignore[reportArgumentType]
        with pytest.raises(ValidationError, match="'rayleigh' or 'love'"):
            _image(wave_type=wave)  # pyright: ignore[reportArgumentType]


def test_a_mode_is_a_number_named_with_its_wave() -> None:
    assert (mode_name("rayleigh", 0), mode_name("love", 2)) == ("rayleigh_0", "love_2")
    assert _curve(mode=2).mode == 2
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        _curve(mode=-1)


def test_a_windows_curves_file_is_their_json(tmp_path: Path) -> None:
    curves = DispersionCurves(curves=(_curve(1, velocity_m_per_s=450.0), _curve(0, stds=True)))

    curves.save(tmp_path / "DispersionCurves_0000.json")

    loaded = DispersionCurves.load(tmp_path / "DispersionCurves_0000.json")
    assert [curve.mode for curve in loaded.curves] == [0, 1]
    assert loaded.model_dump_json() == curves.model_dump_json()
    mode_0 = loaded.curves[0]
    assert type(mode_0.acquisition) is LinearAcquisition
    assert mode_0.frequencies_hz.dtype == np.float64
    assert (
        mode_0.velocity_stds_m_per_s is not None
        and mode_0.velocity_stds_m_per_s.dtype == np.float64
    )


def test_a_curve_says_whether_its_velocities_are_phase_or_group(tmp_path: Path) -> None:
    curves = DispersionCurves(curves=(_curve(velocity_type="group"),))

    curves.save(tmp_path / "DispersionCurves_0000.json")

    (curve,) = DispersionCurves.load(tmp_path / "DispersionCurves_0000.json").curves
    assert curve.velocity_type == "group"
    with pytest.raises(ValidationError, match="velocity_type"):
        _curve(velocity_type="energy")  # pyright: ignore[reportArgumentType]


def test_a_windows_curves_are_of_one_wave_and_one_velocity_type() -> None:
    with pytest.raises(ValidationError, match="rayleigh and love"):
        DispersionCurves(curves=(_curve(0), _curve(1, wave_type="love")))
    with pytest.raises(ValidationError, match="phase and group"):
        DispersionCurves(curves=(_curve(0), _curve(1, velocity_type="group")))
    with pytest.raises(ValidationError, match="rayleigh_1"):
        DispersionCurves(curves=(_curve(1), _curve(1, velocity_m_per_s=310.0)))
    with pytest.raises(ValidationError):
        DispersionCurves(curves=())


def test_a_curves_spread_is_as_long_as_its_frequencies() -> None:
    with pytest.raises(ValidationError, match="velocity_stds_m_per_s"):
        DispersionCurve(
            frequencies_hz=np.array([10.0, 20.0, 30.0]),
            velocities_m_per_s=np.array([300.0, 250.0, 200.0]),
            velocity_stds_m_per_s=np.array([5.0, 5.0]),
            wave_type="rayleigh",
            velocity_type="phase",
            mode=0,
            acquisition=_acquisition(10.0),
            position=_acquisition(10.0).mid_position_m,
        )


def test_a_section_is_of_one_wave_one_velocity_type_and_one_mode() -> None:
    section = DispersionSection(
        curves=(
            _curve(xmid_m=10.0, velocity_m_per_s=300.0),
            _curve(xmid_m=5.0, velocity_m_per_s=200.0),
        )
    )

    assert section.positions_m.tolist() == [5.0, 10.0]
    assert (section.wave_type, section.velocity_type, section.mode) == ("rayleigh", "phase", 0)
    with pytest.raises(ValidationError, match="rayleigh_0 and rayleigh_1"):
        DispersionSection(curves=(_curve(0), _curve(1, xmid_m=5.0)))
    with pytest.raises(ValidationError, match="rayleigh and love"):
        DispersionSection(curves=(_curve(), _curve(xmid_m=5.0, wave_type="love")))
    with pytest.raises(ValidationError, match="phase and group"):
        DispersionSection(curves=(_curve(), _curve(xmid_m=5.0, velocity_type="group")))


def test_a_modes_energy_integrals_are_one_a_frequency_and_give_its_group_velocities() -> None:
    frequencies_hz = np.array([10.0, 20.0])
    phase_velocities_m_per_s = np.array([200.0, 190.0])
    columns = {
        "kinetic_energies_kg_per_m2": np.array([2.0, 1.0]),
        "horizontal_strain_energies_n_per_m": np.array([7.0e4, 3.0e4]),
        "mixed_strain_energies_n_per_m2": np.array([-1.0e4, -2.0e3]),
        "vertical_strain_energies_n_per_m3": np.array([5.0e3, 1.0e4]),
    }
    integrals = EnergyIntegrals(
        frequencies_hz=frequencies_hz,
        wave_type="rayleigh",
        mode=0,
        phase_velocities_m_per_s=phase_velocities_m_per_s,
        **columns,
    )
    wavenumbers_rad_per_m = 2 * np.pi * frequencies_hz / phase_velocities_m_per_s
    np.testing.assert_allclose(integrals.wavenumbers_rad_per_m, wavenumbers_rad_per_m, rtol=1e-15)
    np.testing.assert_allclose(
        integrals.group_velocities_m_per_s,
        (
            columns["horizontal_strain_energies_n_per_m"]
            + columns["mixed_strain_energies_n_per_m2"] / (2 * wavenumbers_rad_per_m)
        )
        / (phase_velocities_m_per_s * columns["kinetic_energies_kg_per_m2"]),
        rtol=1e-15,
    )
    for name in ("phase_velocities_m_per_s", *columns):
        with pytest.raises(ValidationError, match=f"{name} has 1 values for 2 frequencies"):
            EnergyIntegrals.model_validate(integrals.model_dump() | {name: np.array([1.0])})


def test_a_curves_wavelengths_are_its_velocities_over_its_frequencies() -> None:
    curve = _curve(velocity_m_per_s=300.0)

    np.testing.assert_allclose(curve.wavelengths_m, [30.0, 15.0, 10.0])
    # A fact of the curve, not of a setting: it follows the curve's points.
    np.testing.assert_allclose(
        curve.replace(velocities_m_per_s=np.array([200.0, 300.0, 600.0])).wavelengths_m,
        [20.0, 15.0, 20.0],
    )


def test_a_curves_bands_are_the_extent_of_its_frequencies_and_of_its_wavelengths() -> None:
    curve = _curve(velocity_m_per_s=300.0).replace(
        velocities_m_per_s=np.array([200.0, 300.0, 600.0])
    )

    assert curve.frequency_band_hz == (10.0, 30.0)
    # Its wavelengths 20, 15 and 20 m: the band is their extent, not its ends'.
    assert curve.wavelength_band_m == (15.0, 20.0)


def test_a_section_refuses_a_curve_whose_position_is_not_known() -> None:
    with pytest.raises(ValidationError, match="position"):
        DispersionSection(curves=(_curve(), _curve(xmid_m=5.0).replace(position=None)))


def test_an_image_or_a_curve_whose_receivers_are_not_known_is_saved_without_them(
    tmp_path: Path,
) -> None:
    image = _image().replace(acquisition=None, position=None)
    curve = _curve().replace(acquisition=None)

    image.save(tmp_path / "image.hdf5")
    DispersionCurves(curves=(curve,)).save(tmp_path / "curves.json")

    assert DispersionImage.load(tmp_path / "image.hdf5") == image
    assert DispersionCurves.load(tmp_path / "curves.json").curves == (curve,)
