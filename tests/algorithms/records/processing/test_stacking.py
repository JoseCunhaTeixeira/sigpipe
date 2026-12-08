"""Stacks: the phase-weighted stack the same, whether it measures its streams' phases or is given
them; a stack of dispersion images of the velocity type they share, images of two velocity types
stacked by none."""

import numpy as np
import pytest

from sigpipe.algorithms.dispersion.stacking.entropy import stack_images_ridge_entropy
from sigpipe.algorithms.dispersion.stacking.linear import stack_images_linear
from sigpipe.algorithms.dispersion.stacking.root import stack_images_root
from sigpipe.algorithms.records.processing.stacking.phase_weighted import (
    instantaneous_phase,
    stack_phase_weighted,
    stack_phase_weighted_given,
)
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionImage, VelocityType, WaveType
from sigpipe.objects.records.stream import Stream

# The dispersion images' stacks, by name.
IMAGE_STACKS = {
    "linear": stack_images_linear,
    "root": stack_images_root,
    "ridge_entropy": stack_images_ridge_entropy,
}


def test_the_stack_given_its_phases_is_the_one_it_makes(stream: Stream) -> None:
    rng = np.random.default_rng(3)
    streams = [
        Stream(
            amplitudes=rng.standard_normal(stream.amplitudes.shape).astype(np.float32),
            times_s=stream.times_s,
            sampling_frequency_hz=stream.sampling_frequency_hz,
            acquisition=stream.acquisition,
        )
        for _ in range(7)
    ]

    made = stack_phase_weighted(streams, coherence_power=3)
    given = stack_phase_weighted_given(
        streams, [instantaneous_phase(one.amplitudes) for one in streams], coherence_power=3
    )

    np.testing.assert_array_equal(given.amplitudes, made.amplitudes)


def _image(
    velocity_type: VelocityType, seed: int, wave_type: WaveType = "rayleigh"
) -> DispersionImage:
    return DispersionImage(
        energies=np.random.default_rng(seed).random((4, 6)),
        frequencies_hz=np.linspace(5.0, 50.0, 4),
        velocities_m_per_s=np.linspace(100.0, 600.0, 6),
        wave_type=wave_type,
        velocity_type=velocity_type,
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),
            receivers=tuple(Coordinate(x_m=2.0 + i, y_m=0.0, z_m=0.0) for i in range(4)),
        ),
    )


@pytest.mark.parametrize("method", sorted(IMAGE_STACKS))
def test_a_stack_is_of_its_images_wave_and_velocity_type(method: str) -> None:
    stack = IMAGE_STACKS[method]

    stacked = stack([_image("group", seed, "love") for seed in range(3)])

    assert (stacked.wave_type, stacked.velocity_type) == ("love", "group")


@pytest.mark.parametrize("method", sorted(IMAGE_STACKS))
def test_images_of_phase_and_group_velocities_do_not_stack(method: str) -> None:
    stack = IMAGE_STACKS[method]

    with pytest.raises(ValueError, match="velocity type"):
        stack([_image("phase", 0), _image("group", 1)])


@pytest.mark.parametrize("method", sorted(IMAGE_STACKS))
def test_images_of_two_waves_are_not_stacked(method: str) -> None:
    stack = IMAGE_STACKS[method]

    with pytest.raises(ValueError, match="rayleigh and love"):
        stack([_image("phase", 0), _image("phase", 1, "love")])


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_the_instantaneous_phase_is_the_same_whatever_the_records_unit(
    stream: Stream, unit: float
) -> None:
    # Each row's analytic signal over its magnitude: records in metres per newton (near 1e-10)
    # weigh a stack as records in any unit; a dead row weighs nothing.
    amplitudes = stream.amplitudes.copy()
    amplitudes[2] = 0.0
    phases = [instantaneous_phase(one) for one in (amplitudes, amplitudes * unit)]
    assert np.isfinite(phases[1]).all() and not phases[1][2].any()
    np.testing.assert_allclose(phases[1], phases[0], rtol=1e-5, atol=1e-6)
