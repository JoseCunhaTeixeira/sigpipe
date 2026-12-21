"""Stacks: records stacked only with records of their sampling, times, traces and offsets (within
a hundredth of their receivers' spacing), whatever the method, a trigger they share kept; records
grouped by geometry, float noise and positions surveyed to the millimetre one, an excluded trace
two; the phase-weighted stack the same, whether it measures its streams' phases or is given them;
a stack of dispersion images of the velocity type they share, images of two velocity types
stacked by none, one image stacked as it is."""

import warnings
from collections.abc import Callable

import numpy as np
import pytest

from sigpipe.algorithms.dispersion.resolution import noise_floor
from sigpipe.algorithms.dispersion.stacking.entropy import stack_images_ridge_entropy
from sigpipe.algorithms.dispersion.stacking.linear import stack_images_linear
from sigpipe.algorithms.dispersion.stacking.root import stack_images_root
from sigpipe.algorithms.records.processing.stacking.linear import stack_linear
from sigpipe.algorithms.records.processing.stacking.phase_weighted import (
    instantaneous_phasors,
    stack_phase_weighted,
    stack_phase_weighted_given,
)
from sigpipe.algorithms.records.processing.stacking.root import root_stack, stack_root
from sigpipe.algorithms.records.processing.stacking.stacked import geometry_groups
from sigpipe.objects.acquisition.acquisition import LinearAcquisition, known_acquisition
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionImage, VelocityType, WaveType
from sigpipe.objects.records.stream import Stream
from sigpipe.pipelines.steps.dispersion import StackImagesLinear
from sigpipe.pipelines.steps.records import StackRoot

# The dispersion images' stacks, by name.
IMAGE_STACKS = {
    "linear": stack_images_linear,
    "root": stack_images_root,
    "ridge_entropy": stack_images_ridge_entropy,
}
# The records' stacks, by name.
RECORD_STACKS: dict[str, Callable[[list[Stream]], Stream]] = {
    "linear": stack_linear,
    "root": stack_root,
    "phase_weighted": stack_phase_weighted,
    "phase_weighted_given": lambda streams: stack_phase_weighted_given(
        streams, [instantaneous_phasors(one.amplitudes) for one in streams]
    ),
}


def _moved(stream: Stream, last_x_m: float) -> Stream:
    """`stream` with its last receiver at `last_x_m`."""
    *receivers, last = known_acquisition(stream.acquisition).receivers
    acquisition = known_acquisition(stream.acquisition).replace(
        receivers=(*receivers, last.replace(x_m=last_x_m))
    )
    return stream.replace(acquisition=acquisition)


def _others(stream: Stream) -> dict[str, Stream]:
    """Records that do not stack with `stream`, by what they do not share."""
    return {
        "sampling frequency": stream.replace(
            sampling_frequency_hz=50.0, times_s=np.arange(stream.sample_count) / 50.0
        ),
        "times": stream.replace(times_s=stream.times_s + 0.5),
        "samples": stream.replace(
            amplitudes=stream.amplitudes[:, :-1], times_s=stream.times_s[:-1]
        ),
        "traces": stream.replace(
            amplitudes=stream.amplitudes[:-1],
            acquisition=known_acquisition(stream.acquisition).replace(
                receivers=known_acquisition(stream.acquisition).receivers[:-1]
            ),
        ),
        "offsets": _moved(stream, 4.05),  # 5 % of a spacing off
    }


@pytest.mark.parametrize("method", sorted(RECORD_STACKS))
@pytest.mark.parametrize("unlike", ["sampling frequency", "times", "samples", "traces", "offsets"])
def test_records_of_other_geometries_or_sampling_do_not_stack(
    stream: Stream, method: str, unlike: str
) -> None:
    other = _others(stream)[unlike]
    said = {
        "sampling frequency": r"streams\[1\] has a sampling frequency",
        "times": r"streams\[1\] has \d+ samples from",
        "samples": r"streams\[1\] has \d+ samples from",
        "traces": r"streams\[1\]'s traces",
        "offsets": r"streams\[1\]'s offsets",
    }[unlike]

    with pytest.raises(ValueError, match=said):
        RECORD_STACKS[method]([stream, other])


@pytest.mark.parametrize("method", sorted(RECORD_STACKS))
def test_records_stack_on_offsets_within_a_hundredth_of_a_spacing_their_trigger_kept(
    stream: Stream, method: str
) -> None:
    # Receivers 1 m apart: the last one 5 mm off, half a hundredth of a spacing, is where it was.
    shot = stream.replace(trigger_time_s=0.1)
    streams = [shot, _moved(shot, 4.005), shot]

    stacked = RECORD_STACKS[method](streams)

    assert stacked.acquisition == shot.acquisition
    np.testing.assert_array_equal(stacked.times_s, shot.times_s)
    assert stacked.trigger_time_s == 0.1 and stacked.arrivals is None
    # Shots of other triggers: the stack's, not known.
    assert RECORD_STACKS[method]([shot, stream]).trigger_time_s is None


@pytest.mark.parametrize("method", sorted(RECORD_STACKS))
def test_records_equal_to_float_noise_stack_as_one(stream: Stream, method: str) -> None:
    # The sampling frequency read back from its sample interval, the times summed sample after
    # sample, the triggers computed apart: equal to float noise, one record's.
    times_s = np.cumsum(np.full(stream.sample_count, 1 / stream.sampling_frequency_hz))
    times_s -= times_s[0]
    shot = stream.replace(trigger_time_s=0.1)
    read_back = shot.replace(
        sampling_frequency_hz=1 / (1 / stream.sampling_frequency_hz) * (1 + 1e-15),
        times_s=times_s,
        trigger_time_s=0.3 - 0.2,  # 0.09999999999999998
    )

    stacked = RECORD_STACKS[method]([shot, read_back])

    assert stacked.trigger_time_s == 0.1


@pytest.mark.parametrize("method", sorted(RECORD_STACKS))
def test_records_a_sample_apart_late_in_a_long_record_do_not_stack(
    stream: Stream, method: str
) -> None:
    # An hour into a record, a sample late: equal to 1e-5 of the times, not to a sample.
    late = stream.replace(times_s=stream.times_s + 3_600.0)
    sample_late = late.replace(times_s=late.times_s + 1 / stream.sampling_frequency_hz)

    with pytest.raises(ValueError, match=r"streams\[1\] has \d+ samples from 3600\.01 s"):
        RECORD_STACKS[method]([late, sample_late])


def _near_and_far(receivers_xz_m: np.ndarray) -> list[Stream]:
    """A near and a far shot's correlations on receivers at `receivers_xz_m` ((x, z), m), as
    correlate_active_shot gives them: from the first receiver, and from the last, their traces
    reversed with their receivers."""
    receivers = tuple(Coordinate(x_m=x_m, y_m=0.0, z_m=z_m) for x_m, z_m in receivers_xz_m)
    return [
        Stream(
            amplitudes=np.zeros((len(receivers), 8)),
            times_s=np.arange(8) / 100.0,
            sampling_frequency_hz=100.0,
            acquisition=LinearAcquisition(source=source, receivers=ordered),
        )
        for source, ordered in ((receivers[0], receivers), (receivers[-1], receivers[::-1]))
    ]


SURVEYED_X_M = np.round(np.arange(12) * 1.2345, 3)  # 1.2345 m apart, given to the millimetre


@pytest.mark.parametrize(
    "receivers_xz_m",
    [
        np.column_stack((np.cumsum(np.full(12, 0.1)) - 0.1, np.zeros(12))),
        np.column_stack((SURVEYED_X_M, np.zeros(12))),
        np.column_stack((SURVEYED_X_M, np.round(0.2 * SURVEYED_X_M, 3))),
    ],
    ids=["float noise", "surveyed to the mm", "on a slope, surveyed to the mm"],
)
def test_an_even_profile_is_one_geometry_whatever_its_positions_precision(
    receivers_xz_m: np.ndarray,
) -> None:
    # Its near and far shots' traces up to 1e-16 m, 1.0 mm and 1.2 mm apart: one geometry.
    near, far = _near_and_far(receivers_xz_m)

    assert geometry_groups([near, far, near]) == [[near, far, near]]


def test_an_excluded_trace_makes_a_near_and_a_far_shot_two_geometries() -> None:
    receivers_x_m = np.array([1.5 * index for index in range(12) if index != 4])
    near, far = _near_and_far(np.column_stack((receivers_x_m, np.zeros(receivers_x_m.size))))

    # In the order they first appear.
    assert geometry_groups([far, near, far, near]) == [[far, far], [near, near]]


@pytest.mark.parametrize("method", sorted(RECORD_STACKS))
def test_no_record_stacks_into_nothing(method: str) -> None:
    with pytest.raises(ValueError, match="needs at least one record"):
        RECORD_STACKS[method]([])


def test_the_root_stack_averages_each_samples_signed_root(stream: Stream) -> None:
    # Of 4 and 1, square roots 2 and 1: their mean 1.5, squared 2.25 (their mean, 2.5); of -9
    # and -1, -3 and -1: -2, squared with its sign, -4.
    np.testing.assert_allclose(root_stack(np.array([[4.0, -9.0], [1.0, -1.0]])), [2.25, -4.0])
    # The StackRoot step: one record, each trace stacked so at the order it holds.
    records = [stream.replace(amplitudes=stream.amplitudes * scale) for scale in (1.0, 8.0, -1.0)]
    (stacked,) = StackRoot(root_order=3).run(records)
    np.testing.assert_array_equal(stacked.amplitudes, stack_root(records, root_order=3).amplitudes)
    np.testing.assert_allclose(stacked.amplitudes, stream.amplitudes * (2 / 3) ** 3, rtol=1e-5)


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
        streams, [instantaneous_phasors(one.amplitudes) for one in streams], coherence_power=3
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
        position=None,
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


def test_a_stack_of_one_image_is_that_image() -> None:
    image = _image("phase", 0)  # its shot at 0 m, before its first receiver at 2 m

    assert StackImagesLinear().run([image]) == [image]


def test_images_under_the_same_receivers_in_another_order_stack_without_a_warning() -> None:
    # A near and a far shot's images: their receivers the same, the far one's from the last.
    near = _image("phase", 0)
    receivers = known_acquisition(near.acquisition).receivers
    far = _image("phase", 1).replace(
        acquisition=LinearAcquisition(source=receivers[-1], receivers=receivers[::-1])
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stacked = stack_images_linear([near, far])

    np.testing.assert_allclose(stacked.energies, (near.energies + far.energies) / 2)


def test_images_under_receivers_equal_to_float_noise_stack_without_a_warning() -> None:
    # The far shot's receivers read back a hair off (float32's rounding of 2 to 5 m): the same.
    near = _image("phase", 0)
    receivers = tuple(
        receiver.replace(x_m=receiver.x_m * (1 + 1e-7))
        for receiver in known_acquisition(near.acquisition).receivers
    )
    far = _image("phase", 1).replace(
        acquisition=LinearAcquisition(source=receivers[-1], receivers=receivers[::-1])
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stack_images_linear([near, far])


@pytest.mark.parametrize("method", sorted(IMAGE_STACKS))
def test_a_stack_of_shots_images_keeps_its_first_images_geometry(method: str) -> None:
    # A near shot's image (at 0 m) and a far one's (at 7 m, past the last receiver): the stack is
    # under the near one's geometry, its shot too, no source made up at its first receiver: the
    # traces its phase shifts summed (every receiver, none at a shot) give its noise floor.
    near = _image("phase", 0)
    receivers = known_acquisition(near.acquisition).receivers
    far = _image("phase", 1).replace(
        acquisition=LinearAcquisition(
            source=Coordinate(x_m=7.0, y_m=0.0, z_m=0.0), receivers=receivers[::-1]
        )
    )

    stacked = IMAGE_STACKS[method]([near, far])

    assert stacked.acquisition == near.acquisition
    assert noise_floor(stacked) == noise_floor(near) == pytest.approx(1 / 2)


@pytest.mark.parametrize("method", sorted(IMAGE_STACKS))
def test_images_on_axes_equal_to_float_noise_stack_those_a_twentieth_of_a_step_off_do_not(
    method: str,
) -> None:
    # Axes computed apart, a hair off, are one; a frequency axis 5 % of a step off (1 mHz on a 20
    # mHz step, near 1 kHz: under numpy's default 1e-5 of the values) is another.
    image = _image("phase", 0).replace(frequencies_hz=np.linspace(999.94, 1_000.0, 4))
    computed_apart = _image("phase", 1).replace(
        frequencies_hz=image.frequencies_hz * (1 + 1e-12),
        velocities_m_per_s=image.velocities_m_per_s * (1 - 1e-12),
    )
    shifted = _image("phase", 2).replace(frequencies_hz=image.frequencies_hz + 0.001)

    IMAGE_STACKS[method]([image, computed_apart])
    with pytest.raises(ValueError, match="frequency axes"):
        IMAGE_STACKS[method]([image, shifted])


@pytest.mark.parametrize("unit", [1e-10, 1e10])
def test_the_instantaneous_phase_is_the_same_whatever_the_records_unit(
    stream: Stream, unit: float
) -> None:
    # Each row's analytic signal over its magnitude: records in metres per newton (near 1e-10)
    # weigh a stack as records in any unit; a dead row weighs nothing.
    amplitudes = stream.amplitudes.copy()
    amplitudes[2] = 0.0
    phasors = [instantaneous_phasors(one) for one in (amplitudes, amplitudes * unit)]
    assert np.isfinite(phasors[1]).all() and not phasors[1][2].any()
    np.testing.assert_allclose(phasors[1], phasors[0], rtol=1e-5, atol=1e-6)
