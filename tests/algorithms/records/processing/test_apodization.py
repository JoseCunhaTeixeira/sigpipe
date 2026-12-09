import numpy as np

from sigpipe.algorithms.records.processing.apodization import apodize_hanning
from sigpipe.objects.acquisition.acquisition import LinearAcquisition
from sigpipe.objects.records.stream import Stream


def _constant_stream(acquisition: LinearAcquisition, nt: int = 40) -> Stream:
    xt = np.ones((len(acquisition.receivers), nt))
    times_s = np.arange(nt, dtype=np.float32)
    return Stream(
        amplitudes=xt, times_s=times_s, sampling_frequency_hz=1.0, acquisition=acquisition
    )


def test_apodize_tapers_edges_to_zero(linear_acquisition: LinearAcquisition) -> None:
    s = _constant_stream(linear_acquisition)
    out = apodize_hanning(s, taper_fraction=0.1)
    np.testing.assert_allclose(out.amplitudes[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(out.amplitudes[:, -1], 0.0, atol=1e-6)


def test_apodize_leaves_center_untouched(linear_acquisition: LinearAcquisition) -> None:
    s = _constant_stream(linear_acquisition)
    out = apodize_hanning(s, taper_fraction=0.1)
    n_taper = max(1, int(0.1 * s.sample_count))
    center = out.amplitudes[:, n_taper:-n_taper]
    np.testing.assert_allclose(center, 1.0)


def test_apodize_preserves_shape_and_metadata(stream: Stream) -> None:
    out = apodize_hanning(stream)
    assert out.amplitudes.shape == stream.amplitudes.shape
    np.testing.assert_array_equal(out.times_s, stream.times_s)
    assert out.acquisition == stream.acquisition


def test_a_taper_a_whole_number_of_samples_to_float_noise_holds_them(
    linear_acquisition: LinearAcquisition,
) -> None:
    # 0.29 of 100 samples: 29 (its float product 28.999999999999996), as a hair more.
    stream = _constant_stream(linear_acquisition, nt=100)

    np.testing.assert_array_equal(
        apodize_hanning(stream, taper_fraction=0.29).amplitudes,
        apodize_hanning(stream, taper_fraction=0.290_000_1).amplitudes,
    )
