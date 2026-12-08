"""The synthetic noise (algorithms.forward.waveform.noises): white and band-limited noise at a
signal-to-noise ratio, bursts, and dead, clipped, reversed and ringing traces. Every function
returns a new array and leaves its input alone; a seed gives the same array to the last bit."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sigpipe.algorithms.forward.waveform.noises import (
    add_bursts,
    add_white_noise,
    clipped,
    dead,
    reversed_polarity,
    ringing,
)

SAMPLING_FREQUENCY_HZ = 1_000.0
# 24 receivers, a 20 Hz sine of 2 s on each.
TRACES = np.sin(2 * np.pi * 20 * np.arange(2_000) / SAMPLING_FREQUENCY_HZ)[None, :] * np.ones(
    (24, 1)
)

Call = Callable[[np.ndarray, np.random.Generator], np.ndarray]
# Each function on a record and a generator (the ones that draw nothing ignore it).
CALLS: dict[str, Call] = {
    "add_white_noise": lambda traces, rng: add_white_noise(traces, 20.0, rng),
    "add_white_noise in a band": lambda traces, rng: add_white_noise(
        traces,
        20.0,
        rng,
        min_frequency_hz=5.0,
        max_frequency_hz=40.0,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
    ),
    "add_bursts": lambda traces, rng: add_bursts(traces, 3, rng),
    "dead": lambda traces, _rng: dead(traces, [3]),
    "clipped": lambda traces, _rng: clipped(traces, [5], 0.3),
    "reversed_polarity": lambda traces, _rng: reversed_polarity(traces, [7]),
    "ringing": lambda traces, _rng: ringing(traces, [9], 37.0, 0.5, SAMPLING_FREQUENCY_HZ),
}
RANDOM = ("add_white_noise", "add_white_noise in a band", "add_bursts")


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def spectrum(
    traces: np.ndarray, sampling_frequency_hz: float = SAMPLING_FREQUENCY_HZ
) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (Hz) and the power at each, summed over the traces."""
    frequencies_hz = np.fft.rfftfreq(traces.shape[-1], 1 / sampling_frequency_hz)
    power = (np.abs(np.fft.rfft(traces, axis=-1)) ** 2).reshape(-1, frequencies_hz.size).sum(axis=0)
    return frequencies_hz, power


# --- every function


@pytest.mark.parametrize("name", CALLS)
def test_every_function_returns_a_new_array_and_leaves_its_input_alone(name: str) -> None:
    traces = TRACES.copy()
    traces.setflags(write=False)  # a write in place would raise
    out = CALLS[name](traces, np.random.default_rng(0))
    assert out is not traces and not np.shares_memory(out, traces)
    assert out.shape == TRACES.shape and out.dtype == np.float64
    assert np.array_equal(traces, TRACES)


@pytest.mark.parametrize("name", RANDOM)
def test_a_seed_gives_the_same_array_to_the_last_bit_and_another_seed_another(name: str) -> None:
    first = CALLS[name](TRACES, np.random.default_rng(11))
    again = CALLS[name](TRACES, np.random.default_rng(11))
    other = CALLS[name](TRACES, np.random.default_rng(12))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("name", CALLS)
def test_a_record_that_is_not_receivers_by_samples_is_refused(name: str) -> None:
    for bad in (TRACES[0], TRACES[:0], TRACES[:, :0]):
        with pytest.raises(ValueError, match=r"\(receivers, samples\)"):
            CALLS[name](bad, np.random.default_rng(0))


def test_an_integer_record_comes_back_as_floats() -> None:
    out = add_white_noise(np.ones((3, 50), dtype=np.int32), 20.0, np.random.default_rng(0))
    assert out.dtype == np.float64 and not np.array_equal(out, np.round(out))


# --- white noise


def test_white_noise_reaches_its_snr_within_1_db() -> None:
    before = TRACES.copy()
    noisy = add_white_noise(TRACES, snr_db=20.0, rng=np.random.default_rng(0))
    snr_db = 10 * np.log10((TRACES**2).mean() / ((noisy - TRACES) ** 2).mean())
    assert abs(snr_db - 20.0) <= 1.0 and np.array_equal(TRACES, before)  # the input untouched


@pytest.mark.parametrize("snr_db", [0.0, 10.0, 40.0])
def test_the_noise_added_has_exactly_the_power_the_snr_asks_for(snr_db: float) -> None:
    noise = add_white_noise(TRACES, snr_db, np.random.default_rng(1)) - TRACES
    assert rms(noise) == pytest.approx(rms(TRACES) * 10 ** (-snr_db / 20), rel=1e-9)


def test_the_default_level_is_the_median_traces_rms() -> None:
    hot = np.stack([factor * TRACES[0] for factor in (1.0, 2.0, 3.0, 4.0, 1_000.0)])  # one high
    noise = add_white_noise(hot, 0.0, np.random.default_rng(2)) - hot
    assert rms(noise) == pytest.approx(3.0 * rms(TRACES[0]), rel=1e-6)


def test_an_explicit_level_replaces_the_records_own() -> None:
    expected = 5.0 * 10 ** (-10 / 20)
    noise = add_white_noise(TRACES, 10.0, np.random.default_rng(3), level=5.0) - TRACES
    assert rms(noise) == pytest.approx(expected, rel=1e-9)
    silent = add_white_noise(np.zeros_like(TRACES), 10.0, np.random.default_rng(3), level=5.0)
    assert rms(silent) == pytest.approx(expected, rel=1e-9)


def test_white_noise_is_flat_in_frequency_and_independent_between_traces() -> None:
    noise = add_white_noise(TRACES, 20.0, np.random.default_rng(4)) - TRACES
    _, power = spectrum(noise)
    quarters = [part.sum() for part in np.array_split(power[1:-1], 4)]
    assert max(quarters) / min(quarters) < 1.15
    assert abs(np.corrcoef(noise[0], noise[1])[0, 1]) < 0.1


def test_band_limited_noise_holds_its_band_and_its_snr() -> None:
    low, high = 5.0, 40.0
    noisy = add_white_noise(
        TRACES,
        15.0,
        np.random.default_rng(5),
        min_frequency_hz=low,
        max_frequency_hz=high,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
    )
    noise = noisy - TRACES
    frequencies_hz, power = spectrum(noise)
    inside = (frequencies_hz >= low) & (frequencies_hz <= high)
    assert power[~inside].sum() < 1e-12 * power.sum()
    # the SNR is the one of the noise actually added, not of the white noise before its band
    assert rms(noise) == pytest.approx(rms(TRACES) * 10 ** (-15 / 20), rel=1e-9)
    middle = (low + high) / 2
    lower, upper = inside & (frequencies_hz < middle), inside & (frequencies_hz >= middle)
    assert 0.75 < power[lower].sum() / power[upper].sum() < 1.33


def test_a_band_includes_its_edge_frequencies() -> None:
    # two frequencies of the record, 0.5 Hz apart
    noisy = add_white_noise(
        TRACES,
        20.0,
        np.random.default_rng(5),
        min_frequency_hz=10.0,
        max_frequency_hz=10.5,
        sampling_frequency_hz=SAMPLING_FREQUENCY_HZ,
    )
    frequencies_hz, power = spectrum(noisy - TRACES)
    assert frequencies_hz[power > 1e-12 * power.max()] == pytest.approx([10.0, 10.5])


@pytest.mark.parametrize(
    ("band", "sampling_frequency_hz", "said"),
    [
        pytest.param((5.0, 40.0), None, "sampling_frequency_hz", id="no sampling frequency"),
        pytest.param((40.0, 5.0), SAMPLING_FREQUENCY_HZ, "Nyquist", id="reversed"),
        pytest.param((-1.0, 40.0), SAMPLING_FREQUENCY_HZ, "Nyquist", id="below 0 Hz"),
        pytest.param(
            (5.0, 600.0), SAMPLING_FREQUENCY_HZ, "Nyquist", id="above the Nyquist frequency"
        ),
        pytest.param(
            (10.1, 10.2), SAMPLING_FREQUENCY_HZ, "holds no frequency", id="between two frequencies"
        ),
        pytest.param((5.0, None), SAMPLING_FREQUENCY_HZ, "both", id="no max_frequency_hz"),
        pytest.param((None, 40.0), SAMPLING_FREQUENCY_HZ, "both", id="no min_frequency_hz"),
    ],
)
def test_a_band_the_record_cannot_hold_is_refused(
    band: tuple[float | None, float | None], sampling_frequency_hz: float | None, said: str
) -> None:
    low, high = band
    with pytest.raises(ValueError, match=said):
        add_white_noise(
            TRACES,
            20.0,
            np.random.default_rng(0),
            min_frequency_hz=low,
            max_frequency_hz=high,
            sampling_frequency_hz=sampling_frequency_hz,
        )


def test_noise_against_no_signal_or_a_bad_snr_is_refused() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="signal level"):
        add_white_noise(np.zeros_like(TRACES), 20.0, rng)  # a level of 0: no SNR against it
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="snr_db"):
            add_white_noise(TRACES, bad, rng)
    for level in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="signal level"):
            add_white_noise(TRACES, 20.0, rng, level=level)


# --- bursts


def test_a_burst_is_short_and_lands_on_a_few_neighbouring_traces() -> None:
    added = add_bursts(TRACES, 1, np.random.default_rng(6)) - TRACES
    hit = np.flatnonzero(added.any(axis=1))
    samples = np.flatnonzero(added.any(axis=0))
    assert 2 <= hit.size <= 5
    assert np.array_equal(hit, np.arange(hit[0], hit[-1] + 1))  # neighbours
    assert samples.size == 32 and np.array_equal(samples, np.arange(samples[0], samples[-1] + 1))


def test_no_burst_changes_nothing_and_a_burst_may_fill_the_record() -> None:
    assert np.array_equal(add_bursts(TRACES, 0, np.random.default_rng(0)), TRACES)
    full = TRACES.shape[1]
    added = add_bursts(TRACES, 1, np.random.default_rng(0), burst_sample_count=full) - TRACES
    assert np.flatnonzero(added.any(axis=0)).size == full


def test_bursts_reach_every_trace_and_every_place_the_record_allows() -> None:
    sizes, firsts, lasts = set(), set(), set()
    for seed in range(200):  # a spike each: the traces it landed on are its group
        added = add_bursts(TRACES, 1, np.random.default_rng(seed), burst_sample_count=1) - TRACES
        hit = np.flatnonzero(added.any(axis=1))
        sizes.add(hit.size)
        firsts.add(int(hit[0]))
        lasts.add(int(hit[-1]))
    assert sizes == {2, 3, 4, 5} and min(firsts) == 0 and max(lasts) == TRACES.shape[0] - 1
    starts = set()
    for seed in range(30):  # a burst one sample short of the record has two places
        rng = np.random.default_rng(seed)
        added = add_bursts(TRACES, 1, rng, burst_sample_count=TRACES.shape[1] - 1) - TRACES
        starts.add(int(np.flatnonzero(added.any(axis=0))[0]))
    assert starts == {0, 1}


def test_bursts_come_in_the_count_asked() -> None:
    # a spike each
    added = add_bursts(TRACES, 6, np.random.default_rng(7), burst_sample_count=1) - TRACES
    assert np.flatnonzero(added.any(axis=0)).size == 6


@pytest.mark.parametrize(
    ("arguments", "scale"),
    [
        pytest.param({}, 3.0 * rms(TRACES), id="the default strength, on the record's level"),
        pytest.param({"strength": 1.0, "level": 2.0}, 2.0, id="a strength and a level given"),
    ],
)
def test_a_burst_peaks_at_its_strength_times_the_level(
    arguments: dict[str, float], scale: float
) -> None:
    rng = np.random.default_rng(8)
    added = add_bursts(TRACES, 1, rng, burst_sample_count=TRACES.shape[1], **arguments) - TRACES
    middle = added[added.any(axis=1)][:, 900:1_100]  # where its window is at its peak
    assert rms(middle) == pytest.approx(scale, rel=0.2)


def test_a_burst_is_broadband() -> None:
    added = add_bursts(TRACES, 1, np.random.default_rng(9), burst_sample_count=1_000) - TRACES
    _, power = spectrum(added)
    half = power.size // 2
    assert 0.65 < power[:half].sum() / power[half:].sum() < 1.55


def test_a_burst_of_one_sample_is_a_spike() -> None:
    added = add_bursts(TRACES, 1, np.random.default_rng(10), burst_sample_count=1) - TRACES
    assert np.flatnonzero(added.any(axis=0)).size == 1


def test_a_record_with_fewer_traces_than_a_burst_spans_still_takes_it() -> None:
    added = add_bursts(TRACES[:3], 4, np.random.default_rng(0)) - TRACES[:3]
    assert added.any() and added.shape == (3, TRACES.shape[1])


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"burst_count": -1}, "burst_count", id="negative count"),
        pytest.param({"strength": -1.0}, "strength", id="negative strength"),
        pytest.param({"strength": np.nan}, "strength", id="NaN strength"),
        pytest.param({"burst_sample_count": 0}, "burst_sample_count", id="empty burst"),
        pytest.param(
            {"burst_sample_count": 2_001}, "burst_sample_count", id="longer than the record"
        ),
        pytest.param({"level": 0.0}, "signal level", id="no level"),
    ],
)
def test_bursts_that_cannot_be_made_are_refused(arguments: dict[str, Any], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        add_bursts(TRACES, **{"burst_count": 1, "rng": np.random.default_rng(0), **arguments})  # pyright: ignore[reportArgumentType]


# --- dead, clipped, reversed and ringing traces


def test_dead_trace_is_zero_and_others_untouched() -> None:
    out = dead(TRACES, trace_indices=[3])
    assert not out[3].any() and np.array_equal(out[[0, 1, 2, 4]], TRACES[[0, 1, 2, 4]])
    out = dead(TRACES, trace_indices=[1, 4, 4])  # a trace named twice is dead once
    others = np.delete(np.arange(24), [1, 4])
    assert not out[[1, 4]].any() and np.array_equal(out[others], TRACES[others])


def test_clipped_trace_never_exceeds_its_level() -> None:
    out = clipped(TRACES, trace_indices=[5], fraction=0.3)
    assert np.abs(out[5]).max() <= 0.3 * np.abs(TRACES[5]).max() + 1e-12


def test_each_clipped_trace_is_cut_at_its_own_peak_and_only_there() -> None:
    traces = np.stack([TRACES[0], 3.0 * TRACES[1], TRACES[2]])
    out = clipped(traces, [0, 1], 0.5)
    for index in (0, 1):
        level = 0.5 * np.abs(traces[index]).max()
        assert np.abs(out[index]).max() == pytest.approx(level)  # it reaches the level
        # and changes nothing else
        assert np.array_equal(out[index], np.clip(traces[index], -level, level))
    assert np.array_equal(out[2], traces[2])
    assert np.array_equal(clipped(traces, [0], 1.0), traces)  # a fraction of 1 clips nothing


@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5, np.nan])
def test_a_clipping_fraction_outside_0_to_1_is_refused(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        clipped(TRACES, [5], fraction)


def test_reversed_trace_is_negated() -> None:
    out = reversed_polarity(TRACES, trace_indices=[7])
    assert np.array_equal(out[7], -TRACES[7])
    assert np.array_equal(np.delete(out, 7, axis=0), np.delete(TRACES, 7, axis=0))


@pytest.mark.parametrize("sampling_frequency_hz", [500.0, 1_000.0, 2_000.0])
def test_ringing_adds_a_sine_at_its_frequency_along_the_whole_trace(
    sampling_frequency_hz: float,
) -> None:
    times_s = np.arange(int(2 * sampling_frequency_hz)) / sampling_frequency_hz
    traces = np.sin(2 * np.pi * 20 * times_s)[None, :] * np.ones((3, 1))
    out = ringing(traces, [1], 37.0, 0.5, sampling_frequency_hz)
    added = out[1] - traces[1]
    peak = np.abs(traces[1]).max()
    frequencies_hz, power = spectrum(added, sampling_frequency_hz)
    assert frequencies_hz[power.argmax()] == pytest.approx(37.0)
    assert np.abs(added).max() == pytest.approx(0.5 * peak, rel=1e-2)
    fifth = added.size // 5  # as strong at the start as at the end
    assert np.abs(added[:fifth]).max() == pytest.approx(0.5 * peak, rel=1e-2)
    assert np.abs(added[-fifth:]).max() == pytest.approx(0.5 * peak, rel=1e-2)
    assert np.array_equal(out[[0, 2]], traces[[0, 2]])


def test_ringing_is_relative_to_each_traces_own_peak() -> None:
    traces = np.stack([TRACES[0], 4.0 * TRACES[1]])
    added = ringing(traces, [0, 1], 37.0, 0.25, SAMPLING_FREQUENCY_HZ) - traces
    assert np.abs(added[1]).max() == pytest.approx(4 * np.abs(added[0]).max(), rel=1e-6)


@pytest.mark.parametrize("trace_indices", [[24], [-1], [2.5], [True], [[1, 2]]])
def test_traces_that_are_not_receiver_numbers_are_refused(trace_indices: list[Any]) -> None:
    for call in (
        lambda: dead(TRACES, trace_indices),
        lambda: clipped(TRACES, trace_indices, 0.5),
        lambda: reversed_polarity(TRACES, trace_indices),
        lambda: ringing(TRACES, trace_indices, 37.0, 0.5, SAMPLING_FREQUENCY_HZ),
    ):
        with pytest.raises(ValueError, match="receiver numbers"):
            call()


def test_no_trace_at_all_changes_nothing() -> None:
    nothing = (
        dead(TRACES, []),
        clipped(TRACES, [], 0.5),
        reversed_polarity(TRACES, []),
        ringing(TRACES, [], 37.0, 0.5, SAMPLING_FREQUENCY_HZ),
    )
    for out in nothing:
        assert np.array_equal(out, TRACES) and out is not TRACES


@pytest.mark.parametrize(
    ("frequency_hz", "strength", "sampling_frequency_hz", "said"),
    [
        pytest.param(
            0.0, 0.5, SAMPLING_FREQUENCY_HZ, "frequency_hz must be above 0", id="no frequency"
        ),
        pytest.param(
            500.0,
            0.5,
            SAMPLING_FREQUENCY_HZ,
            "frequency_hz must be above 0",
            id="at the Nyquist frequency",
        ),
        pytest.param(37.0, -0.5, SAMPLING_FREQUENCY_HZ, "strength", id="negative strength"),
        pytest.param(37.0, np.nan, SAMPLING_FREQUENCY_HZ, "strength", id="NaN strength"),
        pytest.param(37.0, 0.5, 0.0, "sampling_frequency_hz", id="no sampling frequency"),
    ],
)
def test_a_ringing_that_cannot_be_made_is_refused(
    frequency_hz: float, strength: float, sampling_frequency_hz: float, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        ringing(TRACES, [9], frequency_hz, strength, sampling_frequency_hz)
