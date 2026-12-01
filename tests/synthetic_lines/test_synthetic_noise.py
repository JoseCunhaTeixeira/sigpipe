"""The synthetic noise (sigpipe.synthetic.noise): white and band-limited noise at a signal-to-noise
ratio, bursts, and dead, clipped, reversed and ringing traces. Every function returns a new array
and leaves its input alone; a seed gives the same array to the last bit."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sigpipe.synthetic.noise import (
    add_bursts,
    add_white,
    clipped,
    dead,
    reversed_polarity,
    ringing,
)

SAMPLING_HZ = 1000.0
# 24 receivers, a 20 Hz sine of 2 s on each.
XT = np.sin(2 * np.pi * 20 * np.arange(2000) / SAMPLING_HZ)[None, :] * np.ones((24, 1))

Call = Callable[[np.ndarray, np.random.Generator], np.ndarray]
# Each function on a record and a generator (the ones that draw nothing ignore it).
CALLS: dict[str, Call] = {
    "add_white": lambda xt, rng: add_white(xt, 20.0, rng),
    "add_white in a band": lambda xt, rng: add_white(
        xt, 20.0, rng, band=(5.0, 40.0), sampling_hz=SAMPLING_HZ
    ),
    "add_bursts": lambda xt, rng: add_bursts(xt, 3, rng),
    "dead": lambda xt, _rng: dead(xt, [3]),
    "clipped": lambda xt, _rng: clipped(xt, [5], 0.3),
    "reversed_polarity": lambda xt, _rng: reversed_polarity(xt, [7]),
    "ringing": lambda xt, _rng: ringing(xt, [9], 37.0, 0.5, SAMPLING_HZ),
}
RANDOM = ("add_white", "add_white in a band", "add_bursts")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def spectrum(x: np.ndarray, sampling_hz: float = SAMPLING_HZ) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (Hz) and the power at each, summed over the traces."""
    f = np.fft.rfftfreq(x.shape[-1], 1 / sampling_hz)
    return f, (np.abs(np.fft.rfft(x, axis=-1)) ** 2).reshape(-1, f.size).sum(axis=0)


# --- every function


@pytest.mark.parametrize("name", CALLS)
def test_every_function_returns_a_new_array_and_leaves_its_input_alone(name: str) -> None:
    xt = XT.copy()
    xt.setflags(write=False)  # a write in place would raise
    out = CALLS[name](xt, np.random.default_rng(0))
    assert out is not xt and not np.shares_memory(out, xt)
    assert out.shape == XT.shape and out.dtype == np.float64
    assert np.array_equal(xt, XT)


@pytest.mark.parametrize("name", RANDOM)
def test_a_seed_gives_the_same_array_to_the_last_bit_and_another_seed_another(name: str) -> None:
    first = CALLS[name](XT, np.random.default_rng(11))
    again = CALLS[name](XT, np.random.default_rng(11))
    other = CALLS[name](XT, np.random.default_rng(12))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize("name", CALLS)
def test_a_record_that_is_not_receivers_by_samples_is_refused(name: str) -> None:
    for bad in (XT[0], XT[:0], XT[:, :0]):
        with pytest.raises(ValueError, match=r"\(receivers, samples\)"):
            CALLS[name](bad, np.random.default_rng(0))


def test_an_integer_record_comes_back_as_floats() -> None:
    out = add_white(np.ones((3, 50), dtype=np.int32), 20.0, np.random.default_rng(0))
    assert out.dtype == np.float64 and not np.array_equal(out, np.round(out))


# --- white noise


def test_white_noise_reaches_its_snr_within_1_db() -> None:
    before = XT.copy()
    noisy = add_white(XT, snr_db=20.0, rng=np.random.default_rng(0))
    snr = 10 * np.log10((XT**2).mean() / ((noisy - XT) ** 2).mean())
    assert abs(snr - 20.0) <= 1.0 and np.array_equal(XT, before)  # the input untouched


@pytest.mark.parametrize("snr", [0.0, 10.0, 40.0])
def test_the_noise_added_has_exactly_the_power_the_snr_asks_for(snr: float) -> None:
    noise = add_white(XT, snr, np.random.default_rng(1)) - XT
    assert rms(noise) == pytest.approx(rms(XT) * 10 ** (-snr / 20), rel=1e-9)


def test_the_default_level_is_the_median_traces_rms() -> None:
    hot = np.stack([a * XT[0] for a in (1.0, 2.0, 3.0, 4.0, 1000.0)])  # one trace far above
    noise = add_white(hot, 0.0, np.random.default_rng(2)) - hot
    assert rms(noise) == pytest.approx(3.0 * rms(XT[0]), rel=1e-6)


def test_an_explicit_level_replaces_the_records_own() -> None:
    expected = 5.0 * 10 ** (-10 / 20)
    noise = add_white(XT, 10.0, np.random.default_rng(3), level=5.0) - XT
    assert rms(noise) == pytest.approx(expected, rel=1e-9)
    silent = add_white(np.zeros_like(XT), 10.0, np.random.default_rng(3), level=5.0)
    assert rms(silent) == pytest.approx(expected, rel=1e-9)


def test_white_noise_is_flat_in_frequency_and_independent_between_traces() -> None:
    noise = add_white(XT, 20.0, np.random.default_rng(4)) - XT
    _, power = spectrum(noise)
    quarters = [part.sum() for part in np.array_split(power[1:-1], 4)]
    assert max(quarters) / min(quarters) < 1.15
    assert abs(np.corrcoef(noise[0], noise[1])[0, 1]) < 0.1


def test_band_limited_noise_holds_its_band_and_its_snr() -> None:
    band = (5.0, 40.0)
    noise = add_white(XT, 15.0, np.random.default_rng(5), band=band, sampling_hz=SAMPLING_HZ) - XT
    f, power = spectrum(noise)
    inside = (f >= band[0]) & (f <= band[1])
    assert power[~inside].sum() < 1e-12 * power.sum()
    # the SNR is the one of the noise actually added, not of the white noise before its band
    assert rms(noise) == pytest.approx(rms(XT) * 10 ** (-15 / 20), rel=1e-9)
    middle = (band[0] + band[1]) / 2
    assert 0.75 < power[inside & (f < middle)].sum() / power[inside & (f >= middle)].sum() < 1.33


def test_a_band_includes_its_edge_frequencies() -> None:
    band = (10.0, 10.5)  # two frequencies of the record, 0.5 Hz apart
    noise = add_white(XT, 20.0, np.random.default_rng(5), band=band, sampling_hz=SAMPLING_HZ) - XT
    f, power = spectrum(noise)
    assert f[power > 1e-12 * power.max()] == pytest.approx([10.0, 10.5])


@pytest.mark.parametrize(
    ("band", "sampling_hz", "said"),
    [
        pytest.param((5.0, 40.0), None, "sampling_hz", id="no sampling rate"),
        pytest.param((40.0, 5.0), SAMPLING_HZ, "Nyquist", id="reversed"),
        pytest.param((-1.0, 40.0), SAMPLING_HZ, "Nyquist", id="below 0 Hz"),
        pytest.param((5.0, 600.0), SAMPLING_HZ, "Nyquist", id="above the Nyquist frequency"),
        pytest.param((10.1, 10.2), SAMPLING_HZ, "holds no frequency", id="between two frequencies"),
    ],
)
def test_a_band_the_record_cannot_hold_is_refused(
    band: tuple[float, float], sampling_hz: float | None, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        add_white(XT, 20.0, np.random.default_rng(0), band=band, sampling_hz=sampling_hz)


def test_noise_against_no_signal_or_a_bad_snr_is_refused() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="signal level"):
        add_white(np.zeros_like(XT), 20.0, rng)  # a level of 0: no noise has an SNR against it
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="snr_db"):
            add_white(XT, bad, rng)
    for level in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="signal level"):
            add_white(XT, 20.0, rng, level=level)


# --- bursts


def test_a_burst_is_short_and_lands_on_a_few_neighbouring_traces() -> None:
    added = add_bursts(XT, 1, np.random.default_rng(6)) - XT
    traces = np.flatnonzero(added.any(axis=1))
    samples = np.flatnonzero(added.any(axis=0))
    assert 2 <= traces.size <= 5
    assert np.array_equal(traces, np.arange(traces[0], traces[-1] + 1))  # neighbours
    assert samples.size == 32 and np.array_equal(samples, np.arange(samples[0], samples[-1] + 1))


def test_no_burst_changes_nothing_and_a_burst_may_fill_the_record() -> None:
    assert np.array_equal(add_bursts(XT, 0, np.random.default_rng(0)), XT)
    added = add_bursts(XT, 1, np.random.default_rng(0), length=XT.shape[1]) - XT
    assert np.flatnonzero(added.any(axis=0)).size == XT.shape[1]


def test_bursts_reach_every_trace_and_every_place_the_record_allows() -> None:
    sizes, firsts, lasts = set(), set(), set()
    for seed in range(200):  # a spike each: the traces it landed on are its group
        added = add_bursts(XT, 1, np.random.default_rng(seed), length=1) - XT
        traces = np.flatnonzero(added.any(axis=1))
        sizes.add(traces.size)
        firsts.add(int(traces[0]))
        lasts.add(int(traces[-1]))
    assert sizes == {2, 3, 4, 5} and min(firsts) == 0 and max(lasts) == XT.shape[0] - 1
    starts = set()
    for seed in range(30):  # a burst one sample short of the record has two places
        added = add_bursts(XT, 1, np.random.default_rng(seed), length=XT.shape[1] - 1) - XT
        starts.add(int(np.flatnonzero(added.any(axis=0))[0]))
    assert starts == {0, 1}


def test_bursts_come_in_the_count_asked() -> None:
    added = add_bursts(XT, 6, np.random.default_rng(7), length=1) - XT  # a spike each
    assert np.flatnonzero(added.any(axis=0)).size == 6


@pytest.mark.parametrize(
    ("arguments", "scale"),
    [
        pytest.param({}, 3.0 * rms(XT), id="the default strength, on the record's level"),
        pytest.param({"strength": 1.0, "level": 2.0}, 2.0, id="a strength and a level given"),
    ],
)
def test_a_burst_peaks_at_its_strength_times_the_level(
    arguments: dict[str, float], scale: float
) -> None:
    rng = np.random.default_rng(8)
    added = add_bursts(XT, 1, rng, length=XT.shape[1], **arguments) - XT
    middle = added[added.any(axis=1)][:, 900:1100]  # where its window is at its peak
    assert rms(middle) == pytest.approx(scale, rel=0.2)


def test_a_burst_is_broadband() -> None:
    added = add_bursts(XT, 1, np.random.default_rng(9), length=1000) - XT
    _, power = spectrum(added)
    half = power.size // 2
    assert 0.65 < power[:half].sum() / power[half:].sum() < 1.55


def test_a_burst_of_one_sample_is_a_spike() -> None:
    added = add_bursts(XT, 1, np.random.default_rng(10), length=1) - XT
    assert np.flatnonzero(added.any(axis=0)).size == 1


def test_a_record_with_fewer_traces_than_a_burst_spans_still_takes_it() -> None:
    added = add_bursts(XT[:3], 4, np.random.default_rng(0)) - XT[:3]
    assert added.any() and added.shape == (3, XT.shape[1])


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"count": -1}, "count", id="negative count"),
        pytest.param({"strength": -1.0}, "strength", id="negative strength"),
        pytest.param({"strength": np.nan}, "strength", id="NaN strength"),
        pytest.param({"length": 0}, "length", id="empty burst"),
        pytest.param({"length": 2001}, "length", id="longer than the record"),
        pytest.param({"level": 0.0}, "signal level", id="no level"),
    ],
)
def test_bursts_that_cannot_be_made_are_refused(arguments: dict[str, Any], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        add_bursts(XT, **{"count": 1, "rng": np.random.default_rng(0), **arguments})


# --- dead, clipped, reversed and ringing traces


def test_dead_trace_is_zero_and_others_untouched() -> None:
    out = dead(XT, traces=[3])
    assert not out[3].any() and np.array_equal(out[[0, 1, 2, 4]], XT[[0, 1, 2, 4]])
    out = dead(XT, traces=[1, 4, 4])  # a trace named twice is dead once
    others = np.delete(np.arange(24), [1, 4])
    assert not out[[1, 4]].any() and np.array_equal(out[others], XT[others])


def test_clipped_trace_never_exceeds_its_level() -> None:
    out = clipped(XT, traces=[5], fraction=0.3)
    assert np.abs(out[5]).max() <= 0.3 * np.abs(XT[5]).max() + 1e-12


def test_each_clipped_trace_is_cut_at_its_own_peak_and_only_there() -> None:
    xt = np.stack([XT[0], 3.0 * XT[1], XT[2]])
    out = clipped(xt, [0, 1], 0.5)
    for i in (0, 1):
        level = 0.5 * np.abs(xt[i]).max()
        assert np.abs(out[i]).max() == pytest.approx(level)  # it reaches the level
        assert np.array_equal(out[i], np.clip(xt[i], -level, level))  # and changes nothing else
    assert np.array_equal(out[2], xt[2])
    assert np.array_equal(clipped(xt, [0], 1.0), xt)  # a fraction of 1 clips nothing


@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5, np.nan])
def test_a_clipping_fraction_outside_0_to_1_is_refused(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        clipped(XT, [5], fraction)


def test_reversed_trace_is_negated() -> None:
    out = reversed_polarity(XT, traces=[7])
    assert np.array_equal(out[7], -XT[7])
    assert np.array_equal(np.delete(out, 7, axis=0), np.delete(XT, 7, axis=0))


@pytest.mark.parametrize("sampling_hz", [500.0, 1000.0, 2000.0])
def test_ringing_adds_a_sine_at_its_frequency_along_the_whole_trace(sampling_hz: float) -> None:
    t = np.arange(int(2 * sampling_hz)) / sampling_hz
    xt = np.sin(2 * np.pi * 20 * t)[None, :] * np.ones((3, 1))
    out = ringing(xt, [1], 37.0, 0.5, sampling_hz)
    added = out[1] - xt[1]
    peak = np.abs(xt[1]).max()
    f, power = spectrum(added, sampling_hz)
    assert f[power.argmax()] == pytest.approx(37.0)
    assert np.abs(added).max() == pytest.approx(0.5 * peak, rel=1e-2)
    fifth = added.size // 5  # as strong at the start as at the end
    assert np.abs(added[:fifth]).max() == pytest.approx(0.5 * peak, rel=1e-2)
    assert np.abs(added[-fifth:]).max() == pytest.approx(0.5 * peak, rel=1e-2)
    assert np.array_equal(out[[0, 2]], xt[[0, 2]])


def test_ringing_is_relative_to_each_traces_own_peak() -> None:
    xt = np.stack([XT[0], 4.0 * XT[1]])
    added = ringing(xt, [0, 1], 37.0, 0.25, SAMPLING_HZ) - xt
    assert np.abs(added[1]).max() == pytest.approx(4 * np.abs(added[0]).max(), rel=1e-6)


@pytest.mark.parametrize("traces", [[24], [-1], [2.5], [True], [[1, 2]]])
def test_traces_that_are_not_receiver_numbers_are_refused(traces: list[Any]) -> None:
    for call in (
        lambda: dead(XT, traces),
        lambda: clipped(XT, traces, 0.5),
        lambda: reversed_polarity(XT, traces),
        lambda: ringing(XT, traces, 37.0, 0.5, SAMPLING_HZ),
    ):
        with pytest.raises(ValueError, match="receiver numbers"):
            call()


def test_no_trace_at_all_changes_nothing() -> None:
    nothing = (
        dead(XT, []),
        clipped(XT, [], 0.5),
        reversed_polarity(XT, []),
        ringing(XT, [], 37.0, 0.5, SAMPLING_HZ),
    )
    for out in nothing:
        assert np.array_equal(out, XT) and out is not XT


@pytest.mark.parametrize(
    ("hz", "strength", "sampling_hz", "said"),
    [
        pytest.param(0.0, 0.5, SAMPLING_HZ, "hz", id="no frequency"),
        pytest.param(500.0, 0.5, SAMPLING_HZ, "hz", id="at the Nyquist frequency"),
        pytest.param(37.0, -0.5, SAMPLING_HZ, "strength", id="negative strength"),
        pytest.param(37.0, np.nan, SAMPLING_HZ, "strength", id="NaN strength"),
        pytest.param(37.0, 0.5, 0.0, "sampling_hz", id="no sampling rate"),
    ],
)
def test_a_ringing_that_cannot_be_made_is_refused(
    hz: float, strength: float, sampling_hz: float, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        ringing(XT, [9], hz, strength, sampling_hz)
