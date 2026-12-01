"""The synthetic noise (sigpipe.synthetic.noise): white and band-limited noise at a signal-to-noise
ratio, bursts, a vehicle passing along the line, and dead, clipped, reversed and ringing traces.
Every function returns a new array and leaves its input alone; a seed gives the same array to the
last bit."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.signal import correlate, correlation_lags

from sigpipe.synthetic.noise import (
    add_bursts,
    add_moving_source,
    add_white,
    clipped,
    dead,
    reversed_polarity,
    ringing,
)

SAMPLING_HZ = 1000.0
# 24 receivers 2 m apart, a 20 Hz sine of 2 s on each.
XT = np.sin(2 * np.pi * 20 * np.arange(2000) / SAMPLING_HZ)[None, :] * np.ones((24, 1))
RECEIVERS = np.arange(24) * 2.0

Call = Callable[[np.ndarray, np.random.Generator], np.ndarray]
# Each function on a record and a generator (the ones that draw nothing ignore it).
CALLS: dict[str, Call] = {
    "add_white": lambda xt, rng: add_white(xt, 20.0, rng),
    "add_white in a band": lambda xt, rng: add_white(
        xt, 20.0, rng, band=(5.0, 40.0), sampling_hz=SAMPLING_HZ
    ),
    "add_bursts": lambda xt, rng: add_bursts(xt, 3, rng),
    "add_moving_source": lambda xt, rng: add_moving_source(
        xt, RECEIVERS, SAMPLING_HZ, 10.0, 1.0, rng
    ),
    "dead": lambda xt, _rng: dead(xt, [3]),
    "clipped": lambda xt, _rng: clipped(xt, [5], 0.3),
    "reversed_polarity": lambda xt, _rng: reversed_polarity(xt, [7]),
    "ringing": lambda xt, _rng: ringing(xt, [9], 37.0, 0.5, SAMPLING_HZ),
}
RANDOM = ("add_white", "add_white in a band", "add_bursts", "add_moving_source")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def spectrum(x: np.ndarray, sampling_hz: float = SAMPLING_HZ) -> tuple[np.ndarray, np.ndarray]:
    """The frequencies (Hz) and the power at each, summed over the traces."""
    f = np.fft.rfftfreq(x.shape[-1], 1 / sampling_hz)
    return f, (np.abs(np.fft.rfft(x, axis=-1)) ** 2).reshape(-1, f.size).sum(axis=0)


def still_source(
    receivers: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    offset_m: float = 5.0,
    wave_speed_mps: float = 200.0,
    band: tuple[float, float] = (5.0, 40.0),
) -> np.ndarray:
    """The traces of a source that does not move (speed 0, strength 1) on zeros of level 1."""
    xt = np.zeros((receivers.size, n_samples))
    return add_moving_source(
        xt,
        receivers,
        SAMPLING_HZ,
        0.0,
        1.0,
        rng,
        level=1.0,
        offset_m=offset_m,
        wave_speed_mps=wave_speed_mps,
        band=band,
    )


def lag_samples(late: np.ndarray, early: np.ndarray) -> int:
    """By how many samples `late` is `early` delayed, from their cross-correlation."""
    lags = correlation_lags(late.size, early.size)
    return int(lags[correlate(late, early).argmax()])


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


# --- a vehicle passing along the line


def test_moving_source_energy_travels_along_the_line() -> None:
    out = add_moving_source(
        np.zeros_like(XT),
        RECEIVERS,
        SAMPLING_HZ,
        speed_mps=10.0,
        strength=1.0,
        rng=np.random.default_rng(0),
        level=1.0,  # a record of zeros has no level of its own
    )
    peaks = np.abs(out).argmax(axis=1)
    # The peak of noise is a noisy statistic (93 % of the seeds): the energy test below is the
    # robust one.
    assert peaks[-1] > peaks[0]  # it passes the first receiver before the last


@pytest.mark.parametrize(
    ("speed", "pass_s"),
    [
        pytest.param(10.0, None, id="along the line, abreast of its middle mid-record"),
        pytest.param(-10.0, None, id="the other way"),
        pytest.param(10.0, 6.0, id="abreast of its middle earlier"),
    ],
)
def test_a_receivers_energy_peaks_as_the_vehicle_passes_it(
    speed: float, pass_s: float | None
) -> None:
    fs, duration = 250.0, 20.0
    kwargs = {} if pass_s is None else {"pass_s": pass_s}
    xt = np.zeros((24, int(fs * duration)))
    rng = np.random.default_rng(13)
    out = add_moving_source(xt, RECEIVERS, fs, speed, 1.0, rng, level=1.0, **kwargs)
    t = np.arange(out.shape[1]) / fs
    for x, trace in zip(RECEIVERS, out, strict=True):
        # Its closest approach, and the 5 m it is off the line over 200 m/s after it.
        at = (duration / 2 if pass_s is None else pass_s) + (x - RECEIVERS.mean()) / speed + 0.025
        near = np.abs(t - at) < 0.5
        away = (np.abs(t - at) > 4.5) & (np.abs(t - at) < 5.5)
        assert (trace[near] ** 2).mean() > 3 * (trace[away] ** 2).mean()


def test_a_still_source_reaches_each_receiver_delayed_and_spread_by_its_distance() -> None:
    out = still_source(RECEIVERS, 10000, np.random.default_rng(8))
    # 5 m off the line, abeam of its middle (23 m): receiver 11 is the nearest, receiver 0 the
    # farthest.
    r = np.hypot(5.0, RECEIVERS - RECEIVERS.mean())
    near, far = 11, 0
    assert rms(out[far]) / rms(out[near]) == pytest.approx(np.sqrt(r[near] / r[far]), rel=0.03)
    assert lag_samples(out[far], out[near]) == pytest.approx(
        (r[far] - r[near]) / 200.0 * SAMPLING_HZ, abs=2
    )  # over 200 m/s


def test_the_offset_and_the_waves_speed_can_be_given() -> None:
    receivers = np.array([-20.0, 0.0, 20.0])
    out = still_source(
        receivers, 10000, np.random.default_rng(8), offset_m=2.0, wave_speed_mps=100.0
    )
    r = np.hypot(2.0, receivers)
    assert lag_samples(out[0], out[1]) == pytest.approx((r[0] - r[1]) / 100.0 * SAMPLING_HZ, abs=2)
    assert rms(out[1]) == pytest.approx(1.0, rel=0.1)  # abeam of the source: its strength


@pytest.mark.parametrize(
    ("strength", "level", "kwargs", "expected"),
    [
        pytest.param(2.0, 3.0, {}, 6.0, id="strength times the level given"),
        pytest.param(1.5, None, {}, 3.0, id="the record's own level"),
        pytest.param(1.0, 1.0, {"offset_m": 20.0}, 1.0, id="abeam at any offset"),
    ],
)
def test_the_strength_is_the_noise_rms_at_the_closest_approach_in_levels(
    strength: float, level: float | None, kwargs: dict[str, float], expected: float
) -> None:
    receivers = np.array([-2.0, 0.0, 2.0])  # the middle one is abeam of the source
    xt = 2.0 * np.ones((3, 10000))  # a record of level 2
    rng = np.random.default_rng(14)
    out = add_moving_source(xt, receivers, SAMPLING_HZ, 0.0, strength, rng, level=level, **kwargs)
    assert rms(out[1] - xt[1]) == pytest.approx(expected, rel=0.1)


def test_the_vehicle_radiates_between_5_and_40_hz() -> None:
    f, power = spectrum(still_source(RECEIVERS, 10000, np.random.default_rng(15)))
    assert power[(f >= 3.0) & (f <= 45.0)].sum() > 0.995 * power.sum()
    assert power[(f >= 5.0) & (f <= 40.0)].sum() > 0.98 * power.sum()
    other = still_source(RECEIVERS, 10000, np.random.default_rng(15), band=(100.0, 150.0))
    f, power = spectrum(other)
    assert power[(f >= 95.0) & (f <= 155.0)].sum() > 0.995 * power.sum()


def test_a_fast_vehicle_far_from_the_record_still_fills_it_from_its_first_sample() -> None:
    receivers = np.arange(48) * 20.0  # a 940 m line
    xt = np.zeros((48, 1000))
    rng = np.random.default_rng(16)
    out = add_moving_source(xt, receivers, 500.0, 150.0, 1.0, rng, level=1.0, pass_s=-20.0)
    assert (out[:, 0] != out[:, 1]).all() and (out[:, -1] != out[:, -2]).all()  # no clamped end
    assert np.isfinite(out).all()


def test_the_waves_fill_the_record_from_its_first_sample_whatever_the_geometry() -> None:
    rng = np.random.default_rng(17)
    for _ in range(25):
        n = int(rng.integers(3, 12))
        receivers = np.sort(rng.uniform(-300.0, 300.0, n))
        out = add_moving_source(
            np.zeros((n, 400)),
            receivers,
            200.0,
            float(rng.uniform(-150.0, 150.0)),
            1.0,
            rng,
            level=1.0,
            offset_m=float(rng.uniform(0.5, 50.0)),
            pass_s=float(rng.uniform(-60.0, 60.0)),
        )
        assert (out[:, 0] != out[:, 1]).all()  # a first sample held by the interpolation is equal


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        pytest.param({"speed_mps": 200.0}, "slower", id="as fast as its waves"),
        pytest.param({"speed_mps": -250.0}, "slower", id="faster the other way"),
        pytest.param({"speed_mps": np.nan}, "speed_mps", id="NaN speed"),
        pytest.param({"strength": -1.0}, "strength", id="negative strength"),
        pytest.param({"offset_m": 0.0}, "offset_m", id="on the line"),
        pytest.param({"wave_speed_mps": 0.0}, "wave_speed_mps", id="no waves"),
        pytest.param({"sampling_hz": 0.0}, "sampling_hz", id="no sampling rate"),
        pytest.param({"band": (5.0, 600.0)}, "Nyquist", id="a band above the Nyquist frequency"),
        pytest.param({"pass_s": np.nan}, "pass_s", id="NaN time"),
        pytest.param({"receiver_x": RECEIVERS[:5]}, "receiver_x", id="a position short"),
        pytest.param({"receiver_x": RECEIVERS + np.nan}, "receiver_x", id="a NaN position"),
        pytest.param({"level": 0.0}, "signal level", id="no level"),
    ],
)
def test_a_vehicle_that_cannot_be_modelled_is_refused(arguments: dict[str, Any], said: str) -> None:
    defaults: dict[str, Any] = {
        "xt": XT,
        "receiver_x": RECEIVERS,
        "sampling_hz": SAMPLING_HZ,
        "speed_mps": 10.0,
        "strength": 1.0,
        "rng": np.random.default_rng(0),
    }
    with pytest.raises(ValueError, match=said):
        add_moving_source(**{**defaults, **arguments})


def test_a_record_of_zeros_has_no_level_for_the_vehicle_either() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="signal level"):
        add_moving_source(np.zeros_like(XT), RECEIVERS, SAMPLING_HZ, 10.0, 1.0, rng)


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
