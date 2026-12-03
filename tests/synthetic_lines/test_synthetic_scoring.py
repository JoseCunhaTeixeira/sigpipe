"""The synthetic scores (sigpipe.synthetic.scoring): the mute's shares, M0's error, the window
length's ratio, the band's and grid's shares and the inversion's Vs error, on arrays whose answers
are known and on a real shot of `make_line`."""

import dataclasses
import math
from collections.abc import Callable
from functools import cache

import numpy as np
import pytest

from sigpipe.masw.images import WindowImage
from sigpipe.synthetic.grounds import Family, Ground, Lateral
from sigpipe.synthetic.lines import LineSpec, SyntheticLine, make_line
from sigpipe.synthetic.scoring import (
    M0Score,
    MuteScore,
    band_kept,
    grid_kept,
    length_ratio,
    m0_change,
    m0_score,
    mute_score,
    ridge_error,
    vs_score,
    windows_within_5,
)
from sigpipe.synthetic.shots import ShotContent, Wavelet

NAN = math.nan

# --- the mute, on arrays

SAMPLING_HZ = 100.0
RECEIVERS, SAMPLES = 4, 100
RNG = np.random.default_rng(7)


def burst(first: int, last: int) -> np.ndarray:
    """Normal noise on every trace from sample `first` to `last`, exactly 0 elsewhere."""
    xt = np.zeros((RECEIVERS, SAMPLES))
    xt[:, first : last + 1] = RNG.normal(size=(RECEIVERS, last - first + 1))
    return xt


# On every trace: the surface waves in samples 40 to 59 (their window), a body wave among them
# (45 to 49), and body waves before them (10 to 19) and after them (80 to 89).
SURFACE = burst(40, 59)
INSIDE_BODY = burst(45, 49)
OUTSIDE_BODY = burst(10, 19) + burst(80, 89)
BODY = INSIDE_BODY + OUTSIDE_BODY
RAW = SURFACE + BODY
WINDOW = np.tile([40.0, 59.0], (RECEIVERS, 1)) / SAMPLING_HZ


def energy(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def test_no_mute_keeps_everything_and_removes_nothing() -> None:
    s = mute_score(RAW, RAW, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(0.0)


def test_a_perfect_mute_keeps_the_surface_waves_and_removes_the_rest() -> None:
    # The body waves within the cone (the window) stay: nothing tells them from the surface
    # waves they overlap.
    s = mute_score(RAW, SURFACE + INSIDE_BODY, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(1.0)


def test_a_mute_that_removes_everything_keeps_no_surface_waves() -> None:
    s = mute_score(RAW, np.zeros_like(RAW), SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(0.0) and s.other_removed == pytest.approx(1.0)


def test_the_shares_are_of_energy_not_of_amplitude() -> None:
    s = mute_score(RAW, 0.5 * RAW, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(0.25) and s.other_removed == pytest.approx(0.75)


def test_a_mute_that_removes_one_trace_loses_its_share_of_each_part() -> None:
    # The shares are of the true parts' energy, each part on its own, not of the record's.
    muted = RAW.copy()
    muted[0] = 0.0
    s = mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(1 - energy(SURFACE[0]) / energy(SURFACE))
    assert s.other_removed == pytest.approx(energy(OUTSIDE_BODY[0]) / energy(OUTSIDE_BODY))


def test_removing_the_body_waves_within_the_window_earns_nothing() -> None:
    muted = RAW.copy()
    muted[:, 45:50] = 0.0  # the body wave inside the window, muted with what lies under it
    s = mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.other_removed == pytest.approx(0.0)  # all the ones outside it are kept
    assert s.surface_kept < 1.0


@pytest.mark.parametrize(("first", "last"), [(40, 59), (29, 58), (57, 90)])
def test_the_window_is_its_first_sample_to_its_last(first: int, last: int) -> None:
    # The window's times are samples over the rate, which floats do not always give back whole:
    # 29 / 100 * 100 is 28.999999999999996.
    window = np.tile([first, last], (RECEIVERS, 1)) / SAMPLING_HZ
    # One body wave, alone on a sample, and a mute that keeps everything: inside the window it is
    # not counted (no body wave outside: NaN), outside it is counted, and kept (0 removed).
    for sample, expected in ((first - 1, 0.0), (first, NAN), (last, NAN), (last + 1, 0.0)):
        body = np.zeros_like(BODY)
        body[:, sample] = 1.0
        raw = RAW + body
        s = mute_score(raw, raw, SURFACE, body, window, SAMPLING_HZ)
        assert s.other_removed == pytest.approx(expected, nan_ok=True), sample


def test_a_trace_without_a_window_has_all_its_body_waves_outside_it() -> None:
    window = WINDOW.copy()
    window[2] = NAN  # no surface waves on it
    surface = SURFACE.copy()
    surface[2] = 0.0
    raw = surface + BODY
    muted = raw.copy()
    muted[2] = 0.0  # the mute removes that trace only
    s = mute_score(raw, muted, surface, BODY, window, SAMPLING_HZ)
    others = [0, 1, 3]
    assert s.other_removed == pytest.approx(
        energy(BODY[2]) / (energy(OUTSIDE_BODY[others]) + energy(BODY[2]))
    )


def test_the_samples_where_the_record_is_zero_are_left_out() -> None:
    # A dead trace: its record is all zeros, so what the mute did to it is not known.
    raw = RAW.copy()
    raw[1] = 0.0
    muted = 0.5 * raw
    s = mute_score(raw, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    alive = [0, 2, 3]
    alone = mute_score(
        raw[alive], muted[alive], SURFACE[alive], BODY[alive], WINDOW[alive], SAMPLING_HZ
    )
    assert s.surface_kept == pytest.approx(0.25) == pytest.approx(alone.surface_kept)
    assert s.other_removed == pytest.approx(0.75) == pytest.approx(alone.other_removed)
    unmuted = mute_score(raw, raw, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert unmuted.surface_kept == pytest.approx(1.0)  # not lost with the dead trace's waves


def test_a_share_of_nothing_is_nan() -> None:
    nothing = np.zeros_like(RAW)
    s = mute_score(RAW, RAW, nothing, nothing, WINDOW, SAMPLING_HZ)
    assert math.isnan(s.surface_kept) and math.isnan(s.other_removed)
    only_inside = mute_score(RAW, RAW, SURFACE, INSIDE_BODY, WINDOW, SAMPLING_HZ)
    assert only_inside.surface_kept == pytest.approx(1.0) and math.isnan(only_inside.other_removed)
    dead = mute_score(nothing, nothing, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert math.isnan(dead.surface_kept) and math.isnan(dead.other_removed)


def test_a_mute_is_a_mask_from_0_to_1_and_anything_else_is_refused() -> None:
    # A muted record on another time axis (two samples late) or of another record is no mask of
    # this one: it would score plausibly, and wrongly.
    late = np.roll(RAW, 2, axis=1)
    for muted in (late, 2.0 * RAW, -RAW, RAW + 1e-3):
        with pytest.raises(ValueError, match="mask from 0 to 1"):
            mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    # The rounding of muted / raw is no reason to refuse a mute.
    rounded = RAW * (1 + 1e-12)
    assert mute_score(RAW, rounded, SURFACE, BODY, WINDOW, SAMPLING_HZ).surface_kept == (
        pytest.approx(1.0)
    )


def test_a_mask_on_the_float32_record_is_scored() -> None:
    # A record written as float32 and muted there, scored against the line's float64 record: the
    # float32's rounding is no reason to refuse the mute, nor to score it otherwise.
    taper = np.clip(np.linspace(-0.5, 1.5, SAMPLES), 0.0, 1.0)  # 0 to 1 along each trace
    muted = RAW.astype(np.float32) * taper.astype(np.float32)
    s = mute_score(RAW, muted, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    exact = mute_score(RAW, RAW * taper, SURFACE, BODY, WINDOW, SAMPLING_HZ)
    assert s.surface_kept == pytest.approx(exact.surface_kept, rel=1e-6)
    assert s.other_removed == pytest.approx(exact.other_removed, rel=1e-6)


ONE_SHAPE = "must be arrays of one shape"
WINDOW_SHAPE = r"window must be of shape \(receivers, 2\)"
RATE = "sampling_hz must be finite and > 0"


@pytest.mark.parametrize(
    ("arrays", "sampling_hz", "said"),
    [
        ((RAW, RAW[:, :-1], SURFACE, BODY, WINDOW), SAMPLING_HZ, ONE_SHAPE),
        ((RAW, RAW, SURFACE[:-1], BODY, WINDOW), SAMPLING_HZ, ONE_SHAPE),
        ((RAW, RAW, SURFACE, BODY[:, :-1], WINDOW), SAMPLING_HZ, ONE_SHAPE),
        ((RAW[0], RAW[0], SURFACE[0], BODY[0], WINDOW[:1]), SAMPLING_HZ, ONE_SHAPE),  # one trace
        ((RAW, RAW, SURFACE, BODY, WINDOW[:-1]), SAMPLING_HZ, WINDOW_SHAPE),
        ((RAW, RAW, SURFACE, BODY, np.hstack([WINDOW, WINDOW[:, :1]])), SAMPLING_HZ, WINDOW_SHAPE),
        ((RAW, RAW, SURFACE, BODY, WINDOW), 0.0, RATE),
        ((RAW, RAW, SURFACE, BODY, WINDOW), NAN, RATE),
    ],
    ids=["muted", "surface", "body", "1D", "window rows", "window columns", "rate 0", "rate NaN"],
)
def test_a_mute_is_refused_arrays_that_do_not_fit_together(
    arrays: tuple[np.ndarray, ...], sampling_hz: float, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        mute_score(*arrays, sampling_hz)


# --- the mute, on a real shot

# A line small enough to be made in a blink: a shot whose body waves lie mostly (about 60 % of
# their energy) outside its surface waves' window, white noise 200 dB under the signal (so the
# record is its truth), and a dead trace.
CONTENT = ShotContent(
    excitation=((0, 1.0, 1.0, 120.0), (1, 0.6, 12.0, 80.0)),
    direct_p=0.4,
    head_waves=0.3,
    reflections=0.1,
    air_wave=0.2,
    q=30.0,
)
DEAD = 3
SPEC = LineSpec(
    mode="active",
    family=Family.GRADIENT,
    lateral=Lateral.NONE,
    water_table_m=None,
    receivers=12,
    spacing_m=2.0,
    sampling_hz=500.0,
    duration_s=1.0,
    shots_every=None,
    content=CONTENT,
    wavelet=Wavelet(4.0, 80.0),
    noise_snr_db=200.0,
    bursts=0,
    spikes=0,
    moving_source=0.0,
    bad_traces=(("dead", DEAD),),
    trigger_error_s=(0.0, 0.0),
    field=None,
    seed=2,
)


@cache
def built() -> SyntheticLine:
    return make_line(SPEC)


def window_mute(raw: np.ndarray, window: np.ndarray, pad: int) -> np.ndarray:
    """`raw` from `pad` samples before each trace's window to `pad` after it (a negative `pad`
    narrows the window), 0 elsewhere."""
    first = np.rint(window[:, :1] * SPEC.sampling_hz) - pad
    last = np.rint(window[:, 1:] * SPEC.sampling_hz) + pad
    n = np.arange(raw.shape[1])[None, :]
    return np.where((n >= first) & (n <= last), raw, 0.0)


def scored(name: str, pad: int | None) -> MuteScore:
    """The scores of the mute of record `name` that keeps its true window widened by `pad` samples
    (None: no mute)."""
    truth = built().truth
    raw = built().records[name]
    surface, body = truth.parts(name)
    window = truth.surface_window(name)
    muted = raw if pad is None else window_mute(raw, window, pad)
    return mute_score(raw, muted, surface, body, window, SPEC.sampling_hz)


def test_parts_are_the_shot_s_surface_and_body_waves_whose_sum_is_the_clean_record() -> None:
    line = built()
    for name, record in line.records.items():
        surface, body = line.truth.parts(name)
        shot = line.truth.shot(name)
        assert np.array_equal(surface, shot.surface) and np.array_equal(body, shot.body)
        assert surface.shape == body.shape == record.shape
        assert not surface.flags.writeable and not body.flags.writeable
        assert np.abs(surface).max() > 0 and np.abs(body).max() > 0
        alive = np.arange(len(record)) != DEAD
        peak = np.abs(record).max()
        np.testing.assert_allclose(record[alive], (surface + body)[alive], atol=1e-6 * peak)


def test_parts_refuse_a_passive_line_and_a_record_that_is_not_the_line_s() -> None:
    truth = built().truth
    with pytest.raises(ValueError, match=r"No record named '9.mseed'.*1.mseed"):
        truth.parts("9.mseed")
    passive = dataclasses.replace(truth, shots={}, shot_times={})
    with pytest.raises(ValueError, match="passive line has no shots"):
        passive.parts("1.mseed")


def test_the_true_window_is_a_perfect_mute_of_a_real_shot() -> None:
    for name in built().records:
        s = scored(name, 0)
        # The window holds 99 % of each trace's surface waves, and the mute removes every body
        # wave outside it.
        assert 0.99 <= s.surface_kept < 1.0
        assert s.other_removed == pytest.approx(1.0)


def test_no_mute_of_a_real_shot_keeps_everything_and_removes_nothing() -> None:
    for name in built().records:
        s = scored(name, None)
        assert s.surface_kept == pytest.approx(1.0) and s.other_removed == pytest.approx(0.0)


def test_a_narrower_mute_loses_surface_waves_and_a_wider_one_keeps_body_waves() -> None:
    for name in built().records:
        tight, true, wide = scored(name, -10), scored(name, 0), scored(name, 50)
        assert tight.surface_kept < true.surface_kept < wide.surface_kept <= 1.0
        # A narrower mute removes no less outside the window (what it also removes inside it is
        # not counted); a wider one keeps some of the body waves outside it.
        assert tight.other_removed == pytest.approx(1.0) == pytest.approx(true.other_removed)
        assert wide.other_removed < true.other_removed


def test_a_dead_trace_of_a_real_shot_is_left_out() -> None:
    line = built()
    alive = [i for i in range(SPEC.receivers) if i != DEAD]
    for name, raw in line.records.items():
        assert not raw[DEAD].any()
        surface, body = line.truth.parts(name)
        window = line.truth.surface_window(name)
        muted = window_mute(raw, window, 5)
        s = mute_score(raw, muted, surface, body, window, SPEC.sampling_hz)
        alone = mute_score(
            raw[alive], muted[alive], surface[alive], body[alive], window[alive], SPEC.sampling_hz
        )
        assert s.surface_kept < 1.0 and 0.0 < s.other_removed < 1.0  # neither perfect nor useless
        assert s.surface_kept == pytest.approx(alone.surface_kept, abs=1e-12)
        assert s.other_removed == pytest.approx(alone.other_removed, abs=1e-12)


# --- M0

FS = np.linspace(5, 50, 46)
TRUE = 200 + 1000 / FS


def test_m0_score_on_a_curve_5_percent_off() -> None:
    s = m0_score(FS, TRUE * 1.05, TRUE)
    # 1.05 * v / v - 1 is 0.05000000000000004 in floats: 5 % is within 5 %.
    assert s.median_error == pytest.approx(0.05) and s.within_5 == pytest.approx(1.0)


def test_m0_score_counts_far_off_points_in_the_share_but_not_the_median() -> None:
    off = np.full(FS.size, 1.01)
    off[:6] = 1.5  # 6 of 46 points far off
    s = m0_score(FS, TRUE * off, TRUE)
    assert s.median_error == pytest.approx(0.01)
    assert s.within_5 == pytest.approx(40 / 46)
    assert m0_score(FS, TRUE * 1.0501, TRUE).within_5 == 0.0  # just over is out


def test_m0_score_is_the_error_of_the_curve_over_the_truth_whichever_way_it_is_off() -> None:
    assert m0_score(FS, TRUE * 0.9, TRUE).median_error == pytest.approx(0.1)
    assert m0_score(FS, TRUE / 0.9, TRUE).median_error == pytest.approx(1 / 0.9 - 1)
    assert m0_score(FS, TRUE, TRUE) == M0Score(0.0, 1.0, 1.0)


def test_m0_score_leaves_out_the_points_where_either_curve_is_nan() -> None:
    vs, true = TRUE * 1.02, TRUE.copy()
    vs[:10] = NAN  # where nothing was picked
    true[40:] = NAN  # where the truth has no M0
    s = m0_score(FS, vs, true)  # 30 points left, all 2 % off
    assert s.median_error == pytest.approx(0.02) and s.within_5 == pytest.approx(1.0)
    wrong = vs.copy()
    wrong[10:30] = TRUE[10:30] * 2
    assert m0_score(FS, wrong, true).within_5 == pytest.approx(10 / 30)


def test_a_curve_picked_at_3_of_46_points_is_covered_at_3_of_46() -> None:
    # Right where it is picked, and picked almost nowhere: no error to show, so the error alone
    # would score it as a full curve. The share of the truth it covers does not.
    picked = [5, 20, 40]
    vs = np.full(FS.size, NAN)
    vs[picked] = TRUE[picked]
    s = m0_score(FS, vs, TRUE)
    assert s.median_error == 0.0 and s.within_5 == 1.0
    assert s.covered == pytest.approx(3 / 46)


def test_a_full_curve_is_covered_at_1_whatever_its_error() -> None:
    assert m0_score(FS, TRUE, TRUE).covered == 1.0
    assert m0_score(FS, TRUE * 1.5, TRUE).covered == 1.0  # covering is not being right


def test_an_infinite_pick_is_no_pick_neither_covered_nor_scored() -> None:
    # As a NaN: no velocity at that frequency. It is not counted as a point 100 % off.
    for no_pick in (math.inf, -math.inf, NAN):
        vs = TRUE * 1.02
        vs[3] = no_pick
        s = m0_score(FS, vs, TRUE)
        assert s.covered == pytest.approx(45 / 46)
        assert s.within_5 == 1.0 and s.median_error == pytest.approx(0.02)


def test_a_nan_in_the_truth_is_not_counted_against_the_curve() -> None:
    true = TRUE.copy()
    true[40:] = NAN  # no M0 on the last 6 of 46 points
    stopping = TRUE.copy()
    stopping[40:] = NAN  # the curve stops where the truth does
    assert m0_score(FS, stopping, true).covered == 1.0
    assert m0_score(FS, TRUE, true).covered == 1.0  # picked where there is no truth: no more
    skipping = stopping.copy()
    skipping[:10] = NAN  # skips 10 of the 40 points the truth has
    assert m0_score(FS, skipping, true).covered == pytest.approx(30 / 40)


def test_m0_score_with_no_point_left_has_no_error() -> None:
    # A curve that picked nothing: no error to give, and none of the truth covered.
    picked_nothing = m0_score(FS, np.full(FS.size, NAN), TRUE)
    assert math.isnan(picked_nothing.median_error) and math.isnan(picked_nothing.within_5)
    assert picked_nothing.covered == 0.0
    # No finite truth: nothing to score, and nothing to cover.
    for s in (m0_score(FS, TRUE, np.full(FS.size, NAN)), m0_score(FS[:0], FS[:0], FS[:0])):
        assert math.isnan(s.median_error) and math.isnan(s.within_5) and math.isnan(s.covered)


def test_m0_score_is_refused_curves_that_are_not_at_the_same_frequencies() -> None:
    for fs, vs, true in ((FS, TRUE[:-1], TRUE), (FS, TRUE, TRUE[:-1]), (FS[:-1], TRUE, TRUE)):
        with pytest.raises(ValueError, match="must be one shape"):
            m0_score(fs, vs, true)


def test_the_share_of_windows_within_5_percent_counts_their_median_errors() -> None:
    scores = [
        m0_score(FS, TRUE * 1.01, TRUE),
        m0_score(FS, TRUE * 1.05, TRUE),  # 5 % off, as the points are
        m0_score(FS, TRUE * 1.2, TRUE),
        m0_score(FS, TRUE * 0.7, TRUE),
    ]
    assert windows_within_5(scores) == pytest.approx(0.5)


def test_a_window_with_no_median_error_is_not_within_5_percent() -> None:
    # A window nothing was picked in is a miss, not a window left out.
    empty = m0_score(FS, np.full(FS.size, NAN), TRUE)
    assert windows_within_5([m0_score(FS, TRUE, TRUE), empty]) == pytest.approx(0.5)
    assert windows_within_5([empty]) == 0.0


def test_a_window_is_within_5_percent_by_the_points_its_curve_holds_whatever_it_covers() -> None:
    # Within 5 % says nothing of the stretches skipped: a step that must not reward skipping
    # reads each window's `covered` beside the share.
    picked = [5, 20, 40]
    vs = np.full(FS.size, NAN)
    vs[picked] = TRUE[picked]
    sparse = m0_score(FS, vs, TRUE)
    assert windows_within_5([sparse]) == 1.0
    assert sparse.covered == pytest.approx(3 / 46)


def test_the_share_of_no_windows_is_nan() -> None:
    assert math.isnan(windows_within_5([]))


# --- the window length


def test_length_ratio_is_1_for_the_best_length() -> None:
    assert length_ratio({9: 0.04, 13: 0.02, 17: 0.03}, chosen=13) == pytest.approx(1.0)
    assert length_ratio({9: 0.04, 13: 0.02}, chosen=9) == pytest.approx(2.0)


def test_length_ratio_when_the_best_error_is_zero() -> None:
    assert length_ratio({9: 0.0, 13: 0.02}, chosen=9) == 1.0
    assert length_ratio({9: 0.0, 13: 0.02}, chosen=13) == math.inf  # no ratio to an error of 0
    assert length_ratio({9: 0.0, 13: 0.0}, chosen=13) == 1.0  # as good as the best is the best
    assert length_ratio({9: 0.0}, chosen=9) == 1.0


def test_length_ratio_of_a_length_that_was_not_scored_is_refused_with_the_ones_that_were() -> None:
    with pytest.raises(ValueError, match=r"length 11.*9, 13, 17"):
        length_ratio({17: 0.03, 9: 0.04, 13: 0.02}, chosen=11)
    with pytest.raises(ValueError, match="length 9"):
        length_ratio({}, chosen=9)


def test_length_ratio_leaves_out_the_lengths_with_no_error() -> None:
    assert length_ratio({9: NAN, 13: 0.02, 17: 0.03}, chosen=17) == pytest.approx(1.5)
    assert math.isnan(length_ratio({9: NAN, 13: 0.02}, chosen=9))  # nothing to compare
    assert math.isnan(length_ratio({9: NAN}, chosen=9))


# --- the band and the grid

Kept = Callable[[tuple[float, float], np.ndarray], float]


def test_band_kept_counts_the_true_frequencies_inside() -> None:
    assert band_kept((10.0, 40.0), np.array([5.0, 10.0, 20.0, 40.0, 60.0])) == pytest.approx(0.6)


def test_grid_kept_counts_the_true_velocities_inside() -> None:
    inside = grid_kept((100.0, 400.0), np.array([80.0, 100.0, 250.0, 400.0, 450.0, 900.0]))
    assert inside == pytest.approx(0.5)
    assert grid_kept((100.0, 400.0), np.array([100.0, 250.0])) == 1.0
    assert grid_kept((100.0, 400.0), np.array([50.0, 450.0])) == 0.0


@pytest.mark.parametrize("kept", [band_kept, grid_kept])
def test_what_is_nan_in_the_truth_is_left_out_and_nothing_left_is_nan(kept: Kept) -> None:
    assert kept((10.0, 40.0), np.array([NAN, 20.0, 60.0, NAN])) == pytest.approx(0.5)
    for truth in (np.array([]), np.array([NAN, NAN])):
        assert math.isnan(kept((10.0, 40.0), truth))


@pytest.mark.parametrize("kept", [band_kept, grid_kept])
def test_a_range_must_run_from_low_to_high(kept: Kept) -> None:
    for backwards in ((40.0, 10.0), (NAN, 10.0), (10.0, NAN)):
        with pytest.raises(ValueError, match="low"):
            kept(backwards, np.array([20.0]))
    assert kept((20.0, 20.0), np.array([20.0, 21.0])) == pytest.approx(0.5)  # one value


# --- Vs

# 2 m at 200 m/s, 3 m at 300 m/s, then 500 m/s from 5 m down.
GROUND = Ground(
    thickness=(2.0, 3.0, 1000.0),
    vs=(200.0, 300.0, 500.0),
    vp=(500.0, 700.0, 1200.0),
    rho=(1800.0, 1900.0, 2000.0),
)
DEPTHS = np.arange(0.0, 10.0, 0.1)


def true_vs(depths: np.ndarray) -> np.ndarray:
    """GROUND's Vs at `depths`, an interface belonging to the layer below."""
    return np.where(depths < 2.0, 200.0, np.where(depths < 5.0, 300.0, 500.0))


def test_vs_score_is_the_median_error_of_the_model_down_to_the_informed_depth() -> None:
    truth = true_vs(DEPTHS)
    assert vs_score(DEPTHS, truth * 1.1, GROUND, 8.0) == pytest.approx(0.1)
    assert vs_score(DEPTHS, truth, GROUND, 8.0) == 0.0
    assert vs_score(DEPTHS, truth / 2, GROUND, 8.0) == pytest.approx(0.5)  # |0.5 - 1|


def test_vs_score_ignores_what_lies_deeper_than_the_informed_depth() -> None:
    depths = np.array([1.0, 3.0, 8.0, 9.0])
    model = true_vs(depths) * np.array([1.0, 1.0, 2.0, 2.0])  # twice the truth under 5 m
    assert vs_score(depths, model, GROUND, 5.0) == 0.0
    assert vs_score(depths, model, GROUND, 9.0) == pytest.approx(0.5)  # 0, 0, 1, 1


def test_vs_score_counts_the_informed_depth_itself() -> None:
    depths, model = np.array([1.0, 5.0]), np.array([200.0, 1000.0])  # 5 m: 500 m/s, not 1000
    assert vs_score(depths, model, GROUND, 5.0) == pytest.approx(0.5)  # 0 and 1: both counted
    assert vs_score(depths, model, GROUND, 4.99) == 0.0


def test_vs_score_is_the_median_not_the_mean() -> None:
    depths = np.array([1.0, 1.5, 3.0, 4.0, 4.5])
    model = true_vs(depths) * np.array([1.0, 1.0, 1.0, 1.0, 3.0])  # one depth far off
    assert vs_score(depths, model, GROUND, 5.0) == 0.0


def test_an_interface_belongs_to_the_layer_below() -> None:
    at_2, at_5 = np.array([2.0]), np.array([5.0])
    assert vs_score(at_2, np.array([300.0]), GROUND, 10.0) == 0.0  # not the 200 m/s above it
    assert vs_score(at_2, np.array([200.0]), GROUND, 10.0) == pytest.approx(1 / 3)
    assert vs_score(at_5, np.array([500.0]), GROUND, 10.0) == 0.0  # the half-space's
    assert vs_score(np.array([4.999]), np.array([300.0]), GROUND, 10.0) == 0.0


def test_vs_score_reads_the_half_space_at_any_depth_under_the_last_interface() -> None:
    depths = np.array([6.0, 50.0, 5000.0])  # the half-space's thickness is ignored
    assert vs_score(depths, np.array([500.0, 500.0, 500.0]), GROUND, 1e6) == 0.0


def test_vs_score_leaves_out_a_depth_where_the_model_has_no_vs() -> None:
    depths = np.array([1.0, 3.0, 4.0])
    assert vs_score(depths, np.array([NAN, 330.0, 330.0]), GROUND, 5.0) == pytest.approx(0.1)


def test_vs_score_with_no_depth_to_score_is_nan() -> None:
    depths, model = np.array([6.0, 7.0]), np.array([500.0, 500.0])
    assert math.isnan(vs_score(depths, model, GROUND, 5.0))  # all under the informed depth
    assert math.isnan(vs_score(depths[:0], model[:0], GROUND, 5.0))
    assert math.isnan(vs_score(depths, np.full(2, NAN), GROUND, 10.0))


def test_vs_score_is_refused_depths_and_a_model_that_do_not_fit_together() -> None:
    with pytest.raises(ValueError, match="one 1D shape"):
        vs_score(DEPTHS, np.ones(DEPTHS.size - 1), GROUND, 5.0)
    with pytest.raises(ValueError, match="one 1D shape"):
        vs_score(DEPTHS.reshape(2, -1), np.ones(DEPTHS.size), GROUND, 5.0)
    with pytest.raises(ValueError, match="one 1D shape"):  # the same shape, but not 1D
        vs_score(DEPTHS.reshape(2, -1), np.ones((2, DEPTHS.size // 2)), GROUND, 5.0)
    for bad in (np.array([-0.1, 1.0]), np.array([NAN, 1.0]), np.array([math.inf, 1.0])):
        with pytest.raises(ValueError, match="depths must be finite and >= 0"):
            vs_score(bad, np.array([200.0, 200.0]), GROUND, 5.0)


def test_the_truth_s_own_ground_sampled_every_tenth_of_a_metre_scores_zero() -> None:
    ground = built().truth.vs_at(10.0)
    depths = np.arange(0.0, 20.0, 0.1)

    def layer_vs(z: float) -> float:
        top = 0.0
        for thickness, vs in zip(ground.thickness[:-1], ground.vs[:-1], strict=True):
            if z < top + thickness:
                return vs
            top += thickness
        return ground.vs[-1]

    model = np.array([layer_vs(z) for z in depths.tolist()])
    assert len(set(model.tolist())) > 2  # a layered ground
    assert vs_score(depths, model, ground, 15.0) == 0.0
    assert vs_score(depths, model * 1.03, ground, 15.0) == pytest.approx(0.03)


@cache
def built_as(lateral: Lateral) -> SyntheticLine:
    """SPEC's line, its ground changing as `lateral` says."""
    return make_line(dataclasses.replace(SPEC, lateral=lateral))


def test_m0_change_is_the_spread_of_the_true_m0_under_the_windows() -> None:
    fs = np.array([15.0])
    unchanged = built()
    assert m0_change(unchanged.truth, unchanged.receiver_x, 5) == pytest.approx(1.0, abs=1e-9)
    for lateral in (Lateral.VARYING, Lateral.FAULT):
        line = built_as(lateral)
        x = line.receiver_x
        under = [line.truth.m0_under(x[i], x[i + 4], fs)[0] for i in range(x.size - 4)]
        change = m0_change(line.truth, x, 5)
        assert change == pytest.approx(max(under) / min(under), rel=1e-12)
        assert change >= max(under[0], under[-1]) / min(under[0], under[-1])
    assert math.isnan(m0_change(unchanged.truth, unchanged.receiver_x, 13))  # no window fits


# The yardstick's reading of an image (ridge_error), on images built with known ridges.

RIDGE_FS = np.linspace(10.0, 50.0, 41)
RIDGE_VS = np.linspace(100.0, 500.0, 401)
RIDGE_TRUE = 300.0 - 3.0 * RIDGE_FS  # m/s, the true M0
RIDGE_TRACES = 16  # a noise floor of 2/√16 = 0.5


def _image(*ridges: tuple[np.ndarray, float, np.ndarray | None]) -> WindowImage:
    """An image of `ridges` (each its velocities by frequency, height, and the frequencies it
    holds: None, all), 5 m/s wide, over a level 0.05."""
    values = np.full((RIDGE_FS.size, RIDGE_VS.size), 0.05)
    for velocity, height, where in ridges:
        held = np.ones(RIDGE_FS.size, bool) if where is None else where
        bump = height * np.exp(-(((RIDGE_VS[None, :] - velocity[:, None]) / 5.0) ** 2))
        values = np.where(held[:, None], np.maximum(values, bump), values)
    return WindowImage(RIDGE_FS, RIDGE_VS, values, RIDGE_TRACES)


def test_the_yardstick_reads_the_slowest_ridge_above_the_noise() -> None:
    half = RIDGE_FS < 30.0
    on_truth = (RIDGE_TRUE, 0.8, None)
    # A ridge on the truth: no error.
    assert ridge_error(_image(on_truth), RIDGE_TRUE, RIDGE_FS) == 0.0
    # A slower ridge above the noise floor over half the band: it is read there, an error of 1/2.
    slower = (RIDGE_TRUE - 60.0, 0.7, half)
    assert ridge_error(_image(on_truth, slower), RIDGE_TRUE, RIDGE_FS) == pytest.approx(half.mean())
    # The same slower ridge under the floor is not read.
    assert (
        ridge_error(_image(on_truth, (RIDGE_TRUE - 60.0, 0.3, half)), RIDGE_TRUE, RIDGE_FS) == 0.0
    )
    # No image: 1; no finite truth: NaN.
    assert ridge_error(None, RIDGE_TRUE, RIDGE_FS) == 1.0
    assert math.isnan(ridge_error(_image(on_truth), np.full(RIDGE_FS.size, np.nan), RIDGE_FS))


def test_the_yardstick_counts_only_the_frequencies_the_truth_holds() -> None:
    # The truth missing over the first third, the ridge only over the middle third: 1/2 of the
    # frequencies the truth holds are missed.
    first, middle = RIDGE_FS < 23.0, (RIDGE_FS >= 23.0) & (RIDGE_FS < 37.0)
    truth = np.where(first, np.nan, RIDGE_TRUE)
    error = ridge_error(_image((RIDGE_TRUE, 0.8, middle)), truth, RIDGE_FS)
    held = ~first
    assert error == pytest.approx(1 - (middle & held).sum() / held.sum())
