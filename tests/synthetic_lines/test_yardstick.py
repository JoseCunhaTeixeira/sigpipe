"""The yardstick of step 1 (sigpipe.synthetic.yardstick) on small lines: each length's error at
the xmids every length holds, the best single length, the best shot range and stacking at each
xmid, and code's choices scored against them."""

import dataclasses
from functools import cache
from pathlib import Path

import numpy as np

from sigpipe.synthetic import scoring
from sigpipe.synthetic.grounds import Family, Lateral
from sigpipe.synthetic.lines import LineSpec, clean_twin
from sigpipe.synthetic.passive import NoiseField
from sigpipe.synthetic.shots import ShotContent, Wavelet
from sigpipe.synthetic.yardstick import LineYardstick, code_score, yardstick

SHOTS = LineSpec(
    mode="active",
    family=Family.GRADIENT,
    lateral=Lateral.VARYING,
    water_table_m=None,
    receivers=24,
    spacing_m=2.0,
    sampling_hz=500.0,
    duration_s=1.0,
    shots_every=2,
    content=ShotContent(((0, 1.0, 1.0, 120.0),), 0.1, 0.0, 0.0, 0.0, 30.0),
    wavelet=Wavelet(5.0, 60.0),
    noise_snr_db=10.0,
    bursts=0,
    spikes=0,
    moving_source=0.0,
    bad_traces=(),
    trigger_error_s=(0.0, 0.0),
    field=None,
    seed=4,
)
SHORT = dataclasses.replace(SHOTS, receivers=16)
PASSIVE = dataclasses.replace(
    SHOTS,
    mode="passive",
    shots_every=None,
    duration_s=40.0,
    field=NoiseField(
        sources=30, distance_m=(80.0, 150.0), azimuth_spread_deg=40.0, azimuth_deg=0.0,
        band=(5.0, 50.0),
    ),
)  # fmt: skip


@cache
def measured(spec: LineSpec, scratch: Path) -> LineYardstick:
    return yardstick(spec, scratch, sample=2)


def test_the_best_length_is_the_least_mean_error(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    assert stick.lengths == (5, 7, 9, 11)  # up to half the line's 24 receivers
    means = {length: float(np.mean(errors)) for length, errors in stick.errors.items()}
    assert stick.best_length == min(means, key=lambda length: (means[length], length))
    assert all(len(errors) == len(stick.xmids) for errors in stick.errors.values())
    assert stick.sampled == 2
    assert scoring.length_ratio(means, stick.best_length) == 1.0
    # Each xmid's best range at the best length, with PAC's stacking and with the other one.
    for stacking in ("linear", "root"):
        assert len(stick.ranges[stacking]) == len(stick.xmids)
        assert all(0.0 <= choice.error <= 1.0 for choice in stick.ranges[stacking])


def test_a_short_line_takes_only_the_lengths_it_has(tmp_path: Path) -> None:
    assert measured(SHORT, tmp_path).lengths == (5, 7)


def test_a_passive_line_has_no_shot_range(tmp_path: Path) -> None:
    stick = measured(PASSIVE, tmp_path)
    assert stick.lengths == (5, 7, 9, 11) and stick.ranges == {}
    assert all(0.0 <= e <= 1.0 for errors in stick.errors.values() for e in errors)


def test_code_is_scored_against_the_best(tmp_path: Path) -> None:
    stick = measured(SHOTS, tmp_path)
    score = code_score(SHOTS, stick, tmp_path)
    assert score.length in stick.lengths and score.length_ratio >= 1.0
    assert len(score.range_ratios) == len(stick.xmids)
    assert all(ratio >= 1.0 or np.isnan(ratio) for ratio in score.range_ratios)


def test_the_clean_twin_is_scored_too(tmp_path: Path) -> None:
    twin = measured(clean_twin(SHOTS), tmp_path)
    line = measured(SHOTS, tmp_path)
    assert twin.lengths == line.lengths and twin.xmids == line.xmids
