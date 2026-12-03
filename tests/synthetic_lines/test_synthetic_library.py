"""The synthetic library (sigpipe.synthetic.library): its 260 seeded specs, drawn in the ranges the
plan gives and in the ones the module chooses where the plan is silent, and the smoke set drawn from
it."""

import dataclasses
import hashlib
import math
from collections import Counter
from enum import Enum
from functools import cache
from itertools import product
from typing import Any

import numpy as np
import pytest

from sigpipe.synthetic import library as library_module
from sigpipe.synthetic import shots
from sigpipe.synthetic.grounds import Family, Lateral
from sigpipe.synthetic.library import library, smoke
from sigpipe.synthetic.lines import BAD_KINDS, LineSpec, SyntheticLine, make_line
from sigpipe.synthetic.modes import GRID
from sigpipe.synthetic.passive import NoiseField
from sigpipe.synthetic.shots import ShotContent, Wavelet

SPECS = library()
ACTIVE = [s for s in SPECS if s.mode == "active"]
PASSIVE_ACTIVE = [s for s in SPECS if s.mode == "passive-active"]
PASSIVE = [s for s in SPECS if s.mode == "passive"]
SHOT_LINES = ACTIVE + PASSIVE_ACTIVE
MODES = ("active", "passive-active", "passive")


def length_m(spec: LineSpec) -> float:
    return (spec.receivers - 1) * spec.spacing_m


def interior_shots(spec: LineSpec) -> int:
    """The shots inside a line: at receivers shots_every, 2 shots_every, ... strictly inside it,
    or half a spacing before each of them and the last receiver (between receivers)."""
    every = spec.shots_every
    if every is None:
        return 0
    return len(range(every - 1 if spec.shots_between else every, spec.receivers - 1, every))


def angle_between(a: float, b: float) -> float:
    """The angle (degrees, 0 to 180) between two directions."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def estimated_s(spec: LineSpec) -> float:
    return library_module._estimated_s(spec)  # pyright: ignore[reportPrivateUsage]


def plain(value: object) -> bool:
    """Whether `value` is made of Python's own values (and enums) only, no numpy scalar."""
    if isinstance(value, tuple):
        return all(plain(item) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return all(plain(getattr(value, f.name)) for f in dataclasses.fields(value))
    return isinstance(value, Enum) or type(value).__module__ == "builtins"


# The set.


def test_library_is_fixed_and_covers_every_case() -> None:
    specs = library()
    assert specs == library() and len(specs) == 260
    assert {s.family for s in specs} == set(Family) and {s.lateral for s in specs} == set(Lateral)
    assert {s.mode for s in specs} == {"active", "passive-active", "passive"}
    assert any(s.content.air_wave > 0 for s in specs) and any(
        s.trigger_error_s != (0, 0) for s in specs
    )


def test_the_library_holds_180_active_40_passive_active_and_40_passive_lines() -> None:
    assert Counter(s.mode for s in SPECS) == {"active": 180, "passive-active": 40, "passive": 40}
    assert all((s.field is not None) == (s.mode == "passive") for s in SPECS)


def test_every_mode_holds_every_family_and_kind() -> None:
    cases = set(product(Family, Lateral))
    for mode in MODES:
        lines = [s for s in SPECS if s.mode == mode]
        assert {(s.family, s.lateral) for s in lines} == cases
        families = Counter(s.family for s in lines)
        assert max(families.values()) - min(families.values()) <= 1  # each family as often


def test_about_one_line_in_eight_is_unchanged() -> None:
    # The others vary along the line, alone or with a fault or a channel in it.
    assert 0.10 <= sum(s.lateral is Lateral.NONE for s in SPECS) / len(SPECS) <= 0.16
    varied = Counter(s.lateral for s in SPECS if s.lateral is not Lateral.NONE)
    assert set(varied) == {Lateral.VARYING, Lateral.FAULT, Lateral.CHANNEL}


def test_every_spec_is_a_line_of_its_own_made_of_python_values() -> None:
    assert len(set(SPECS)) == 260 and len({s.seed for s in SPECS}) == 260
    assert all(plain(spec) for spec in SPECS)


# The fingerprint.

# The sha256 of the specs' repr (every field of the 260, the enums by name): the library is a fixed
# set its scores are tracked on, so a change to its draws, from this module or from numpy's
# generator, must fail here and be pinned anew on purpose. Pinned under numpy PINNED_NUMPY, last
# when the library was redrawn with lines varying along them, shots between receivers on half
# of them and Q drawn per line.
FINGERPRINT = "98d8eae7c35888afa1e9096b2b5151495ef974b83af643228de00d9e13bf9b4e"
PINNED_NUMPY = "2.4.6"


def test_the_library_is_the_set_that_was_pinned() -> None:
    digest = hashlib.sha256(repr(SPECS).encode()).hexdigest()
    assert digest == FINGERPRINT, (
        f"The library's specs are not the pinned set (they hash to {digest}; numpy "
        f"{np.__version__} now, {PINNED_NUMPY} when pinned). A change to a range or to the order of "
        "the draws is deliberate: pin the new digest, and time the 260 lines again (the heaviest must "
        "stay under 3 minutes and 4 GB); one from a numpy upgrade means its generator's draws "
        "changed, and the set the scores are tracked on with them."
    )


# The geometry.


def test_the_geometry_is_drawn_in_the_plans_ranges() -> None:
    spacings, receivers, sampling = {0.5, 1, 1.5, 2, 3, 5}, {24, 48, 72, 96}, {500, 1000, 2000}
    assert {s.spacing_m for s in SPECS} == spacings
    assert {s.receivers for s in SPECS} == receivers
    assert {s.sampling_hz for s in SPECS} == sampling
    assert {s.sampling_hz for s in PASSIVE} <= {500, 1000}  # their band ends by 60 Hz
    for s in SPECS:
        low, high = (60, 300) if s.mode == "passive" else (1, 4)
        assert low <= s.duration_s <= high


def test_a_shot_record_is_long_enough_for_slow_waves_to_cross_the_line_where_4_s_allows() -> None:
    for s in SHOT_LINES:
        assert s.duration_s >= min(4.0, length_m(s) / 100.0)
    # ... and is no longer than it must be on the lines that are short.
    assert any(s.duration_s < 2.0 for s in SHOT_LINES) and any(
        s.duration_s == 4.0 for s in SHOT_LINES
    )


def test_shot_lines_are_shot_every_one_to_eight_spacings_half_between() -> None:
    assert {s.shots_every for s in SHOT_LINES} == {1, 2, 3, 4, 6, 8}
    assert all(s.shots_every is None and not s.shots_between for s in PASSIVE)
    assert 0.4 <= sum(s.shots_between for s in SHOT_LINES) / len(SHOT_LINES) <= 0.6
    for every in (1, 8):  # both placements at the densest and at the sparsest
        assert {s.shots_between for s in SHOT_LINES if s.shots_every == every} == {True, False}


def test_q_is_drawn_per_line_in_its_range() -> None:
    # Log-uniform, rounded to 0.1: from 10 to 60 on shot lines, from 30 to 60 on passive lines.
    shot_q = [s.content.q for s in SHOT_LINES]
    passive_q = [s.content.q for s in PASSIVE]
    assert all(10 <= q <= 60 and round(q, 1) == q for q in shot_q)
    assert all(30 <= q <= 60 and round(q, 1) == q for q in passive_q)
    assert min(shot_q) < 12 and max(shot_q) > 50 and len(set(shot_q)) > 100
    assert 0.4 < sum(q < math.sqrt(10 * 60) for q in shot_q) / len(shot_q) < 0.6  # log-uniform
    assert min(passive_q) < 35 and max(passive_q) > 55


# The content.


def test_the_content_is_drawn_in_the_plans_ranges() -> None:
    for s in SHOT_LINES:
        c = s.content
        assert 0.05 <= c.direct_p <= 0.8 and 0 <= c.head_waves <= 0.6
        assert 0 <= c.reflections <= 0.2 and 0 <= c.air_wave <= 0.5
    for attribute in ("head_waves", "reflections", "air_wave"):  # none on a line in four, about
        values = [getattr(s.content, attribute) for s in SHOT_LINES]
        assert 0.1 < values.count(0.0) / len(values) < 0.4 and max(values) > 0


def test_m0_is_excited_over_all_of_grid_and_m1_and_m2_over_high_bands_of_the_wavelet() -> None:
    for s in SHOT_LINES:
        m0, *higher = s.content.excitation
        assert m0 == (0, 1.0, float(GRID[0]), float(GRID[-1]))  # the wavelet alone shapes it
        modes = [mode for mode, *_ in higher]
        # No mode above M2: the modes' cache holds no more curves of the longest line.
        assert modes == sorted(set(modes)) and set(modes) <= {1, 2}
        for _, strength, low, high in higher:
            assert 0 < strength <= 1.2 and 0 < low < high <= s.wavelet.fmax
    for mode in (1, 2):
        strengths = [e[1] for s in SHOT_LINES for e in s.content.excitation if e[0] == mode]
        assert 0.4 * len(SHOT_LINES) < len(strengths) < 0.9 * len(SHOT_LINES)
        assert min(strengths) < 0.2 and max(strengths) > 1.0


def test_the_wavelet_and_the_record_fit_each_other() -> None:
    for s in SHOT_LINES:
        assert 2 <= s.wavelet.fmin <= 10 and 40 <= s.wavelet.fmax <= 66.6
        # Its top edge ends inside GRID, where the modes are known: the surface waves hold all
        # of it, and start at their arrival (see shots).
        assert s.wavelet.top_hz <= GRID[-1]
        receiver_x = np.arange(s.receivers) * s.spacing_m
        # The shot's own checks: the Nyquist frequency over the wavelet, an air wave's high pass.
        shots._check(
            receiver_x,
            -s.spacing_m,
            s.sampling_hz,
            s.duration_s,
            s.wavelet,
            s.content,
            0.0,
            None,
            1.0,
        )


def test_a_passive_line_s_content_is_m0_alone_and_holds_no_shot() -> None:
    # Its field's sources excite M0 and M1 whatever its content says: the content gives its Q.
    for s in PASSIVE:
        assert s.content.excitation == ((0, 1.0, float(GRID[0]), float(GRID[-1])),)
        assert (s.content.direct_p, s.content.head_waves) == (0.0, 0.0)
        assert (s.content.reflections, s.content.air_wave) == (0.0, 0.0)
        assert s.trigger_error_s == (0.0, 0.0)


# The noise.


def test_the_noise_is_drawn_in_the_plans_ranges() -> None:
    assert {s.noise_snr_db for s in SPECS} == {10, 20, 40}
    assert {s.bursts for s in SPECS} == {0, 1, 2, 3} and {s.spikes for s in SPECS} == {0, 1, 2, 3}
    assert {len(s.bad_traces) for s in SPECS} == {0, 1, 2, 3}
    assert {kind for s in SPECS for kind, _ in s.bad_traces} == set(BAD_KINDS)
    for s in SPECS:
        receivers = [receiver for _, receiver in s.bad_traces]
        assert len(set(receivers)) == len(receivers) and all(
            0 <= r < s.receivers for r in receivers
        )
        assert s.moving_source == 0 or 0.5 <= s.moving_source <= 3


def test_traffic_a_water_table_and_trigger_errors_come_on_a_line_in_four_four_and_three() -> None:
    assert 0.15 < sum(s.moving_source > 0 for s in SPECS) / len(SPECS) < 0.35
    assert 0.15 < sum(s.water_table_m is not None for s in SPECS) / len(SPECS) < 0.35
    assert 0.25 < sum(s.trigger_error_s != (0, 0) for s in SHOT_LINES) / len(SHOT_LINES) < 0.42


def test_noise_is_white_on_about_two_lines_in_three_and_band_limited_on_the_rest() -> None:
    banded = [s for s in SPECS if s.noise_band_hz is not None]
    assert 0.25 < len(banded) / len(SPECS) < 0.42
    for mode in MODES:  # both kinds in every mode
        noises = [s.noise_band_hz for s in SPECS if s.mode == mode]
        assert None in noises and any(band is not None for band in noises)
    for s in banded:
        assert s.noise_band_hz is not None
        low, high = s.noise_band_hz  # machinery, wind: a low edge of 1 to 20 Hz, 5 to 40 Hz wide
        assert 1 <= low <= 20 and 5 - 1e-9 <= high - low <= 40 + 1e-9 and high < s.sampling_hz / 2


def test_a_water_table_lies_1_to_10_m_down() -> None:
    depths = [s.water_table_m for s in SPECS if s.water_table_m is not None]
    assert depths and all(1 <= depth <= 10 for depth in depths)


def test_trigger_errors_are_1_to_20_ms_constant_or_varying_from_shot_to_shot() -> None:
    errors = [s.trigger_error_s for s in SHOT_LINES if s.trigger_error_s != (0, 0)]
    assert all(0.001 <= least <= most <= 0.020 for least, most in errors)
    assert any(least == most for least, most in errors) and any(
        least < most for least, most in errors
    )


# The passive fields.


def test_passive_fields_are_drawn_in_the_plans_ranges() -> None:
    fields = [s.field for s in PASSIVE if s.field is not None]
    assert len(fields) == 40
    assert all(50 <= f.sources <= 400 and 30 <= f.azimuth_spread_deg <= 360 for f in fields)
    assert max(f.sources for f in fields) > 200 and min(f.azimuth_spread_deg for f in fields) < 90
    for s in PASSIVE:
        assert s.field is not None
        low, high = s.field.band
        assert 1 <= low <= 5 and 20 <= high <= 60 and high < s.sampling_hz / 2
        assert float(GRID[0]) <= low < high <= float(GRID[-1])


def test_a_passive_field_lies_far_beyond_the_line() -> None:
    for s in PASSIVE:
        assert s.field is not None
        nearest, farthest = s.field.distance_m
        assert nearest >= max(100.0, length_m(s)) and 2 * nearest <= farthest <= 4 * nearest + 1


def test_every_passive_field_covers_the_lines_axis() -> None:
    """A field missing the axis shows c / cos(theta) in its correlations, not M0."""
    narrow = 0
    for s in PASSIVE:
        assert s.field is not None
        spread, azimuth = s.field.azimuth_spread_deg, s.field.azimuth_deg
        if spread < 180:
            narrow += 1
            nearest_end = min(angle_between(azimuth, 0.0), angle_between(azimuth, 180.0))
            assert nearest_end <= spread / 2
    assert narrow >= 5  # the test holds something


# The smoke set.


def test_smoke_set_is_a_subset() -> None:
    assert set(smoke()) <= set(library()) and len(smoke()) == 12


def test_the_smoke_set_covers_every_family_lateral_kind_mode_and_traffic_and_is_the_same() -> None:
    chosen = smoke()
    assert smoke() == chosen and len(set(chosen)) == 12
    assert {s.family for s in chosen} == set(Family)
    assert {s.lateral for s in chosen} == set(Lateral)
    assert {s.mode for s in chosen} == set(MODES)
    assert any(s.moving_source > 0 for s in chosen)  # a smoke line hears a vehicle


def test_the_smoke_set_covers_both_shot_placements() -> None:
    assert {s.shots_between for s in smoke() if s.mode != "passive"} == {True, False}


def test_the_smoke_lines_are_at_least_40_m_long() -> None:
    # An array of 11.5 m (the shortest) resolves no ridge below about 20 Hz.
    assert all(length_m(s) >= 40.0 for s in smoke())
    assert any(length_m(s) < 40.0 for s in SPECS)


def test_the_smoke_lines_are_light_and_come_in_the_librarys_order() -> None:
    chosen = smoke()
    assert all(estimated_s(s) < 3.0 for s in chosen)  # each makes in a few seconds
    assert [s for s in SPECS if s in chosen] == list(chosen)


# The smoke set, pinned: later steps' fast tests and the user's sheets are built on its lines, and
# smoke() picks them with a fitted cost model (_estimated_s) that a re-fit could move. Their
# indices in the library, and a digest of what make_line draws for them (the ground, the shots'
# places and times), which the specs' fingerprint does not pin: the ground is drawn again until
# surf96 finds M0 on it, and the shots are placed and timed inside make_line. The records' bytes
# are not pinned: they are not the same from one machine's floats to another's.
SMOKE_INDICES = [13, 21, 26, 51, 81, 134, 138, 163, 181, 194, 204, 243]
SMOKE_DRAWS = "bedf159b2f5d68b2f4d75bc5804915d2861519057f3783c89f268319d44a7ede"


@cache
def smoke_lines() -> tuple[SyntheticLine, ...]:
    return tuple(make_line(spec) for spec in smoke())


def test_the_smoke_set_is_the_set_that_was_pinned() -> None:
    indices = [SPECS.index(s) for s in smoke()]
    assert indices == SMOKE_INDICES, (
        f"smoke() picks other lines ({indices}): a change to the cost model or to the traits it "
        "covers is deliberate, and the sets later steps are built on move with it: pin them anew."
    )


def test_what_the_smoke_lines_draw_is_what_was_pinned() -> None:
    drawn = [
        (line.truth.line_ground, line.sources, line.truth.shot_times) for line in smoke_lines()
    ]
    digest = hashlib.sha256(repr(drawn).encode()).hexdigest()
    assert digest == SMOKE_DRAWS, (
        f"The smoke lines draw other grounds, shots or trigger errors (they hash to {digest}): a "
        "change to make_line's draws or to surf96's verdicts on the grounds moves them."
    )


def test_each_smoke_line_is_made_as_its_spec_says() -> None:
    for spec, line in zip(smoke(), smoke_lines(), strict=True):
        shot_records = 0 if spec.mode == "passive" else 2 + interior_shots(spec)
        assert len(line.records) == max(1, shot_records) and len(line.sources) == shot_records
        for xt in line.records.values():
            assert xt.shape == (spec.receivers, round(spec.duration_s * spec.sampling_hz))
            assert np.isfinite(xt).all()


# What a line costs to make.

# Heavy lines of the ranges: 96 receivers 5 m apart, 2 kHz, 4 s, M0 to M2 with every body wave, a
# gradient ground; timed four at a time once the core scanned every period, on threads. The
# estimate, fitted on the library's own times before that, is within a factor 2 of them.
HEAVY = LineSpec(
    mode="active",
    family=Family.GRADIENT,
    lateral=Lateral.VARYING,
    water_table_m=None,
    receivers=96,
    spacing_m=5.0,
    sampling_hz=2000.0,
    duration_s=4.0,
    shots_every=8,
    content=ShotContent(
        ((0, 1.0, 5.0, 80.0), (1, 0.8, 15.0, 70.0), (2, 0.6, 30.0, 80.0)), 0.5, 0.3, 0.1, 0.2
    ),
    wavelet=Wavelet(5.0, 80.0),
    noise_snr_db=20.0,
    bursts=2,
    spikes=1,
    moving_source=0.0,
    bad_traces=(),
    trigger_error_s=(0.0, 0.0),
    field=None,
    seed=1,
)
HEAVY_PASSIVE = dataclasses.replace(
    HEAVY,
    mode="passive",
    shots_every=None,
    duration_s=300.0,
    field=NoiseField(400, (500.0, 1500.0), 360.0, 0.0, (2.0, 60.0)),
)


def spec_of(base: LineSpec, **changes: Any) -> LineSpec:  # noqa: ANN401
    return dataclasses.replace(base, **changes)


@pytest.mark.parametrize(
    ("spec", "measured_s"),
    [
        (HEAVY, 42.2),  # a varying line of 13 shots
        (spec_of(HEAVY, shots_every=4), 55.6),  # of 25 shots
        (spec_of(HEAVY, lateral=Lateral.FAULT), 39.6),  # a varying line with a fault, of 13 shots
        (HEAVY_PASSIVE, 85.1),  # a passive line of 300 s from 400 sources over 2 to 60 Hz
    ],
)
def test_the_estimate_follows_the_times_measured_on_the_heaviest_lines_within_a_factor_of_2(
    spec: LineSpec, measured_s: float
) -> None:
    assert measured_s / 2 < estimated_s(spec) < measured_s * 2


def test_a_vehicle_a_mode_and_a_shot_each_cost_more() -> None:
    light = spec_of(HEAVY, receivers=24, shots_every=None, lateral=Lateral.NONE)
    assert estimated_s(spec_of(light, moving_source=1.0)) > estimated_s(light)
    assert estimated_s(spec_of(light, shots_every=4)) > estimated_s(light)
    only_m0 = ShotContent(((0, 1.0, 5.0, 80.0),), 0.5, 0.0, 0.0, 0.0)
    assert estimated_s(spec_of(light, content=only_m0)) < estimated_s(light)


def test_no_line_is_estimated_to_take_more_than_three_minutes_to_make() -> None:
    # The estimate falls short by up to 2.1 times on the heaviest lines (196 s measured for 95 s
    # estimated, four lines at a time): 100 s estimated is about three minutes.
    assert max(estimated_s(s) for s in SPECS) < 100.0
