"""A profile modeled (applications.profile.modeling.model_profile): its geometry, its records with
their noise and bad traces, what it drew, each option of the description reaching it, and a clean
profile; SPECFEM2D's runs the stub's (conftest's specfem_runs)."""

import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from described_profiles import (
    BASE,
    DURATION_S,
    FAULT,
    QUIET,
    RECEIVER_COUNT,
    SAMPLING_FREQUENCY_HZ,
    SPACING_M,
    changed,
    clean,
    clean_twin,
    level,
    modeled,
    record,
    rms,
)
from layered_grounds import SOFT

from sigpipe.algorithms.acquisition.receivers import row_positions_m
from sigpipe.algorithms.acquisition.shots import shot_positions_m as drawn_shot_positions_m
from sigpipe.algorithms.forward.waveform import noises
from sigpipe.algorithms.forward.waveform.noises import add_white_noise
from sigpipe.algorithms.forward.waveform.seeds import Draw, generator
from sigpipe.algorithms.grounds.sections.velocity import ground_grid
from sigpipe.applications.profile.modeling import (
    ColumnGround,
    ModeledProfile,
    ProfileNoise,
    Receivers,
    model_profile,
    receiver_positions_m,
    shot_positions_m,
    shot_times_s,
)
from sigpipe.objects.acquisition.acquisition import known_acquisition
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.ground import GridFile
from sigpipe.objects.records.stream import time_margin_s
from sigpipe.pipelines.steps.forward import FullWaveShots
from sigpipe.running.tasks import Stopped

pytestmark = pytest.mark.usefixtures("specfem_runs")

LENGTH_M = (RECEIVER_COUNT - 1) * SPACING_M


def sources_m(profile: ModeledProfile) -> dict[str, float]:
    """Each record's shot's position (m), as its acquisition has it."""
    return {
        name: known_acquisition(stream.acquisition).source.x_m
        for name, stream in profile.records.items()
    }


# The geometry.


def test_the_shots_are_drawn_from_the_descriptions_seed() -> None:
    for seed in range(4):
        description = changed(BASE, seed=seed, shots__every=4)
        rng = generator(seed, Draw.SHOTS)
        assert shot_positions_m(description) == drawn_shot_positions_m(
            receiver_positions_m(description.receivers), SPACING_M, 4, False, None, rng
        )
    profile = modeled(BASE)
    assert tuple(shot.position_m for shot in profile.drew.shots) == shot_positions_m(BASE)
    assert tuple(sources_m(profile).values()) == shot_positions_m(BASE)


def test_shots_every_adds_shots_at_the_receivers_inside_the_profile() -> None:
    profile = modeled(changed(BASE, shots__every=4))
    xs = [shot.position_m for shot in profile.drew.shots]
    assert list(profile.records) == ["1.mseed", "2.mseed", "3.mseed", "4.mseed"]
    assert [shot.record for shot in profile.drew.shots] == list(profile.records)
    assert xs == sorted(xs) and xs[0] < 0 and xs[-1] > LENGTH_M  # in order of x
    assert xs[1:3] == [4.0, 8.0]  # at receivers 4 and 8 (1 m apart); the 12th is not there
    assert sources_m(profile) == dict(zip(profile.records, xs, strict=True))


def test_ten_records_or_more_are_named_so_that_they_sort_in_the_order_of_their_shots() -> None:
    profile = modeled(changed(QUIET, shots__every=1, record__duration_s=0.25))  # 12 shots
    names = list(profile.records)
    assert names == [f"{i:02d}.mseed" for i in range(1, 13)]
    xs = list(sources_m(profile).values())
    assert xs == sorted(xs) and names == sorted(names)


def test_ninety_seven_records_sort_as_their_shots() -> None:
    profile = modeled(
        changed(
            BASE,
            receivers__count=96,
            receivers__spacing_m=0.5,
            shots__every=1,
            shots__between=True,
            record__duration_s=0.25,
        )
    )
    names = list(profile.records)
    assert len(names) == 97 and names[0] == "01.mseed" and names[-1] == "97.mseed"
    assert sorted(names) == names
    xs = list(sources_m(profile).values())
    assert xs == sorted(xs)


def test_given_shots_stand_where_given_at_their_times() -> None:
    given = changed(QUIET, shots__positions_m=(-3.0, 5.5, 14.0), shots__times_s=(0.0, 0.01, 0.002))
    profile = modeled(given)
    assert [(s.record, s.position_m, s.time_s) for s in profile.drew.shots] == [
        ("1.mseed", -3.0, 0.0),
        ("2.mseed", 5.5, 0.01),
        ("3.mseed", 14.0, 0.002),
    ]
    assert shot_positions_m(given) == (-3.0, 5.5, 14.0)
    assert sources_m(profile) == {"1.mseed": -3.0, "2.mseed": 5.5, "3.mseed": 14.0}


def test_a_modeled_record_runs_from_0_to_its_duration_as_a_read_record_says_it() -> None:
    # Its last sample at the duration drawn: a read record's duration_s (first sample to last)
    # says the length the profile was drawn with.
    for stream in modeled(BASE).records.values():
        assert stream.sample_count == round(DURATION_S * SAMPLING_FREQUENCY_HZ) + 1
        assert abs(stream.times_s[-1] - DURATION_S) <= time_margin_s(SAMPLING_FREQUENCY_HZ)


def test_a_profile_without_interior_shots_has_its_two_ends_only() -> None:
    assert len(modeled(BASE).records) == 2 and len(modeled(BASE).drew.shots) == 2


def test_the_receivers_stand_one_spacing_apart_from_zero() -> None:
    profile = modeled(BASE)
    assert receiver_positions_m(BASE.receivers) == row_positions_m(RECEIVER_COUNT, SPACING_M)
    for stream in profile.records.values():
        assert stream.amplitudes.shape[0] == RECEIVER_COUNT
        assert stream.sampling_frequency_hz == SAMPLING_FREQUENCY_HZ and stream.times_s[0] == 0.0
        assert [r.x_m for r in known_acquisition(stream.acquisition).receivers] == list(
            receiver_positions_m(BASE.receivers)
        )


def test_a_profile_on_uneven_receivers_has_each_receivers_trace_of_the_even_profile() -> None:
    # Clean, the shots placed: each trace of the uneven profile is the even profile's at the same x
    # (one ground the same all along: a record depends on the offset alone).
    uneven_m = (0.0, 1.0, 2.5, 4.0, 6.0, 7.0, 9.5, 12.0)
    even = clean_twin(
        changed(
            BASE, shots__positions_m=(-3.0, 15.0), receivers__count=25, receivers__spacing_m=0.5
        )
    )
    uneven = even.replace(receivers=Receivers(positions_m=uneven_m))
    on_uneven, reference = modeled(uneven), modeled(even)
    rows = [round(x / 0.5) for x in uneven_m]
    for name, stream in on_uneven.records.items():
        assert [r.x_m for r in known_acquisition(stream.acquisition).receivers] == list(uneven_m)
        expected = reference.records[name].amplitudes[rows]
        np.testing.assert_allclose(
            stream.amplitudes, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
        )


def test_a_profile_on_a_surface_stands_its_receivers_and_shots_on_it(tmp_path: Path) -> None:
    # A grid of two layers under a surface falling a twentieth along the profile from 1 m down.
    positions_m = np.arange(-30.0, 61.0)
    grid = ground_grid(SOFT, positions_m, 0.25, 20.0)
    surface_m = -1.0 - 0.05 * positions_m
    shear_velocities_m_per_s = np.where(
        grid.elevations_m[None, :] > surface_m[:, None], np.nan, grid.shear_velocities_m_per_s
    )
    grid.replace(
        shear_velocities_m_per_s=shear_velocities_m_per_s, ground_elevations_m=surface_m
    ).save(tmp_path / "grid.hdf5")
    profile = modeled(changed(QUIET, ground=GridFile(path=tmp_path / "grid.hdf5")))

    for name, stream in profile.records.items():
        source = known_acquisition(stream.acquisition).source
        assert (source.x_m, source.z_m) == pytest.approx(
            (sources_m(profile)[name], -1.0 - 0.05 * source.x_m)
        )
        heights_m = [receiver.z_m for receiver in known_acquisition(stream.acquisition).receivers]
        np.testing.assert_allclose(
            heights_m, -1.0 - 0.05 * np.array(receiver_positions_m(QUIET.receivers))
        )


def test_a_ground_that_changes_along_the_profile_is_run_shot_by_shot(
    specfem_runs: list[Any],
) -> None:
    profile = modeled(changed(QUIET, ground=FAULT))
    assert len(profile.records) == 2 and len(specfem_runs) >= 2  # a run a shot (plane strain)


# The trigger.


def test_trigger_error_puts_the_shot_after_zero() -> None:
    profile = modeled(
        changed(BASE, noise__min_trigger_error_s=0.01, noise__max_trigger_error_s=0.02)
    )
    times_s = [shot.time_s for shot in profile.drew.shots]
    assert all(0.01 <= time_s <= 0.02 for time_s in times_s)
    assert len(set(times_s)) == len(times_s)  # drawn from shot to shot
    assert tuple(times_s) == shot_times_s(profile.description)


def test_a_constant_trigger_error_and_none() -> None:
    constant = modeled(
        changed(
            BASE,
            noise__min_trigger_error_s=0.015,
            noise__max_trigger_error_s=0.015,
            shots__every=4,
        )
    )
    assert [shot.time_s for shot in constant.drew.shots] == [0.015] * 4
    none = modeled(changed(BASE, shots__every=4))
    assert [shot.time_s for shot in none.drew.shots] == [0.0] * 4


def test_nothing_of_a_shot_is_in_the_record_before_its_time() -> None:
    delay_s = 0.04
    profile = modeled(
        changed(QUIET, noise__min_trigger_error_s=delay_s, noise__max_trigger_error_s=delay_s)
    )
    for name in profile.records:
        xt = record(profile, name)
        before = xt[:, : round(delay_s * SAMPLING_FREQUENCY_HZ) - 1]
        assert np.abs(before).max() < 1e-6 * np.abs(xt).max()
        assert (
            np.abs(xt[:, round(delay_s * SAMPLING_FREQUENCY_HZ) + 5 :]).max()
            > 0.1 * np.abs(xt).max()
        )


# The noise. A record is float32: what the profile added is read to its float32 rounding.


def test_white_noise_is_set_by_the_records_level_at_the_descriptions_snr() -> None:
    for snr_db in (10.0, 20.0, 40.0):
        profile = modeled(changed(BASE, noise__snr_db=snr_db))
        for name in profile.records:
            noise = record(profile, name) - clean(profile, name)
            assert rms(noise) == pytest.approx(
                level(profile, name) * 10 ** (-snr_db / 20), rel=1e-5
            )


def test_a_profile_without_a_signal_to_noise_ratio_has_no_white_noise() -> None:
    profile = modeled(QUIET)
    assert QUIET.noise.snr_db is None
    for name in profile.records:
        np.testing.assert_array_equal(record(profile, name), clean(profile, name))


def test_white_noise_has_no_band() -> None:
    profile = modeled(changed(BASE, noise__snr_db=10.0))
    for name in profile.records:
        noise = record(profile, name) - clean(profile, name)
        power = np.abs(np.fft.rfft(noise, axis=1)) ** 2
        f = np.fft.rfftfreq(noise.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
        inside, above = power[:, f < 100.0].mean(), power[:, f > 150.0].mean()
        assert 0.7 < above / inside < 1.4  # flat to the Nyquist frequency (250 Hz)


def test_banded_noise_holds_its_power_inside_the_band_at_the_descriptions_snr() -> None:
    band_hz = (20.0, 60.0)
    profile = modeled(
        changed(
            BASE,
            noise__snr_db=10.0,
            noise__min_frequency_hz=band_hz[0],
            noise__max_frequency_hz=band_hz[1],
        )
    )
    for name in profile.records:
        noise = record(profile, name) - clean(profile, name)
        assert rms(noise) == pytest.approx(level(profile, name) * 10 ** (-10.0 / 20), rel=1e-5)
        power = np.abs(np.fft.rfft(noise, axis=1)) ** 2
        f = np.fft.rfftfreq(noise.shape[1], 1 / SAMPLING_FREQUENCY_HZ)
        assert power[:, (f < band_hz[0]) | (f > band_hz[1])].sum() < 1e-9 * power.sum()  # none out
        lower = power[:, (f >= 20.0) & (f < 40.0)].mean()
        upper = power[:, (f >= 40.0) & (f <= 60.0)].mean()
        assert 0.7 < upper / lower < 1.4  # flat inside it


@pytest.mark.parametrize(("min_frequency_hz", "max_frequency_hz"), [(None, None), (10.0, 40.0)])
def test_the_descriptions_noise_band_reaches_add_white_noise_with_the_sampling_frequency(
    monkeypatch: pytest.MonkeyPatch, min_frequency_hz: float | None, max_frequency_hz: float | None
) -> None:
    calls: list[tuple[float | None, float | None, float | None]] = []

    def spy(
        traces: np.ndarray,
        snr_db: float,
        rng: np.random.Generator,
        *,
        min_frequency_hz: float | None = None,
        max_frequency_hz: float | None = None,
        level: float | None = None,
        sampling_frequency_hz: float | None = None,
    ) -> np.ndarray:
        calls.append((min_frequency_hz, max_frequency_hz, sampling_frequency_hz))
        return add_white_noise(
            traces,
            snr_db,
            rng,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=max_frequency_hz,
            level=level,
            sampling_frequency_hz=sampling_frequency_hz,
        )

    monkeypatch.setattr(noises, "add_white_noise", spy)
    band = {
        "noise__min_frequency_hz": min_frequency_hz,
        "noise__max_frequency_hz": max_frequency_hz,
    }

    profile = model_profile(changed(BASE, **band), workers=1)

    assert calls == [(min_frequency_hz, max_frequency_hz, SAMPLING_FREQUENCY_HZ)] * len(
        profile.records
    )


def test_a_banded_profile_draws_the_rest_as_a_white_one_does() -> None:
    quiet = changed(
        QUIET,
        noise__snr_db=200.0,
        noise__burst_count=1,
        noise__spike_count=2,
        noise__min_frequency_hz=5.0,
        noise__max_frequency_hz=40.0,
    )
    banded = modeled(quiet)
    white = modeled(changed(quiet, noise__min_frequency_hz=None, noise__max_frequency_hz=None))
    for name in banded.records:  # the same bursts and spikes: only the 200 dB noise differs
        a, b = record(banded, name), record(white, name)
        np.testing.assert_allclose(a, b, atol=1e-6 * level(banded, name))
        assert not np.array_equal(a, b)


def test_every_record_gets_its_own_noise() -> None:
    profile = modeled(changed(BASE, noise__snr_db=10.0))
    a, b = (record(profile, name) - clean(profile, name) for name in profile.records)
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.02


def test_bursts_and_spikes_are_short_events_on_a_few_traces_of_each_record() -> None:
    profile = modeled(changed(QUIET, noise__burst_count=2, noise__spike_count=3, shots__every=4))
    plain = modeled(changed(QUIET, shots__every=4))
    for name in profile.records:
        extra = np.abs(record(profile, name) - clean(profile, name)) > 1e-4 * level(profile, name)
        assert extra.any()
        assert extra.any(axis=1).sum() <= 5 * (2 + 3)  # 2 to 5 neighbouring traces each
        assert extra.any(axis=0).sum() <= 2 * 32 + 3 * 1  # bursts 32 samples long, spikes 1
        quiet = np.abs(record(plain, name) - clean(plain, name)) > 1e-4 * level(plain, name)
        assert not quiet.any()


def test_spikes_are_one_sample_long() -> None:
    profile = modeled(changed(QUIET, noise__spike_count=2))
    for name in profile.records:
        extra = np.abs(record(profile, name) - clean(profile, name)) > 1e-4 * level(profile, name)
        assert 2 <= extra.sum() <= 2 * 5 and extra.any(axis=0).sum() <= 2  # one sample column each


# The bad traces.

BAD = (("dead", 2), ("reversed", 5), ("clipped", 8), ("ringing", 11))


def test_each_kind_of_bad_trace_is_what_its_name_says() -> None:
    profile = modeled(changed(QUIET, noise__bad_traces=BAD))
    others = [i for i in range(RECEIVER_COUNT) if i not in {2, 5, 8, 11}]
    for name in profile.records:
        xt, signal = record(profile, name), clean(profile, name)
        peak = np.abs(signal).max(axis=1)
        assert not xt[2].any()  # dead: zero
        np.testing.assert_allclose(xt[5], -signal[5], atol=1e-6 * peak[5])  # reversed
        flat = np.abs(xt[8]).max()
        assert 0.1 - 1e-6 <= flat / peak[8] <= 0.5 + 1e-6  # clipped at a fraction of its peak
        assert np.sum(np.abs(xt[8]) >= flat * (1 - 1e-7)) >= 3  # flat where it was cut
        ring = xt[11] - signal[11]  # ringing: a sine of 10 to 60 Hz, 0.3 to 1 times the peak
        hz = np.fft.rfftfreq(ring.size, 1 / SAMPLING_FREQUENCY_HZ)[
            np.abs(np.fft.rfft(ring)).argmax()
        ]
        assert 10.0 - 1.0 <= hz <= 60.0 + 1.0
        assert 0.3 - 1e-6 <= np.abs(ring).max() / peak[11] <= 1.0 + 1e-6
        np.testing.assert_allclose(xt[others], signal[others], atol=1e-6 * peak[others].min())


def test_a_bad_trace_is_the_same_receiver_with_the_same_defect_in_every_record() -> None:
    profile = modeled(changed(QUIET, noise__bad_traces=BAD))
    clips, rings = [], []
    for name in profile.records:
        xt, signal = record(profile, name), clean(profile, name)
        clips.append(np.abs(xt[8]).max() / np.abs(signal[8]).max())
        rings.append(np.abs(np.fft.rfft(xt[11] - signal[11])).argmax())
    assert clips[0] == pytest.approx(clips[1], rel=1e-6) and rings[0] == rings[1]
    assert all(not stream.amplitudes[2].any() for stream in profile.records.values())


def test_the_bad_traces_a_profile_drew_are_stated_in_the_order_they_are_applied() -> None:
    profile = modeled(changed(QUIET, noise__bad_traces=BAD))
    drawn = profile.drew.bad_traces
    assert [(defect.kind, defect.receiver_index) for defect in drawn] == [
        ("ringing", 11),
        ("reversed", 5),
        ("clipped", 8),
        ("dead", 2),
    ]
    clipped = next(defect for defect in drawn if defect.kind == "clipped")
    ringing = next(defect for defect in drawn if defect.kind == "ringing")
    assert clipped.fraction is not None and ringing.frequency_hz is not None
    assert 0.1 <= clipped.fraction <= 0.5 and 10.0 <= ringing.frequency_hz <= 60.0
    assert modeled(QUIET).drew.bad_traces == ()
    assert modeled(clean_twin(changed(QUIET, noise__bad_traces=BAD))).drew.bad_traces == ()


@pytest.mark.parametrize(
    "bad",
    [
        (("dead", 3), ("ringing", 3), ("clipped", 3), ("reversed", 3)),
        (("reversed", 3), ("clipped", 3), ("ringing", 3), ("dead", 3)),
    ],
)
def test_clipping_and_dead_come_last_whatever_the_order_listed(
    bad: tuple[tuple[str, int], ...],
) -> None:
    profile = modeled(changed(QUIET, noise__bad_traces=bad))
    assert all(
        not stream.amplitudes[3].any() for stream in profile.records.values()
    )  # dead is last of all


def test_a_trace_is_clipped_after_it_rings_and_turns_over() -> None:
    bad = (("clipped", 4), ("ringing", 4), ("reversed", 4))
    profile = modeled(changed(QUIET, noise__bad_traces=bad))
    for stream in profile.records.values():
        trace = stream.amplitudes[4]
        top = np.abs(trace).max()
        # Cut flat over its ringing and its reversal: the same level holds on both signs.
        assert np.sum(trace >= top * (1 - 1e-7)) >= 2 and np.sum(trace <= -top * (1 - 1e-7)) >= 2


def test_the_additive_noise_comes_before_the_defects() -> None:
    # Where a trace is dead, nothing of the noise or the bursts is left in it.
    profile = modeled(
        changed(
            BASE,
            noise__snr_db=10.0,
            noise__burst_count=3,
            noise__spike_count=3,
            noise__bad_traces=(("dead", 6), ("dead", 7)),
        )
    )
    assert all(not stream.amplitudes[6:8].any() for stream in profile.records.values())


# Determinism.

FULL = changed(
    BASE,
    shots__every=4,
    noise__burst_count=2,
    noise__spike_count=1,
    noise__bad_traces=(("clipped", 2), ("ringing", 6), ("dead", 9), ("reversed", 10)),
    noise__min_trigger_error_s=0.0,
    noise__max_trigger_error_s=0.01,
)


def test_a_description_and_its_seed_give_the_same_records_bit_for_bit() -> None:
    a = model_profile(FULL, workers=1)
    b = model_profile(FULL, workers=1)
    assert a.records.keys() == b.records.keys() and len(a.records) == 4
    assert all(np.array_equal(a.records[k].amplitudes, b.records[k].amplitudes) for k in a.records)
    assert a.drew == b.drew
    other = model_profile(changed(FULL, seed=FULL.seed + 1), workers=1)
    assert not np.array_equal(other.records["1.mseed"].amplitudes, a.records["1.mseed"].amplitudes)


# A profile modeled in a process of its own: its records' digest.
_DIGEST_SCRIPT = """
import hashlib, sys
sys.path.insert(0, sys.argv[2])
from conftest import stub_seismograms
from sigpipe.algorithms.forward.waveform.fullwave import shots
from sigpipe.applications.profile.modeling import ProfileDescription, model_profile
from sigpipe.running.tasks import threaded

shots.simulate = lambda runs, workers=1, on_progress=None, stop=None, on_frames=None: threaded(
    stub_seismograms, runs, 1, on_progress, stop
)
profile = model_profile(ProfileDescription.model_validate_json(sys.argv[1]), workers=1)
digest = hashlib.sha256()
for name, stream in profile.records.items():
    digest.update(name.encode() + stream.amplitudes.tobytes())
print(digest.hexdigest())
"""


def test_a_profile_is_the_same_bits_at_any_blas_thread_count() -> None:
    # BLAS splits a sum among its threads in an order that depends on how many: nothing that
    # feeds a record is a BLAS sum (numpy's own instead), so a description gives the same bits
    # under 1 thread and under 4: noise and all.
    tests_folder = str(Path(__file__).parents[2])
    runs = [
        subprocess.Popen(
            [sys.executable, "-c", _DIGEST_SCRIPT, FULL.model_dump_json(), tests_folder],
            env=os.environ | {"OPENBLAS_NUM_THREADS": str(n), "OMP_NUM_THREADS": str(n)},
            stdout=subprocess.PIPE,
            text=True,
        )
        for n in (1, 4)
    ]
    digests = [run.communicate(timeout=300)[0].strip() for run in runs]
    assert all(run.returncode == 0 for run in runs)
    assert len(digests[0]) == 64 and digests[0] == digests[1]


def test_a_profile_is_read_only() -> None:
    profile = modeled(BASE)
    with pytest.raises(ValueError, match="read-only"):
        profile.records["1.mseed"].amplitudes[0, 0] = 1.0


# A clean profile: the description's ground and shots without what the profile adds to its waves.

# Every disturbance a profile can carry: noise, bursts, spikes, bad traces and trigger errors.
NOISY = changed(
    BASE,
    shots__every=4,
    noise__burst_count=2,
    noise__spike_count=3,
    noise__bad_traces=(("dead", 5), ("clipped", 9)),
    noise__min_trigger_error_s=0.002,
    noise__max_trigger_error_s=0.02,
)


def test_a_clean_profile_has_its_descriptions_ground_and_shots() -> None:
    profile, twin = modeled(NOISY), modeled(clean_twin(NOISY))
    assert twin.description.noise.clean and not profile.description.noise.clean
    assert twin.description == changed(NOISY, noise__clean=True)
    assert [shot.position_m for shot in twin.drew.shots] == [
        shot.position_m for shot in profile.drew.shots
    ]
    assert list(twin.records) == list(profile.records)
    assert sources_m(twin) == sources_m(profile)


def test_a_clean_profile_holds_only_its_waves() -> None:
    profile, twin = modeled(NOISY), modeled(clean_twin(NOISY))
    assert any(shot.time_s != 0.0 for shot in profile.drew.shots)
    assert all(shot.time_s == 0.0 for shot in twin.drew.shots) and twin.drew.bad_traces == ()
    # Its records are the shots' own (FullWaveShots, each at time 0), what the profile adds not in
    # them.
    description = twin.description
    shots = FullWaveShots(
        ground=description.ground.column if isinstance(description.ground, ColumnGround) else SOFT,
        sampling_frequency_hz=description.record.sampling_frequency_hz,
        duration_s=description.record.duration_s,
        wavelet=description.source.wavelet,
        quality_factor=description.quality_factor,
        settings=description.specfem2d,
        shot_times_s=(0.0,) * len(twin.records),
        quantity=description.record.quantity,
    )
    own_records = shots.run([stream.acquisition for stream in twin.records.values()])  # pyright: ignore[reportArgumentType]
    # The receiver at a shot's point left out of its record (shots every 4: on receivers 4 and 8):
    # zeros in the profile's record, its drawn shot saying so.
    assert [shot.left_out_receiver_indices for shot in twin.drew.shots] == [(), (4,), (8,), ()]
    for stream, expected, shot in zip(
        twin.records.values(), own_records, twin.drew.shots, strict=True
    ):
        left_out = list(shot.left_out_receiver_indices)
        np.testing.assert_array_equal(
            np.delete(stream.amplitudes, left_out, axis=0), expected.amplitudes
        )
        assert not stream.amplitudes[left_out].any()
    assert not any(
        stream.amplitudes[list(shot.left_out_receiver_indices)].any()
        for stream, shot in zip(profile.records.values(), profile.drew.shots, strict=True)
    )  # whatever the profile adds
    # Whatever the profile adds to its waves, the clean profile is the same.
    quiet, loud = (
        modeled(clean_twin(changed(BASE, noise=noise)))
        for noise in (
            ProfileNoise(snr_db=60.0),
            ProfileNoise(snr_db=10.0, burst_count=2, spike_count=3, bad_traces=(("dead", 5),)),
        )
    )
    np.testing.assert_array_equal(
        quiet.records["1.mseed"].amplitudes, loud.records["1.mseed"].amplitudes
    )


def test_a_noise_draw_keeps_the_profile_and_draws_what_is_added_again() -> None:
    # The same shots, trigger errors and bad traces; the noise, bursts and spikes added to the
    # records drawn anew.
    profile, again = modeled(NOISY), modeled(changed(NOISY, noise__draw=1))
    assert again.drew == profile.drew
    assert sources_m(again) == sources_m(profile)
    for name, stream in profile.records.items():
        assert not np.array_equal(again.records[name].amplitudes, stream.amplitudes), name


# Each option of the description, set through it, reaches the profile: what the profile was modeled
# from first, the option's change, and what it changes in the profile.


def _noise(profile: ModeledProfile) -> np.ndarray:
    return record(profile, "1.mseed") - clean(profile, "1.mseed")


def _loud(profile: ModeledProfile) -> int:
    """The first record's samples over 1.5 levels off its waves: a burst's or a spike's."""
    return int((np.abs(_noise(profile)) > 1.5 * level(profile, "1.mseed")).sum())


def _in_band(profile: ModeledProfile, low_hz: float, high_hz: float) -> float:
    power = np.abs(np.fft.rfft(_noise(profile), axis=1)) ** 2
    f = np.fft.rfftfreq(
        power.shape[1] * 2 - 2, 1 / profile.records["1.mseed"].sampling_frequency_hz
    )
    return float(power[:, (f >= low_hz) & (f <= high_hz)].sum() / power.sum())


def _first(profile: ModeledProfile) -> np.ndarray:
    return profile.records["1.mseed"].amplitudes


type Reached = Callable[[ModeledProfile, ModeledProfile], bool]
# Each option: the profile it changes, its change, what it changes in the profile.
_PLACES: dict[str, tuple[dict[str, Any], dict[str, Any], Reached]] = {
    "receivers": (
        {},
        {"receivers__count": 14},
        lambda _, b: all(s.trace_count == 14 for s in b.records.values()),
    ),
    "spacing": (
        {},
        {"receivers__spacing_m": 1.5},
        lambda _, b: known_acquisition(b.records["1.mseed"].acquisition).receivers[1].x_m == 1.5,
    ),
    "sampling_frequency": (
        {},
        {"record__sampling_frequency_hz": 400.0},
        lambda _, b: all(s.sampling_frequency_hz == 400.0 for s in b.records.values()),
    ),
    "duration": (
        {},
        {"record__duration_s": 0.4},
        lambda _, b: all(s.sample_count == 201 for s in b.records.values()),
    ),
    "shots_every": (
        {},
        {"shots__every": 4},
        lambda a, b: len(a.records) == 2 and len(b.records) == 4,
    ),
    "noise_snr_db": (
        {},
        {"noise__snr_db": 10.0},
        lambda a, b: rms(_noise(b)) > 3 * rms(_noise(a)),
    ),
    "burst_count": ({}, {"noise__burst_count": 2}, lambda a, b: _loud(a) == 0 < _loud(b)),
    "spike_count": ({}, {"noise__spike_count": 2}, lambda a, b: _loud(a) == 0 < _loud(b)),
    "bad_traces": (
        {},
        {"noise__bad_traces": (("dead", 3),)},
        lambda a, b: bool(_first(a)[3].any()) and not _first(b)[3].any(),
    ),
    "trigger_error": (
        {},
        {"noise__min_trigger_error_s": 0.01, "noise__max_trigger_error_s": 0.02},
        lambda a, b: (
            {s.time_s for s in a.drew.shots} == {0.0}
            and all(0.01 <= s.time_s <= 0.02 for s in b.drew.shots)
        ),
    ),
    "seed": (
        {},
        {"seed": 2},
        lambda a, b: (
            [s.position_m for s in a.drew.shots] != [s.position_m for s in b.drew.shots]
            and not np.array_equal(_noise(a), _noise(b))
        ),
    ),
    "noise_band": (
        {},
        {"noise__min_frequency_hz": 20.0, "noise__max_frequency_hz": 60.0},
        lambda a, b: _in_band(a, 20.0, 60.0) < 0.5 < 0.999 < _in_band(b, 20.0, 60.0),
    ),
    "shots_between": (
        {},
        {"shots__between": True},
        lambda a, b: (
            all(s.position_m % 1.0 == 0.0 for s in a.drew.shots)
            and all(s.position_m % 1.0 == 0.5 for s in b.drew.shots)
        ),
    ),
    "clean": (
        {},
        {"noise__clean": True},
        lambda _, b: np.array_equal(_first(b), clean(b, "1.mseed").astype(np.float32)),
    ),
    "noise_draw": (
        {},
        {"noise__draw": 1},
        lambda a, b: (
            not np.array_equal(_first(a), _first(b))
            and np.array_equal(clean(a, "1.mseed"), clean(b, "1.mseed"))
        ),
    ),
}


@pytest.mark.parametrize("option", list(_PLACES))
def test_every_option_has_its_place(option: str) -> None:
    assert len(_PLACES) == 15
    before, change, reached = _PLACES[option]
    first = changed(BASE, **before)
    assert reached(modeled(first), modeled(changed(first, **change)))


def test_a_profile_records_its_quantity_the_displacements_derivative() -> None:
    # A clean profile's records in velocity are its records in displacement differentiated:
    # fourth-order differences, within 2 % of their peak, of waves whose band they hold at the
    # records' 500 Hz.
    description = changed(
        BASE, source__wavelet=BandWavelet(min_frequency_hz=4.0, max_frequency_hz=30.0)
    )
    displacement, velocity = (
        modeled(clean_twin(changed(description, record__quantity=quantity)))
        for quantity in ("displacement", "velocity")
    )
    for name, stream in displacement.records.items():
        xt = stream.amplitudes.astype(np.float64)
        derived = (
            (8 * (xt[:, 3:-1] - xt[:, 1:-3]) - (xt[:, 4:] - xt[:, :-4]))
            * SAMPLING_FREQUENCY_HZ
            / 12
        )
        inside = velocity.records[name].amplitudes[:, 2:-2]
        assert np.abs(inside - derived).max() <= 0.02 * np.abs(derived).max()


def test_the_profiles_progress_is_told_and_a_stop_is_heard() -> None:
    told: list[tuple[int, int]] = []
    model_profile(BASE, workers=1, on_progress=lambda done, total: told.append((done, total)))
    assert told[0] == (0, 1) and told[-1] == (1, 1)  # one ground: one run
    stop = threading.Event()
    stop.set()
    with pytest.raises(Stopped):
        model_profile(BASE, workers=1, stop=stop)
