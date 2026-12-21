"""A small profile described (BASE) and modeled on the stub (conftest's specfem_runs), for the tests
of the profile's modeling: a description changed by `section__key` (`changed`), a profile modeled
once (`modeled`), its records and what it drew read as numbers, and a wavelet's file
(`pulse_rows`)."""

from typing import Any

import numpy as np
from layered_grounds import SOFT, STIFF
from specfem2d_settings import PLANE_STRAIN

from sigpipe.applications.profile.modeling import (
    ChangingGround,
    ColumnGround,
    ModeledProfile,
    ProfileDescription,
    ProfileNoise,
    Receivers,
    Recording,
    Shots,
    ShotSource,
    model_profile,
)
from sigpipe.objects.forward.wavelet import BandWavelet
from sigpipe.objects.grounds.ground import LateralChange, ProfileGround

RECEIVER_COUNT = 12
SPACING_M = 1.0
SAMPLING_FREQUENCY_HZ = 500.0
DURATION_S = 0.5
QUALITY_FACTOR = 30.0
WAVELET = BandWavelet(min_frequency_hz=4.0, max_frequency_hz=50.0)

BASE = ProfileDescription(
    ground=ColumnGround(column=SOFT),
    quality_factor=QUALITY_FACTOR,
    receivers=Receivers(count=RECEIVER_COUNT, spacing_m=SPACING_M),
    shots=Shots(),
    record=Recording(
        duration_s=DURATION_S, sampling_frequency_hz=SAMPLING_FREQUENCY_HZ, quantity="displacement"
    ),
    source=ShotSource(wavelet=WAVELET),
    noise=ProfileNoise(snr_db=20.0),
    specfem2d=PLANE_STRAIN,
    seed=1,
)
# No white noise: a record is its waves and what a test adds.
QUIET = BASE.replace(noise=BASE.noise.replace(snr_db=None))
# A ground that changes along the profile, a fault at x = 6 m (a plane-strain profile: one run a
# shot).
FAULT = ChangingGround(
    ground=ProfileGround(
        change=LateralChange.FAULT, left=SOFT, right=STIFF, change_start_m=6.0, change_end_m=6.0
    )
)


def pulse_rows() -> str:
    """A wavelet's file, its two columns: a Ricker of 25 Hz at 1 kHz, from 50 ms before its time
    zero."""
    times_s = np.arange(-50, 251) / 1_000.0
    amplitudes = (1 - 2 * (np.pi * 25.0 * times_s) ** 2) * np.exp(-((np.pi * 25.0 * times_s) ** 2))
    return "".join(
        f"{time_s!r} {amplitude!r}\n"
        for time_s, amplitude in zip(times_s.tolist(), amplitudes.tolist(), strict=True)
    )


def changed(description: ProfileDescription, **changes: Any) -> ProfileDescription:  # noqa: ANN401
    """`description` with `changes`, a section's key written section__key."""
    sections: dict[str, dict[str, Any]] = {}
    top: dict[str, Any] = {}
    for key, value in changes.items():
        section, _, name = key.partition("__")
        if name:
            sections.setdefault(section, {})[name] = value
        else:
            top[key] = value
    edited = {
        name: getattr(description, name).replace(**values) for name, values in sections.items()
    }
    return description.replace(**top, **edited)


_MODELED: dict[str, ModeledProfile] = {}


def modeled(description: ProfileDescription) -> ModeledProfile:
    """The profile of `description`, modeled once on the stub (a profile is read-only, and a
    description a value: its JSON its key, a column's arrays not hashing). The caller asks for the
    stub (conftest's specfem_runs)."""
    key = description.model_dump_json()
    if key not in _MODELED:
        _MODELED[key] = model_profile(description, workers=1)
    return _MODELED[key]


def clean_twin(description: ProfileDescription) -> ProfileDescription:
    """`description` made clean: what the profile adds to its waves left out."""
    return description.replace(noise=description.noise.replace(clean=True))


def record(profile: ModeledProfile, name: str) -> np.ndarray:
    """A record's traces, as float64."""
    return profile.records[name].amplitudes.astype(np.float64)


def level(profile: ModeledProfile, name: str) -> float:
    """The level the noise of a record is set by: the median trace's RMS of the record without it
    (the clean twin's, which `profile` must have)."""
    clean = modeled(clean_twin(profile.description)).records[name].amplitudes.astype(np.float64)
    return float(np.median(np.sqrt(np.mean(clean**2, axis=1))))


def clean(profile: ModeledProfile, name: str) -> np.ndarray:
    """A record's traces before anything is added to them: the clean twin's."""
    return modeled(clean_twin(profile.description)).records[name].amplitudes.astype(np.float64)


def rms(x: np.ndarray) -> float:
    """The root mean square of `x`."""
    return float(np.sqrt(np.mean(x**2)))
