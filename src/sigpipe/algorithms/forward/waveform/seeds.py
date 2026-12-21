"""A synthetic profile's random parts, each drawing from a stream of its own: the stream of the
profile's seed keyed by the part (Draw) and its place (a record's number), so that one part's
options never move another's draws."""

from enum import IntEnum

import numpy as np


class Draw(IntEnum):
    """The random parts of a profile, each its streams' key."""

    SHOTS = 1  # the end shots' places
    BAD_TRACES = 2  # the bad traces' parameters
    NOISE = 5  # each record's white noise
    BURSTS = 6  # each record's bursts
    SPIKES = 7  # each record's spikes
    TRIGGERS = 8  # the shots' trigger errors


def generator(seed: int, *key: int) -> np.random.Generator:
    """The stream of `seed` keyed by `key` (a Draw, then a record's number, ...)."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(map(int, key))))
