"""A profile's random parts (algorithms.forward.waveform.seeds): each draws from a stream of its
own, the stream of the profile's seed keyed by the part (Draw) and its place, so that one part's
options never move another's draws."""

import numpy as np

from sigpipe.algorithms.forward.waveform.seeds import Draw, generator


def test_a_seed_and_a_key_give_the_same_draws_each_time() -> None:
    first = generator(7, Draw.NOISE, 3).standard_normal(5)

    np.testing.assert_array_equal(generator(7, Draw.NOISE, 3).standard_normal(5), first)


def test_each_part_and_each_place_draws_from_a_stream_of_its_own() -> None:
    draws = [
        generator(7, *key).standard_normal(5)
        for key in ((Draw.NOISE, 3), (Draw.NOISE, 4), (Draw.BURSTS, 3))
    ]
    draws.append(generator(8, Draw.NOISE, 3).standard_normal(5))

    for i, one in enumerate(draws):
        for other in draws[i + 1 :]:
            assert not np.array_equal(one, other)


def test_the_parts_keys_are_distinct() -> None:
    assert len({int(part) for part in Draw}) == len(Draw)
