import numpy as np

from sigpipe.objects.stream import Stream


def pad(
    stream: Stream,
    *,
    n: int,
    taper: int = 0,
) -> Stream:

    if n < 0:
        raise ValueError(f"n ({n}) must be non-negative")

    xt = stream.amplitudes.copy()

    if taper > 0:
        if taper > xt.shape[1]:
            raise ValueError(f"taper ({taper}) cannot exceed nt ({xt.shape[1]})")

        window = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper)))

        xt[:, -taper:] *= window

    xt = np.pad(
        xt,
        ((0, 0), (0, n)),
        mode="constant",
    )

    nt = xt.shape[1]

    ts = (
        np.arange(
            nt,
            dtype=np.float32,
        )
        / stream.sampling_frequency
    )

    if stream.times.size:
        ts += stream.times[0]

    return Stream(
        amplitudes=xt,
        times=ts,
        sampling_frequency=stream.sampling_frequency,
        acquisition=stream.acquisition,
    )
