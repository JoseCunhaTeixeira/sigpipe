from typing import Self

import numpy as np
from pydantic import field_validator, model_validator
from scipy.fft import next_fast_len
from scipy.signal import hilbert

from sigpipe.base.arrivals import TraceArrivals
from sigpipe.objects.acquisition import Acquisition
from sigpipe.objects.model import Float32Array, Float64Array, Model

from ._repr import array_repr


class Stream(Model):
    xt: Float32Array
    ts: Float64Array
    sampling_freq: float
    acquisition: Acquisition
    arrivals: tuple[TraceArrivals, ...] | None = None

    @field_validator("arrivals", mode="before")
    @classmethod
    def _trace_arrivals(cls, arrivals: object) -> object:
        if arrivals is not None:
            if not isinstance(arrivals, tuple):
                raise TypeError(
                    f"Expected tuple[TraceArrivals, ...], got {type(arrivals).__name__}"
                )
            if not all(isinstance(a, TraceArrivals) for a in arrivals):  # pyright: ignore[reportUnknownVariableType]
                raise TypeError("All arrivals must be TraceArrivals")
        return arrivals

    @model_validator(mode="after")
    def _shapes(self) -> Self:
        self.validate_shot_inputs()
        return self

    @property
    def nt(self) -> int:
        return int(self.ts.shape[0])

    @property
    def nx(self) -> int:
        return int(self.xt.shape[0])

    @property
    def xt_analytic(self) -> np.ndarray:
        npts = np.shape(self.xt)[1]
        nfft = next_fast_len(npts)
        return np.array(hilbert(self.xt, N=nfft, axis=1), np.complex64)[:, :npts]

    @property
    def xt_envelope(self) -> np.ndarray:
        return np.asarray(np.abs(self.xt_analytic), dtype=np.float32)

    @property
    def xt_phase(self) -> np.ndarray:
        return np.asarray(np.angle(self.xt_analytic), dtype=np.float32)

    def validate_shot_inputs(self) -> None:
        if self.xt.ndim != 2:
            raise ValueError(f"xt must be 2D, got {self.xt.ndim}")

        if self.ts.ndim != 1:
            raise ValueError(f"ts must be 1D, got {self.ts.ndim}")

        nx, nt = self.xt.shape

        if nt != self.ts.size:
            raise ValueError("nt and ts mismatch")

        if nx != len(self.acquisition.receivers) and not self.acquisition.is_unknown:
            raise ValueError("xt and receivers mismatch")

        if self.arrivals is not None and len(self.arrivals) != self.nx:
            raise ValueError(
                f"Expected {self.nx} arrivals (one per trace), got {len(self.arrivals)}"
            )

    def __repr__(self) -> str:
        return (
            f"Stream(xt={array_repr(self.xt)}, ts={array_repr(self.ts)}, "
            f"sampling_freq={self.sampling_freq!r}, acquisition={self.acquisition!r}, "
            f"arrivals={self.arrivals!r})"
        )
