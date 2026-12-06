from collections.abc import Iterator

from sigpipe.objects.model import Model


class Arrival(Model):
    label: str
    time: float
    amplitude: float
    residual_phase: float | None = None


class TraceArrivals(Model):
    arrivals: tuple[Arrival, ...] = ()

    def get(self, label: str) -> Arrival | None:
        for arrival in self.arrivals:
            if arrival.label == label:
                return arrival
        return None

    def __iter__(self) -> Iterator[Arrival]:  # pyright: ignore[reportIncompatibleMethodOverride]
        return iter(self.arrivals)

    def __len__(self) -> int:
        return len(self.arrivals)

    def __getitem__(self, item: int) -> Arrival:
        return self.arrivals[item]
