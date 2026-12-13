"""Where a record's waves arrive from its shot, as sigpipe.algorithms.records.cone finds it."""

from sigpipe.objects.model import Model, NonNegative, Positive


class Cone(Model):
    """The arrivals between two velocities from a shot at time zero: from `max_velocity_m_per_s`
    (m/s; None: from the record's start) to `min_velocity_m_per_s` (m/s; None: to its end),
    `pulse_duration_s` seconds kept after the slowest; what a Mute of these bounds keeps."""

    max_velocity_m_per_s: Positive | None
    min_velocity_m_per_s: Positive | None
    pulse_duration_s: NonNegative
