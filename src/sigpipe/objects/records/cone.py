"""The surface waves' cone on a profile's shot gathers, as sigpipe.algorithms.records.cone finds
it."""

from sigpipe.objects.model import Model, Positive


class Cone(Model):
    """The surface waves' velocities across the profile, m/s: the slow and fast edges of the traces'
    envelope peaks (their lower and upper quartiles), their median (which a minority of fast
    arrivals, such as strong refractions, leaves where the surface waves are), and how many traces
    gave them."""

    min_velocity_m_per_s: Positive
    median_velocity_m_per_s: Positive
    max_velocity_m_per_s: Positive
    trace_count: int
