"""A check of what a model is given or builds (Check): what it checks, what it found, and
whether that holds."""

from sigpipe.objects.model import Model


class Check(Model):
    """A check of a drawing's grid or of a shot's meshes: what it checks (`name`), what it found,
    and whether that `holds`."""

    name: str
    found: str
    holds: bool
