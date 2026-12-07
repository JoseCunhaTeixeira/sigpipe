"""MASW windows built along a line: sliding sub-arrays of receivers, each with the records that
illuminate it, and the records and traces a run leaves out (their objects: sigpipe.objects.window)."""

from .building import Geometry, apply_exclusions, build_windows

__all__ = ["Geometry", "apply_exclusions", "build_windows"]
