"""The processes jobs run their work in: the cores and the memory this process may use (its
cgroup's limits where lower), and one thread each, so that a job's workers are the cores it
takes. Importable before numpy loads (nothing of sigpipe's is imported here)."""

import math
import os
from pathlib import Path

# This process's cgroup (v2) and where cgroups are, on Linux: a container's or a service's
# limits on its cores and memory.
CGROUP_FILE = Path("/proc/self/cgroup")
CGROUPS_FOLDER = Path("/sys/fs/cgroup")

# What starts threads of its own in a process: numpy's BLAS (OpenBLAS, MKL, Accelerate),
# OpenMP (numba, oneDNN), numexpr, TensorFlow's pools (the Silex models). Each reads its
# variable once, when it loads.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
)


def one_thread_each() -> None:
    """The processes started from now on run one thread each, unless the environment says
    otherwise. Measured on 12 cores: 2 inversion workers take 8 to 12 of them (the chains'
    processes, then numpy's BLAS threads), 2 petrophysical ones 7 (TensorFlow's pools); 2 each,
    with one thread each. A process reads it when it starts, and a library when it loads: call it
    before the first process pool (the processes of a forkserver started before keep its
    environment), and before numpy loads for this process to keep to one as well."""
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, "1")


def _cgroup_value(name: str) -> str | None:
    """This process's own cgroup's file `name` (cpu.max, memory.max), as text; None where there is
    none (no cgroup v2: macOS, Windows, an older Linux)."""
    try:
        path = next(
            line.removeprefix("0::")
            for line in CGROUP_FILE.read_text().splitlines()
            if line.startswith("0::")
        )
        return (CGROUPS_FOLDER / path.lstrip("/") / name).read_text().strip()
    except OSError, StopIteration:
        return None


def core_count() -> int | None:
    """The cores this process may use: those it may run on, fewer where its cgroup's quota allows
    fewer (a container started with --cpus); None where not known."""
    cores = os.process_cpu_count()
    quota, _, period = (_cgroup_value("cpu.max") or "max").partition(" ")
    # None on macOS and Windows, where typeshed says it may be.
    if quota != "max" and cores is not None:  # pyright: ignore[reportUnnecessaryComparison]
        cores = min(cores, max(1, math.ceil(int(quota) / int(period))))
    return cores


def memory_bytes() -> int | None:
    """The memory this process may use, bytes: the machine's physical memory, or its cgroup's
    limit where lower (a container started with --memory); None where neither is known."""
    try:
        physical: int | None = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, ValueError, OSError:  # no sysconf (Windows), or not this name
        physical = None
    limit = _cgroup_value("memory.max")
    known = [one for one in (physical, None if limit in (None, "max") else int(limit)) if one]
    return min(known) if known else None
