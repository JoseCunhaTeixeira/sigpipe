import os
from pathlib import Path

import pytest

from sigpipe.running import workers
from sigpipe.running.workers import THREAD_VARIABLES, core_count, memory_bytes, one_thread_each


def test_the_processes_started_after_run_one_thread_each(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    # A thread count set beforehand stays.
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    one_thread_each()

    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert all(os.environ[name] == "1" for name in THREAD_VARIABLES if name != "OMP_NUM_THREADS")


def _cgroup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **files: str) -> None:
    """This process in a cgroup (v2) of its own under `tmp_path`, holding `files` (cpu.max,
    memory.max)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "proc_cgroup").write_text("0::/service\n")
    folder = tmp_path / "cgroups" / "service"
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / name.replace("_", ".")).write_text(text)
    monkeypatch.setattr(workers, "CGROUP_FILE", tmp_path / "proc_cgroup")
    monkeypatch.setattr(workers, "CGROUPS_FOLDER", tmp_path / "cgroups")


def test_the_cores_are_those_the_cgroup_allows_where_fewer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)

    _cgroup(monkeypatch, tmp_path, cpu_max="800000 100000")
    assert core_count() == 8
    # Half a core's quota: one.
    _cgroup(monkeypatch, tmp_path / "half", cpu_max="50000 100000")
    assert core_count() == 1
    # No quota, or no cgroup at all: the cores it may run on.
    _cgroup(monkeypatch, tmp_path / "free", cpu_max="max 100000")
    assert core_count() == 12
    monkeypatch.setattr(workers, "CGROUP_FILE", tmp_path / "none")
    assert core_count() == 12


def test_the_memory_is_the_cgroup_s_limit_where_lower(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")

    _cgroup(monkeypatch, tmp_path, memory_max="1000000000")
    assert memory_bytes() == min(physical, 1_000_000_000)
    _cgroup(monkeypatch, tmp_path / "free", memory_max="max")
    assert memory_bytes() == physical


def test_a_limit_set_on_a_parent_cgroup_is_kept_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12)
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    # A service in a slice: the slice allows 2 cores and 1 GB, the service no less.
    (tmp_path / "proc_cgroup").write_text("0::/slice/service\n")
    for folder, cpu_max, memory_max in (
        ("slice", "200000 100000", "1000000000"),
        ("slice/service", "max 100000", "max"),
    ):
        (tmp_path / "cgroups" / folder).mkdir(parents=True)
        (tmp_path / "cgroups" / folder / "cpu.max").write_text(cpu_max)
        (tmp_path / "cgroups" / folder / "memory.max").write_text(memory_max)
    monkeypatch.setattr(workers, "CGROUP_FILE", tmp_path / "proc_cgroup")
    monkeypatch.setattr(workers, "CGROUPS_FOLDER", tmp_path / "cgroups")

    assert core_count() == 2
    assert memory_bytes() == min(physical, 1_000_000_000)
