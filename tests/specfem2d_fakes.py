"""Stand-ins for SPECFEM2D's programs and for Docker, shared by the tests of SPECFEM2D's programs
and runs (sh scripts, so that they run on a PATH holding nothing else)."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from sigpipe.algorithms.forward.waveform.fullwave import programs
from sigpipe.algorithms.forward.waveform.fullwave.programs import (
    SPECFEM2D_COMMIT,
    SPECFEM2D_VERSION,
)

TESTED = {"version": SPECFEM2D_VERSION, "commit": SPECFEM2D_COMMIT, "cuda": False, "mpi": False}
# An image's labels as the install command writes them.
LABELS = {programs.VERSION_LABEL: SPECFEM2D_VERSION, programs.COMMIT_LABEL: SPECFEM2D_COMMIT}


def image_id(image: str) -> str:
    """The ID fake_docker gives `image` (without Docker's sha256: prefix)."""
    return hashlib.sha256(image.encode()).hexdigest()


def executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{text}\n")
    path.chmod(0o755)
    return path


def fake_programs(folder: Path, record: Mapping[str, object] | None = None) -> Path:
    """SPECFEM2D's two programs in `folder` (they do nothing), the install command's record
    beside it where given."""
    for program in programs.PROGRAMS:
        executable(folder / program, "exit 0")
    if record is not None:
        (folder.parent / programs.BUILD_RECORD).write_text(json.dumps(record))
    return folder


def fake_docker(
    folder: Path,
    images: dict[str, dict[str, str]],
    refusal: str = "",
    runs: Path | None = None,
) -> Path:
    """A docker in `folder` holding `images` (their labels; their IDs image_id's), saying
    `refusal` to any inspect if given (a daemon that does not answer), and logging what it is
    asked; an image inspected as Docker says it (an array of one, its Id, its Config.Labels); a
    container it runs (`docker run … --volume F:/run … IMAGE PROGRAM`) runs the program of that
    name in `runs`, in F, on a PATH of its own (the system's)."""
    inspected = {
        image: json.dumps([{"Id": f"sha256:{image_id(image)}", "Config": {"Labels": labels}}])
        for image, labels in images.items()
    }
    cases = "".join(f"    {image}) echo '{said}'; exit 0 ;;\n" for image, said in inspected.items())
    executable(
        folder / "docker",
        f'echo "$@" >> "{folder}/docker.log"\n'
        + (f'echo "{refusal}" >&2; exit 1\n' if refusal else "")
        + 'if [ "$1" = image ]; then\n  for last; do :; done\n  case "$last" in\n'
        + cases
        + '  esac\n  echo "Error: No such image: $last" >&2; exit 1\nfi\n'
        + (
            'if [ "$1" = run ]; then\n  for argument; do\n'
            '    case "$previous" in --volume) volume="${argument%:/run}" ;; esac\n'
            '    previous="$argument"\n  done\n'
            f'  cd "$volume" && PATH=/usr/bin:/bin exec "{runs}/$previous"\nfi\n'
            if runs is not None
            else ""
        )
        + "exit 0",
    )
    return folder
