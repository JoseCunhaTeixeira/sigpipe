"""A run's modes picked along its whole line together:
its windows' images labelled together (algorithms.picking.line), each window's
automatic curves built from its labels and saved beside the curves a person picked, which are
the labelling's anchors and stay as they are. A mode's points are resampled over wavelength piece
by piece, nothing drawn across a gap; each point's uncertainty is the Lorentzian of the window
that imaged it."""

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from sigpipe.algorithms.picking.line import (
    HandCurves,
    Verdict,
    WindowLabels,
    WindowSegments,
    label_line,
    mode_points,
    segments_of,
)
from sigpipe.algorithms.picking.peaks import curve_from_picks, resample_runs
from sigpipe.dataio.dispersion.picks import load_curves, save_curves
from sigpipe.dataio.run import load_image
from sigpipe.dataio.run.origin import curve_origin, mark_auto
from sigpipe.objects.dispersion import DispersionCurve, WaveType, mode_name
from sigpipe.objects.picking import LineRules
from sigpipe.pipelines.line.folder import xmid_of


def hand_curves(folder: Path, picked_at: datetime | None) -> HandCurves:
    """The curves of window folder `folder` a person picked (the origin rule, with an
    automatic picker's last pick of mode 0 at `picked_at`), by mode number: the labelling's
    anchors."""
    return {
        curve.mode: (
            curve.frequencies,
            curve.velocities,
        )
        for curve in load_curves(folder)
        if curve_origin(folder, wave_type=curve.wave_type, mode=curve.mode, picked_at=picked_at)
        == "hand"
    }


def label_run(
    folders: Sequence[Path],
    rules: LineRules,
    anchors: Mapping[str, HandCurves] | None = None,
    verdicts: Mapping[str, Sequence[Verdict]] | None = None,
) -> dict[str, WindowLabels]:
    """The labels of the windows in `folders` (in their order along the line), by folder name,
    labelled together: each one's hand curves its `anchors` (by folder name; else its curves a
    person picked as the origin rule reads them alone), and a review's `verdicts` on its
    pieces (by folder name)."""
    windows: list[WindowSegments] = []
    for folder in folders:
        hand = anchors[folder.name] if anchors is not None and folder.name in anchors else None
        windows.append(
            WindowSegments(
                xmid=xmid_of(folder.name),
                segments=tuple(segments_of(load_image(folder), rules)),
                hand=hand if hand is not None else hand_curves(folder, None),
                verdicts=tuple((verdicts or {}).get(folder.name, ())),
            )
        )
    labelled = label_line(windows, rules)
    return {folder.name: one for folder, one in zip(folders, labelled, strict=True)}


def labels_said(labels: WindowLabels, *, wave_type: WaveType) -> dict[str, Any]:
    """What a window's labels say, as a record of its pick keeps them: each mode's band and its
    least margin (how much worse the best labelling giving one of its pieces another mode is), and
    the modes a person picked (the anchors)."""
    modes: dict[str, Any] = {}
    for segment, label, margin in zip(labels.segments, labels.labels, labels.margins, strict=True):
        if label is None:
            continue
        said = modes.setdefault(
            mode_name(wave_type, label),
            {
                "min_frequency": float(segment.frequencies[0]),
                "max_frequency": float(segment.frequencies[-1]),
            },
        )
        said["min_frequency"] = round(min(said["min_frequency"], float(segment.frequencies[0])), 3)
        said["max_frequency"] = round(max(said["max_frequency"], float(segment.frequencies[-1])), 3)
        if margin is not None:
            said["margin"] = round(min(said.get("margin", margin), margin), 2)
    return {"modes": modes, "hand": [mode_name(wave_type, mode) for mode in sorted(labels.hand)]}


def mode_curves(
    folder: Path,
    labels: WindowLabels,
    wavelength_step: float,
    band: tuple[float | None, float | None] = (None, None),
    low_ends: Mapping[int, float] | None = None,
) -> list[DispersionCurve]:
    """The automatic curves of window folder `folder` from its `labels`: each mode its points
    within `band` (Hz, a bound None: none), a higher mode's within the band of a slower one too
    (where the labels compare it with one: past it, a person's to pick), each mode from its
    `low_ends` frequency up (by mode number, a review's: where its ridge holds), resampled over
    wavelength every `wavelength_step` metres piece by piece, each point's uncertainty from the
    window length that imaged it; none for a mode a person picked there."""
    image = load_image(folder)
    points = mode_points(labels)
    spans = {n: (float(fs.min()), float(fs.max())) for n, (fs, _) in points.items()}
    spans.update({n: (float(np.min(fs)), float(np.max(fs))) for n, (fs, _) in labels.hand.items()})
    curves: list[DispersionCurve] = []
    for number, (fs, vs) in points.items():
        if number in labels.hand:
            continue
        low, high = band
        if low_ends and number in low_ends:
            low = max(low_ends[number], low) if low is not None else low_ends[number]
        keep = np.zeros(fs.size, dtype=bool) if number > 0 else np.ones(fs.size, dtype=bool)
        for lower in range(number):
            if lower in spans:
                keep |= (fs >= spans[lower][0]) & (fs <= spans[lower][1])
        if low is not None:
            keep &= fs >= low
        if high is not None:
            keep &= fs <= high
        fs, vs = fs[keep], vs[keep]
        if fs.size < 2:
            continue
        rows = np.argmin(np.abs(image.frequencies[None, :] - fs[:, None]), axis=1)
        curve = curve_from_picks(image, fs, vs, number)
        resampled = resample_runs(curve, rows, step=wavelength_step)
        if resampled.frequencies.size >= 2:
            curves.append(resampled)
    return curves


def save_modes(folder: Path, curves: Sequence[DispersionCurve], hand: Collection[int]) -> list[int]:
    """`curves` saved as window folder `folder`'s automatic curves, in place of its earlier
    automatic ones, its curves of the modes in `hand` (a person's) kept as they are and never
    replaced; those modes marked picked automatically. The modes saved."""
    image = load_image(folder)
    kept = [curve for curve in load_curves(folder) if curve.mode in hand]
    made = [curve for curve in curves if curve.mode not in hand]
    save_curves(folder, image, (*kept, *made))
    modes = [curve.mode for curve in made]
    if modes:
        mark_auto(folder, wave_type=image.wave_type, modes=modes)
    return modes
