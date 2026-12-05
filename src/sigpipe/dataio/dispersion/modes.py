"""A run's modes picked along its whole line together:
its windows' images labelled together (algorithms.picking.dispersion.lines), each window's
automatic curves built from its labels and saved beside the curves a person picked, which are
the labelling's anchors and stay as they are. A mode's points are resampled over wavelength piece
by piece, nothing drawn across a gap; each point's uncertainty is the Lorentzian of the window
that imaged it."""

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from sigpipe.algorithms.picking.dispersion.curve import lorentzian_uncertainty, resample_runs
from sigpipe.algorithms.picking.dispersion.lines import (
    HandCurves,
    LineRules,
    Verdict,
    WindowLabels,
    WindowSegments,
    label_line,
    mode_points,
    segments_of,
)
from sigpipe.base.dispersion_curve import DispersionCurve, DispersionCurvesImage, Mode
from sigpipe.dataio.dispersion.picks import load_curves, save_curves
from sigpipe.dataio.run import load_image, xmid_of
from sigpipe.dataio.run.origin import curve_origin, mark_auto

# The label the line's modes take: M0, M1, M2, as PAC's hand picks.
WAVE = "M"


def hand_curves(folder: Path, assistant_at: datetime | None) -> HandCurves:
    """The curves of window folder `folder` a person picked (sigpipe's origin rule, with the
    automatic picker's last pick of M0 at `assistant_at`), by mode number: the labelling's
    anchors."""
    return {
        curve.mode.number: (np.asarray(curve.fs, dtype=float), np.asarray(curve.vs, dtype=float))
        for curve in load_curves(folder) or ()
        if curve_origin(folder, curve.mode, assistant_at) == "hand"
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


def labels_said(labels: WindowLabels) -> dict[str, Any]:
    """What a window's labels say, as a record of its pick keeps them: each mode's band and its
    least margin (how much worse the best labelling giving one of its pieces another mode is), and
    the modes a person picked (the anchors)."""
    modes: dict[str, Any] = {}
    for segment, label, margin in zip(labels.segments, labels.labels, labels.margins, strict=True):
        if label is None:
            continue
        said = modes.setdefault(
            f"{WAVE}{label}", {"fmin": float(segment.fs[0]), "fmax": float(segment.fs[-1])}
        )
        said["fmin"] = round(min(said["fmin"], float(segment.fs[0])), 3)
        said["fmax"] = round(max(said["fmax"], float(segment.fs[-1])), 3)
        if margin is not None:
            said["margin"] = round(min(said.get("margin", margin), margin), 2)
    return {"modes": modes, "hand": sorted(f"{WAVE}{n}" for n in labels.hand)}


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
        rows = np.argmin(np.abs(np.asarray(image.fs, dtype=float)[None, :] - fs[:, None]), axis=1)
        curve = DispersionCurve(
            fs=fs,
            vs=vs,
            mode=Mode(wave=WAVE, number=number),
            acquisition=image.acquisition,
            vs_err=lorentzian_uncertainty(fs, vs, image.acquisition),
            type=image.type,
        )
        resampled = resample_runs(curve, rows, step=wavelength_step)
        if resampled.fs.size >= 2:
            curves.append(resampled)
    return curves


def save_modes(
    folder: Path, curves: Sequence[DispersionCurve], hand: Collection[Mode]
) -> list[Mode]:
    """`curves` saved as window folder `folder`'s automatic curves, in place of its earlier
    automatic ones, its curves of the modes in `hand` (a person's) kept as they are and never
    replaced; those modes marked picked automatically. The modes saved."""
    image = load_image(folder)
    kept = [curve for curve in load_curves(folder) or () if curve.mode in hand]
    made = [curve for curve in curves if curve.mode not in hand]
    every = sorted((*kept, *made), key=lambda curve: curve.mode.number)
    save_curves(
        folder, image, DispersionCurvesImage(dispersion_curves=tuple(every)) if every else None
    )
    modes = [curve.mode for curve in made]
    if modes:
        mark_auto(folder, modes)
    return modes
