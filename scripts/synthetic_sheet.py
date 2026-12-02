"""A sheet for each smoke line of the synthetic library, to look at before anything is built on it.

    uv run --no-sync python scripts/synthetic_sheet.py <folder>

writes one PNG per line of `smoke()` into <folder> (made if it does not exist). A sheet holds:

- a header: the line's family and kind, its geometry, its shots (how many, at receivers or between
  them), Q, the modes, the noise and the defects;
- the Vs section along the line (x against depth, Vs in colour) and its water table;
- the true M0 along the line, a pseudo-section of the windows' middles against frequency: M0
  under each window of W receivers (W = max(5, min(12, receivers // 4))), sliding by one;
- one gather: the first record that hears the line's traffic, else the first end shot's, each
  trace to its own peak, with every trace's true surface-wave window and the arrivals the shot
  holds drawn over it, and under it the same cut after the last of those arrivals, so that the
  body waves are big enough to see; a passive line has no shots, so it shows its virtual shot
  instead, the correlations of each receiver with the first (the passive tests' method: the record
  cut into segments, each whitened in the field's band, correlated and stacked, both sides added);
- the images of the first, middle and last windows as PAC builds them (`build_windows` on the
  line's profile, written to a folder in ~/tmp): each the mean of its shots' phase-shift images (a
  passive line's: of its window's virtual shot), each frequency's row to its own peak, with the
  true M0 under the window dashed over it, and under it the mean image's peak at each frequency
  (a coherence, 0 to 1) against a shot's of noise alone, which says where it holds energy.

Body waves must show as separate arrivals, the surface waves inside their window, and the true M0
on each image's slowest ridge where it holds energy.
"""

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.masw.profiles import load_profile
from sigpipe.masw.windows.building import build_windows
from sigpipe.masw.windows.models import MASWParameters, MASWWindow
from sigpipe.masw.workspace import Folders
from sigpipe.synthetic.grounds import Lateral
from sigpipe.synthetic.library import library, smoke
from sigpipe.synthetic.lines import LineSpec, SyntheticLine, make_line, write_profile
from sigpipe.synthetic.modes import GRID
from sigpipe.synthetic.passive import M1_STRENGTH

FIGURE_INCHES = (19.0, 11.5)
DPI = 110
FONT_PT = 10.0
# A wiggle's peak reaches this many receiver spacings from its trace.
WIGGLE_SPACINGS = 1.0
# The gather is cut this much (and 0.05 s) after the last surface window ends; the early part of it
# this much (and 10 ms) after the last arrival.
LATE_SHARE = 1.3
EARLY_SHARE = 1.1
# An image's velocities: from this share of the slowest true M0 under its window to this share of
# the fastest (so that the higher modes above M0 show), and how many (on a log axis).
SLOWEST_SHARE = 0.7
FASTEST_SHARE = 2.0
VELOCITIES = 600
VELOCITY_TICKS = (50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 5000)
# The frequencies the true M0 and the images are drawn at, in the band.
FREQUENCIES = 160
# The Vs section's columns along the line and rows down to 1.25 times its deepest interface.
SECTION_COLUMNS = 240
SECTION_ROWS = 200
SECTION_DEPTH_SHARE = 1.25
# A passive record's segments (s), and its virtual shot's lags, shown to this many times the time
# the slowest M0 takes to cross the line.
SEGMENT_S = 2.0
LAG_SHARE = 1.5
# The kinds of arrival: what their names start with, their colour and their name in the legend.
ARRIVALS = (
    ("direct_p", "tab:red", "direct P"),
    ("head_p_", "tab:orange", "head P"),
    ("head_s_", "tab:green", "head S"),
    ("reflection_", "tab:blue", "reflection"),
    ("air", "tab:purple", "air wave"),
)
WINDOW_COLOR = "deeppink"
M0_COLOR = "dodgerblue"
WATER_COLOR = "tab:cyan"
# The images' windows: the first, the middle and the last, by these names.
WINDOW_NAMES = ("first", "middle", "last")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw a sheet for each smoke line of the synthetic library: its Vs section, "
        "its true M0 along it, a gather with its truth, and three windows' images with the true M0."
    )
    parser.add_argument("folder", type=Path, help="where the PNGs are written (made if missing)")
    folder: Path = parser.parse_args().folder.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    scratch = Path.home() / "tmp"
    scratch.mkdir(exist_ok=True)
    everything = library()
    specs = smoke()
    started = time.perf_counter()
    for number, spec in enumerate(specs, start=1):
        begun = time.perf_counter()
        profiles = Path(tempfile.mkdtemp(prefix="synthetic_sheet_", dir=scratch))
        try:
            sheet = draw_sheet(
                make_line(spec), everything.index(spec), number, len(specs), profiles
            )
        finally:
            shutil.rmtree(profiles)
        path = folder / f"{number:02d}_{spec.mode}_{spec.family.value}_{spec.lateral.value}.png"
        sheet.savefig(path, dpi=DPI)
        print(f"{path} ({time.perf_counter() - begun:.1f} s)")
    print(f"{time.perf_counter() - started:.1f} s in all")


def window_length(spec: LineSpec) -> int:
    """The receivers of a sheet's windows: a quarter of the line's, from 5 to 12."""
    return max(5, min(12, spec.receivers // 4))


def draw_sheet(
    line: SyntheticLine, library_index: int, number: int, of: int, scratch: Path
) -> Figure:
    """The sheet of `line`, the `number`th of `of` smoke lines and the `library_index`th of the
    library; its profile is written under `scratch`, for its windows."""
    spec = line.spec
    fig = Figure(figsize=FIGURE_INCHES, dpi=DPI)
    rows = fig.add_gridspec(
        2, 1, height_ratios=(1, 1.5), left=0.04, right=0.97, top=0.87, bottom=0.055, hspace=0.3
    )
    top = rows[0].subgridspec(1, 2, wspace=0.2)
    bottom = rows[1].subgridspec(1, 4, width_ratios=(1.2, 1, 1, 1), wspace=0.3)
    band = (spec.wavelet.fmin, spec.wavelet.fmax) if spec.field is None else spec.field.band
    low, high = max(band[0], float(GRID[0])), min(band[1], float(GRID[-1]))
    frequencies = np.linspace(low, high, FREQUENCIES)
    w = window_length(spec)
    windows = chosen_windows(line, w, scratch)

    draw_section(fig, fig.add_subplot(top[0]), line)
    draw_m0_section(fig, fig.add_subplot(top[1]), line, w, frequencies, windows)
    first_x, last_x = float(line.receiver_x[0]), float(line.receiver_x[-1])
    record = gathered(line)
    if spec.field is None:
        gather_grid = bottom[0].subgridspec(2, 1, height_ratios=(5, 3), hspace=0.14)
        full_ax = fig.add_subplot(gather_grid[0])
        early_ax = fig.add_subplot(gather_grid[1], sharex=full_ax)
        draw_shot_gather(full_ax, early_ax, line, record)
    else:
        m0 = line.truth.m0_under(first_x, last_x, frequencies)
        draw_virtual_shot(
            fig.add_subplot(bottom[0]),
            virtual_shot(line.records[record], spec.sampling_hz, band, SEGMENT_S),
            line.receiver_x - first_x,
            spec,
            min(SEGMENT_S, LAG_SHARE * (last_x - first_x) / float(np.nanmin(m0))),
        )
    slots = [bottom[i] for i in range(1, 4)]
    for slot, window, name in zip(slots, windows, WINDOW_NAMES, strict=True):
        image_grid = slot.subgridspec(2, 1, height_ratios=(6, 1), hspace=0.08)
        image_ax = fig.add_subplot(image_grid[0])
        peak_ax = fig.add_subplot(image_grid[1], sharex=image_ax)
        draw_window_image(image_ax, peak_ax, line, window, name, (low, high), frequencies)
    for ax in fig.axes:
        ax.tick_params(labelsize=FONT_PT - 1)
    title = f"Smoke line {number} of {of} (library line {library_index})"
    headline, *details = describe(line, title)
    fig.text(0.01, 0.988, headline, fontsize=FONT_PT + 3, weight="bold", va="top")
    fig.text(0.01, 0.958, "\n".join(details), fontsize=FONT_PT, va="top", linespacing=1.55)
    return fig


def chosen_windows(line: SyntheticLine, w: int, scratch: Path) -> list[MASWWindow]:
    """The first, middle and last windows of `w` receivers that PAC builds on the line's profile,
    written under `scratch` (its records' names are the line's)."""
    write_profile(line, scratch / "input" / "line")
    folders = Folders(input_dir=scratch / "input", output_dir=scratch / "output", workers=1)
    windows = build_windows(load_profile("line", folders), MASWParameters(length=w))
    if not windows:
        raise ValueError(f"No window of {w} receivers has a shot on {line.spec}")
    return [windows[0], windows[len(windows) // 2], windows[-1]]


def gathered(line: SyntheticLine) -> str:
    """The record a sheet draws: the first that hears the line's traffic, or else the first (the
    first end shot's, or the passive line's only one)."""
    return min(line.truth.traffic, default=next(iter(line.records)))


def describe(line: SyntheticLine, name: str) -> list[str]:
    """What the line holds, as lines of text: the first `name` and its ground, then its geometry,
    its content, its noise and defects."""
    spec = line.spec
    change = line.truth.line_ground
    where = {
        Lateral.NONE: "no lateral change",
        Lateral.VARYING: "varying along the line",
        Lateral.FAULT: f"varying, a fault at x = {change.x0:.0f} m",
        Lateral.CHANNEL: f"varying, a channel from x = {change.x0:.0f} to {change.x1:.0f} m",
    }[spec.lateral]
    water = "dry" if spec.water_table_m is None else f"water table {spec.water_table_m:g} m down"
    headline = f"{name}: {spec.mode}, {spec.family.value} ground, {where}, {water}"
    geometry = (
        f"{spec.receivers} receivers every {spec.spacing_m:g} m ({line.receiver_x[-1]:g} m), "
        f"{spec.sampling_hz:g} Hz, {spec.duration_s:g} s"
    )
    if spec.field is None:
        placed = "between receivers" if spec.shots_between else "at receivers"
        every = "" if spec.shots_every is None else f", every {spec.shots_every} receivers"
        geometry += (
            f"; {len(line.sources)} shots {placed}{every}, from x = "
            f"{min(line.sources.values()):g} to {max(line.sources.values()):g} m (the gather's: "
            f"x = {line.sources[gathered(line)]:g} m); windows of {window_length(spec)} receivers"
        )
        content = (
            f"Q {spec.content.q:g}; modes {modes(spec)}; wavelet {spec.wavelet.fmin:g} to "
            f"{spec.wavelet.fmax:g} Hz; "
            f"direct P {strength(spec.content.direct_p)}, head waves "
            f"{strength(spec.content.head_waves)}, reflections "
            f"{strength(spec.content.reflections)}, air wave {strength(spec.content.air_wave)}"
        )
    else:
        field = spec.field
        geometry += (
            f"; virtual shot: {SEGMENT_S:g} s segments whitened in {field.band[0]:g} to "
            f"{field.band[1]:g} Hz, each receiver correlated with the first, stacked, both sides "
            "added"
        )
        geometry += f"; windows of {window_length(spec)} receivers"
        content = (
            f"Q {spec.content.q:g}; M0 and M1 ({M1_STRENGTH:g} of M0's at every source); "
            f"{field.sources} noise sources "
            f"{field.distance_m[0]:g} to {field.distance_m[1]:g} m away, over "
            f"{field.azimuth_spread_deg:g} degrees around {field.azimuth_deg:g} (0: beyond the end "
            "of the line)"
        )
    band = spec.noise_band_hz
    noise = f"noise {spec.noise_snr_db:g} dB under the signal, " + (
        "white" if band is None else f"in {band[0]:g} to {band[1]:g} Hz"
    )
    heard = ", ".join(sorted(line.truth.traffic))
    traffic = (
        "no traffic"
        if spec.moving_source == 0
        else f"traffic {spec.moving_source:g} (heard in {heard})"
    )
    bad = (
        ", ".join(
            f"{kind} at x = {line.receiver_x[receiver]:g} m" for kind, receiver in spec.bad_traces
        )
        or "none"
    )
    defects = (
        f"{noise}; {spec.bursts} bursts, {spec.spikes} spikes; {traffic}; "
        f"bad traces: {bad}; trigger error {trigger(spec)}"
    )
    return [headline, geometry, content, defects]


def modes(spec: LineSpec) -> str:
    """The modes a shot excites, each with its strength and band (M0's is all of the grid's)."""
    return ", ".join(
        f"M{mode}" if mode == 0 else f"M{mode} {level:g} in {low:g} to {high:g} Hz"
        for mode, level, low, high in spec.content.excitation
    )


def strength(level: float) -> str:
    return "none" if level == 0 else f"{level:g}"


def trigger(spec: LineSpec) -> str:
    least, most = spec.trigger_error_s
    if most == 0:
        return "none"
    if least == most:
        return f"{least * 1e3:g} ms (constant)"
    return f"{least * 1e3:g} to {most * 1e3:g} ms (varying)"


def draw_section(fig: Figure, ax: Axes, line: SyntheticLine) -> None:
    """Vs along the line, x against depth (to 1.25 times its deepest interface), and its water
    table."""
    xs = np.linspace(0.0, float(line.receiver_x[-1]), SECTION_COLUMNS)
    grounds = [line.truth.vs_at(float(x)) for x in xs]
    bottom = SECTION_DEPTH_SHARE * max(sum(ground.thickness[:-1]) for ground in grounds)
    depths = np.linspace(0.0, bottom, SECTION_ROWS)
    vs = np.empty((depths.size, xs.size))
    for column, ground in enumerate(grounds):
        layer = np.searchsorted(np.cumsum(ground.thickness[:-1]), depths, side="right")
        vs[:, column] = np.asarray(ground.vs)[layer]
    mesh = ax.pcolormesh(xs, depths, vs, cmap="viridis_r", shading="nearest")
    fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.035).set_label("Vs [m/s]", fontsize=FONT_PT)
    water = line.spec.water_table_m
    if water is not None:
        ax.axhline(water, color=WATER_COLOR, linestyle="--", linewidth=1.3)
        ax.text(
            0.99,
            water,
            "water table",
            color=WATER_COLOR,
            fontsize=FONT_PT - 1,
            ha="right",
            va="bottom",
            transform=ax.get_yaxis_transform(),
        )
    ax.set_ylim(bottom, 0)
    ax.set_xlabel("x [m]", fontsize=FONT_PT)
    ax.set_ylabel("Depth [m]", fontsize=FONT_PT)
    ax.set_title("Vs along the line", fontsize=FONT_PT + 1)


def draw_m0_section(
    fig: Figure,
    ax: Axes,
    line: SyntheticLine,
    w: int,
    frequencies: np.ndarray,
    windows: list[MASWWindow],
) -> None:
    """The true M0 under each window of `w` receivers sliding by one, its middle against
    frequency, and the middles of the windows imaged."""
    x = line.receiver_x
    middles = (x[: x.size - w + 1] + x[w - 1 :]) / 2
    m0 = np.array(
        [
            line.truth.m0_under(float(x[i]), float(x[i + w - 1]), frequencies)
            for i in range(x.size - w + 1)
        ]
    )
    mesh = ax.pcolormesh(middles, frequencies, m0.T, cmap="viridis_r", shading="nearest")
    fig.colorbar(mesh, ax=ax, pad=0.01, fraction=0.035).set_label("true M0 [m/s]", fontsize=FONT_PT)
    for window, name in zip(windows, WINDOW_NAMES, strict=True):
        ax.axvline(window.xmid, color="white", linestyle=":", linewidth=1.2)
        ax.text(
            window.xmid,
            0.98,
            name,
            color="white",
            fontsize=FONT_PT - 2,
            ha="center",
            va="top",
            transform=ax.get_xaxis_transform(),
            bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 1.5},
        )
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_xlabel(f"Middle of the window of {w} receivers [m]", fontsize=FONT_PT)
    ax.set_ylabel("Frequency [Hz]", fontsize=FONT_PT)
    ax.set_title("True M0 along the line", fontsize=FONT_PT + 1)


def draw_shot_gather(full_ax: Axes, early_ax: Axes, line: SyntheticLine, record: str) -> None:
    """The traces of `record` with each trace's true surface-wave window and the arrivals the shot
    holds: the gather cut a little after its last window ends, and again after its last arrival."""
    spec, truth, x = line.spec, line.truth, line.receiver_x
    window = truth.surface_window(record)
    arrivals: list[tuple[str, str, np.ndarray]] = []  # (legend name, colour, onsets)
    for name, onset in truth.arrivals(record).items():  # the arrivals the record holds
        _, color, label = next(kind for kind in ARRIVALS if name.startswith(kind[0]))
        if np.isfinite(onset).any():  # a head wave past no receiver's critical distance is not
            arrivals.append((label, color, onset))
    full_end = min(spec.duration_s, LATE_SHARE * float(np.nanmax(window[:, 1])) + 0.05)
    last = max((float(np.nanmax(onset)) for _, _, onset in arrivals), default=full_end)
    early_end = min(full_end, EARLY_SHARE * last + 0.01)
    for ax, end in ((full_ax, full_end), (early_ax, early_end)):
        t = np.arange(round(end * spec.sampling_hz)) / spec.sampling_hz
        wiggles(ax, x, t, line.records[record][:, : t.size])
        legend = ax is full_ax
        for edge, name in enumerate(("surface-wave window", None)):
            ax.plot(
                x,
                window[:, edge],
                color=WINDOW_COLOR,
                linestyle="--",
                linewidth=1.3,
                label=name if legend else None,
            )
        shown: set[str] = set()
        for label, color, onset in arrivals:
            ax.plot(
                x,
                onset,
                color=color,
                linewidth=0.8,
                alpha=0.8,
                marker="o",
                markersize=1.8,
                markeredgewidth=0,
                label=label if legend and label not in shown else None,
            )
            shown.add(label)
        ax.set_ylim(end, 0)
        ax.set_ylabel("Time [s]", fontsize=FONT_PT)
    full_ax.set_xlim(x[0] - 1.5 * spec.spacing_m, x[-1] + 1.5 * spec.spacing_m)
    full_ax.tick_params(labelbottom=False)
    full_ax.set_title(
        f"Shot gather, each trace to its own peak (the record lasts {spec.duration_s:g} s)",
        fontsize=FONT_PT + 1,
    )
    full_ax.legend(fontsize=FONT_PT - 2, loc="lower right", framealpha=0.9)
    early_ax.set_title(
        "The same to the last arrival, each trace to its own peak there", fontsize=FONT_PT
    )
    early_ax.set_xlabel(
        f"Receiver x [m] (the shot at x = {line.sources[record]:g} m, "
        f"{truth.shot_time(record) * 1e3:.1f} ms into the record)",
        fontsize=FONT_PT,
    )


def draw_virtual_shot(
    ax: Axes, correlations: np.ndarray, offsets: np.ndarray, spec: LineSpec, lag_s: float
) -> None:
    """The correlations of every receiver with the first, to the lag `lag_s`."""
    lags = np.arange(correlations.shape[1]) / spec.sampling_hz
    shown = lags <= lag_s
    wiggles(ax, offsets, lags[shown], correlations[:, shown])
    ax.set_ylim(lag_s, 0)
    ax.set_xlim(offsets[0] - 1.5 * spec.spacing_m, offsets[-1] + 1.5 * spec.spacing_m)
    ax.set_xlabel("Distance from the first receiver [m]", fontsize=FONT_PT)
    ax.set_ylabel("Lag [s]", fontsize=FONT_PT)
    ax.set_title(
        "Virtual shot at the first receiver, each trace to its own peak", fontsize=FONT_PT + 1
    )


def wiggles(ax: Axes, x: np.ndarray, t: np.ndarray, traces: np.ndarray) -> None:
    """`traces` (receivers, times) as wiggles at `x`, each to its own peak, its positive part
    filled."""
    spacing = float(np.median(np.diff(x)))
    peaks = np.abs(traces).max(axis=1)
    for xi, trace, peak in zip(x, traces, peaks, strict=True):
        curve = xi + WIGGLE_SPACINGS * spacing * trace / (peak if peak > 0 else 1.0)
        ax.plot(curve, t, color="black", linewidth=0.5)
        ax.fill_betweenx(t, xi, curve, where=curve > xi, color="black", linewidth=0)


def virtual_shot(
    xt: np.ndarray, sampling_hz: float, band: tuple[float, float], segment_s: float
) -> np.ndarray:
    """The correlations of each receiver with the first (receivers, lags), as a passive pipeline
    makes them (the method of the passive tests): the record cut into segments of `segment_s`,
    each whitened inside `band`, correlated without wrapping and stacked; their causal and
    acausal sides added, as noise from either direction has them."""
    n = round(segment_s * sampling_hz)
    segments = xt[:, : xt.shape[1] // n * n].reshape(xt.shape[0], -1, n)
    spectra = np.fft.rfft(segments, axis=2)
    f = np.fft.rfftfreq(n, 1 / sampling_hz)
    inside = (f >= band[0]) & (f <= band[1])
    whitened = np.fft.irfft(np.where(inside, spectra / (np.abs(spectra) + 1e-300), 0.0), n, axis=2)
    padded = np.fft.rfft(whitened, n=2 * n, axis=2)
    full = np.fft.irfft((padded * np.conj(padded[:1])).sum(axis=1), 2 * n, axis=1)
    return full[:, :n] + np.concatenate((full[:, :1], full[:, :-n:-1]), axis=1)


def draw_window_image(
    ax: Axes,
    peak_ax: Axes,
    line: SyntheticLine,
    window: MASWWindow,
    name: str,
    band: tuple[float, float],
    frequencies: np.ndarray,
) -> None:
    """The mean of the phase-shift images of `window`'s shots over `band` (a passive line's: of its
    window's virtual shot), each frequency to its own peak, with the true M0 under the window over
    it, and under it the mean image's peak at each frequency."""
    spec = line.spec
    receivers = np.array(window.receiver_indices)
    x = line.receiver_x[receivers]
    m0 = line.truth.m0_under(float(x[0]), float(x[-1]), frequencies)
    images: list[np.ndarray] = []
    fs = vs = np.empty(0)
    traces = 0
    for path, acquisition in zip(window.selected_files, window.acquisitions, strict=True):
        xt = line.records[path.name][receivers]
        if spec.field is None:
            offsets = np.abs(x - acquisition.source.x)
        else:
            xt = virtual_shot(xt, spec.sampling_hz, band, SEGMENT_S)
            offsets = x - x[0]
        keep = offsets > 0  # a trace at the source (offset 0) holds no wave to shift
        traces = int(keep.sum())
        fs, vs, image = phase_shift(
            xt[keep],
            spec.sampling_hz,
            offsets[keep],
            fmin=band[0],
            fmax=band[1],
            vmin=SLOWEST_SHARE * float(np.nanmin(m0)),
            vmax=FASTEST_SHARE * float(np.nanmax(m0)),
            nv=VELOCITIES,
        )
        images.append(image)
    image = np.mean(images, axis=0)
    rows = image - image.min(axis=1, keepdims=True)
    rows /= image.max(axis=1, keepdims=True) - image.min(axis=1, keepdims=True) + 1e-12
    ax.pcolormesh(fs, vs, rows.T, cmap="gist_stern_r", shading="auto", vmin=0.0, vmax=1.0)
    ax.plot(frequencies, m0, color=M0_COLOR, linestyle="--", linewidth=1.2, label="true M0")
    ax.set_yscale("log")
    ticks = [v for v in VELOCITY_TICKS if vs[0] <= v <= vs[-1]]
    ax.set_yticks(ticks, [f"{v}" for v in ticks])
    ax.minorticks_off()
    ax.set_ylim(vs[0], vs[-1])
    ax.set_xlim(fs[0], fs[-1])
    ax.set_ylabel("Phase velocity [m/s], log scale", fontsize=FONT_PT)
    shots = "virtual shot" if spec.field is not None else f"{len(images)} shots"
    ax.set_title(f"The {name} window, x = {x[0]:g} to {x[-1]:g} m ({shots})", fontsize=FONT_PT + 1)
    ax.legend(fontsize=FONT_PT - 2, loc="upper right", framealpha=0.9)
    ax.tick_params(labelbottom=False)
    peak_ax.plot(fs, image.max(axis=1), color="black", linewidth=1.0, label="peak")
    peak_ax.axhline(
        2 / np.sqrt(max(traces, 1)), color="gray", linestyle=":", linewidth=1.2, label="noise"
    )
    peak_ax.set_ylim(0.0, 1.0)
    peak_ax.set_yticks((0.0, 0.5, 1.0))
    peak_ax.set_xlabel("Frequency [Hz]", fontsize=FONT_PT)
    peak_ax.legend(fontsize=FONT_PT - 3, loc="upper right", ncols=2, framealpha=0.9)
    peak_ax.grid(True, linestyle=":", linewidth=0.6)


if __name__ == "__main__":
    main()
