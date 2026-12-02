"""A sheet for each smoke line of the synthetic library, to look at before anything is built on it.

    uv run python scripts/synthetic_sheet.py <folder>

writes one PNG per line of `smoke()` into <folder> (made if it does not exist). A sheet holds, from
left to right:

- the line's ground: Vs and Vp with depth under its start, middle and end (under a channel, its
  middle: its lens), so that a lateral change shows, and its water table;
- the gather of the first end shot (on a line with traffic, of the first shot that hears it), each
  trace to its own peak, with every trace's true surface-wave window and the arrivals the shot
  holds drawn over it, and, under it, the same cut after the last of those arrivals, so that the
  body waves are big enough to see; a passive line has no shots, so it shows its virtual shot
  instead, the correlations of each receiver with the first (the passive tests' method: the record
  cut into segments, each whitened in the field's band, correlated and stacked, both sides added),
  with nothing drawn over it;
- that gather's phase-shift image, each frequency's row to its own peak as PAC shows it, the line's
  true M0 under its receivers dashed over it, and under it the image's peak at each frequency
  before that scaling (a coherence, 0 to 1), against the peak of noise alone, which says where the
  image holds energy.

Body waves must show as separate arrivals, the surface waves inside their window, and the true M0
on the image's slowest ridge where it holds energy.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sigpipe.algorithms.dispersion.phase_shift import phase_shift
from sigpipe.synthetic.grounds import Lateral
from sigpipe.synthetic.library import library, smoke
from sigpipe.synthetic.lines import LineSpec, SyntheticLine, make_line
from sigpipe.synthetic.modes import GRID
from sigpipe.synthetic.passive import M1_STRENGTH

FIGURE_INCHES = (16.5, 9.4)
DPI = 120
FONT_PT = 10.0
# A wiggle's peak reaches this many receiver spacings from its trace.
WIGGLE_SPACINGS = 1.0
# The gather is cut this much (and 0.05 s) after the last surface window ends; the early part of it
# this much (and 10 ms) after the last arrival.
LATE_SHARE = 1.3
EARLY_SHARE = 1.1
# The image's velocities: from this share of the slowest M0 in its band to this share of the
# fastest (so that the higher modes above M0 show), and how many (on a log axis).
SLOWEST_SHARE = 0.7
FASTEST_SHARE = 2.0
VELOCITIES = 800
VELOCITY_TICKS = (50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 5000)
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
# The ground's profiles under the start, middle and end: their colours and line widths (the first
# thickest, so that a ground the next ones repeat still shows).
GROUND_COLORS = ("tab:blue", "tab:orange", "tab:purple")
GROUND_WIDTHS = (3.4, 2.2, 1.2)
WATER_COLOR = "tab:cyan"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw a sheet for each smoke line of the synthetic library: its ground, a "
        "gather with its truth, and the gather's image with the true M0."
    )
    parser.add_argument("folder", type=Path, help="where the PNGs are written (made if missing)")
    folder: Path = parser.parse_args().folder.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    everything = library()
    specs = smoke()
    started = time.perf_counter()
    for number, spec in enumerate(specs, start=1):
        begun = time.perf_counter()
        sheet = draw_sheet(make_line(spec), everything.index(spec), number, len(specs))
        path = folder / f"{number:02d}_{spec.mode}_{spec.family.value}_{spec.lateral.value}.png"
        sheet.savefig(path, dpi=DPI)
        print(f"{path} ({time.perf_counter() - begun:.1f} s)")
    print(f"{time.perf_counter() - started:.1f} s in all")


def draw_sheet(line: SyntheticLine, library_index: int, number: int, of: int) -> Figure:
    """The sheet of `line`, the `number`th of `of` smoke lines and the `library_index`th of the
    library."""
    spec = line.spec
    fig = Figure(figsize=FIGURE_INCHES, dpi=DPI)
    columns = fig.add_gridspec(
        1, 3, width_ratios=(2, 2.7, 2.7), left=0.05, right=0.985, top=0.8, bottom=0.07, wspace=0.2
    )
    ground = columns[0].subgridspec(1, 2, wspace=0.4)
    vs_ax = fig.add_subplot(ground[0])
    vp_ax = fig.add_subplot(ground[1], sharey=vs_ax)
    peak_grid = columns[2].subgridspec(2, 1, height_ratios=(6, 1), hspace=0.08)
    image_ax = fig.add_subplot(peak_grid[0])
    peak_ax = fig.add_subplot(peak_grid[1], sharex=image_ax)

    first_x, last_x = float(line.receiver_x[0]), float(line.receiver_x[-1])
    record = gathered(line)
    if spec.field is None:  # shots: the gather of the shot drawn
        xt = line.records[record]
        offsets = np.abs(line.receiver_x - line.sources[record])
        band = (spec.wavelet.fmin, spec.wavelet.fmax)
    else:  # one record of noise: the correlations with the first receiver
        band = spec.field.band
        xt = virtual_shot(line.records[record], spec.sampling_hz, band, SEGMENT_S)
        offsets = line.receiver_x - first_x
    low, high = max(band[0], float(GRID[0])), min(band[1], float(GRID[-1]))
    frequencies = np.linspace(low, high, 200)
    m0 = line.truth.m0_under(first_x, last_x, frequencies)

    if spec.field is None:
        gather_grid = columns[1].subgridspec(2, 1, height_ratios=(5, 3), hspace=0.12)
        full_ax = fig.add_subplot(gather_grid[0])
        early_ax = fig.add_subplot(gather_grid[1], sharex=full_ax)
        draw_shot_gather(full_ax, early_ax, line, record)
    else:
        draw_virtual_shot(
            fig.add_subplot(columns[1]),
            xt,
            offsets,
            spec,
            min(SEGMENT_S, LAG_SHARE * (last_x - first_x) / float(np.nanmin(m0))),
        )
    draw_ground(vs_ax, vp_ax, line)
    draw_image(image_ax, peak_ax, xt, offsets, spec.sampling_hz, (low, high), frequencies, m0)
    for ax in fig.axes:
        ax.tick_params(labelsize=FONT_PT - 1)
    name = f"Smoke line {number} of {of} (library line {library_index})"
    headline, *details = describe(line, name)
    fig.text(0.01, 0.985, headline, fontsize=FONT_PT + 3, weight="bold", va="top")
    fig.text(0.01, 0.95, "\n".join(details), fontsize=FONT_PT, va="top", linespacing=1.55)
    return fig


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
        Lateral.GRADUAL: f"gradual change from x = {change.x0:.0f} to {change.x1:.0f} m",
        Lateral.FAULT: f"fault at x = {change.x0:.0f} m",
        Lateral.CHANNEL: f"channel from x = {change.x0:.0f} to {change.x1:.0f} m",
    }[spec.lateral]
    water = "dry" if spec.water_table_m is None else f"water table {spec.water_table_m:g} m down"
    headline = f"{name}: {spec.mode}, {spec.family.value} ground, {where}, {water}"
    geometry = (
        f"{spec.receivers} receivers every {spec.spacing_m:g} m ({line.receiver_x[-1]:g} m), "
        f"{spec.sampling_hz:g} Hz, {spec.duration_s:g} s"
    )
    if spec.field is None:
        shots = ", ".join(f"{x:g}" for x in line.sources.values())
        geometry += f"; shots at x = {shots} m (the gather: x = {line.sources[gathered(line)]:g} m)"
        content = (
            f"modes {modes(spec)}; wavelet {spec.wavelet.fmin:g} to {spec.wavelet.fmax:g} Hz; "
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
        content = (
            f"M0 and M1 ({M1_STRENGTH:g} of M0's at every source); {field.sources} noise sources "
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


def draw_ground(vs_ax: Axes, vp_ax: Axes, line: SyntheticLine) -> None:
    """Vs and Vp with depth under the line's start, middle (a channel's: its lens's) and end, and
    its water table."""
    change = line.truth.line_ground
    length = float(line.receiver_x[-1])
    middle = (change.x0 + change.x1) / 2 if change.kind is Lateral.CHANNEL else length / 2
    places = (0.0, middle, length)
    labels = [f"x = {round(x, 1):g} m" for x in places]
    if change.kind is Lateral.CHANNEL:
        labels[1] += " (channel)"
    grounds = [line.truth.vs_at(x) for x in places]
    bottom = 1.25 * max(sum(ground.thickness[:-1]) for ground in grounds)
    water = line.spec.water_table_m
    for ax, name in ((vs_ax, "vs"), (vp_ax, "vp")):
        for ground, color, width, label in zip(
            grounds, GROUND_COLORS, GROUND_WIDTHS, labels, strict=True
        ):
            depths = np.append(np.cumsum((0.0, *ground.thickness[:-1])), bottom)
            ax.stairs(
                getattr(ground, name),
                depths,
                orientation="horizontal",
                baseline=None,
                color=color,
                linewidth=width,
                label=label,
            )
        ax.set_xlim(0, 1.08 * max(max(getattr(ground, name)) for ground in grounds))
        ax.set_xlabel(f"{name.capitalize()} [m/s]", fontsize=FONT_PT)
        if water is not None:
            ax.axhline(water, color=WATER_COLOR, linestyle="--", linewidth=1.3)
    vs_ax.set_ylim(bottom, 0)
    vs_ax.set_ylabel("Depth [m]", fontsize=FONT_PT)
    vs_ax.set_title("Ground", fontsize=FONT_PT + 1)
    vs_ax.legend(fontsize=FONT_PT - 2, loc="lower left", title="under", title_fontsize=FONT_PT - 2)
    if water is not None:
        vs_ax.text(
            0.98,
            water,
            "water table",
            color=WATER_COLOR,
            fontsize=FONT_PT - 2,
            ha="right",
            va="bottom",
            transform=vs_ax.get_yaxis_transform(),
        )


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


def draw_image(
    ax: Axes,
    peak_ax: Axes,
    xt: np.ndarray,
    offsets: np.ndarray,
    sampling_hz: float,
    band: tuple[float, float],
    frequencies: np.ndarray,
    m0: np.ndarray,
) -> None:
    """The phase-shift image of the gather `xt` (traces at `offsets`) over `band`, with the true
    M0 `m0` at `frequencies` over it, and under it the image's peak at each frequency."""
    traces = offsets > 0  # a trace at the source (offset 0) holds no wave to shift
    fs, vs, image = phase_shift(
        xt[traces],
        sampling_hz,
        offsets[traces],
        fmin=band[0],
        fmax=band[1],
        vmin=SLOWEST_SHARE * float(np.nanmin(m0)),
        vmax=FASTEST_SHARE * float(np.nanmax(m0)),
        nv=VELOCITIES,
    )
    rows = image - image.min(axis=1, keepdims=True)
    rows /= image.max(axis=1, keepdims=True) - image.min(axis=1, keepdims=True) + 1e-12
    ax.pcolormesh(fs, vs, rows.T, cmap="gist_stern_r", shading="auto", vmin=0.0, vmax=1.0)
    ax.plot(
        frequencies,
        m0,
        color=M0_COLOR,
        linestyle="--",
        linewidth=1.2,
        label="true M0 under the receivers",
    )
    ax.set_yscale("log")
    ticks = [v for v in VELOCITY_TICKS if vs[0] <= v <= vs[-1]]
    ax.set_yticks(ticks, [f"{v}" for v in ticks])
    ax.minorticks_off()
    ax.set_ylim(vs[0], vs[-1])
    ax.set_xlim(fs[0], fs[-1])
    ax.set_ylabel("Phase velocity [m/s], log scale", fontsize=FONT_PT)
    ax.set_title("Image, each frequency to its own peak", fontsize=FONT_PT + 1)
    ax.legend(fontsize=FONT_PT - 2, loc="upper right", framealpha=0.9)
    ax.tick_params(labelbottom=False)
    peak_ax.plot(fs, image.max(axis=1), color="black", linewidth=1.0, label="image's peak")
    peak_ax.axhline(
        2 / np.sqrt(traces.sum()), color="gray", linestyle=":", linewidth=1.2, label="noise alone"
    )
    peak_ax.set_ylim(0.0, 1.0)
    peak_ax.set_yticks((0.0, 0.5, 1.0))
    peak_ax.set_xlabel("Frequency [Hz]", fontsize=FONT_PT)
    peak_ax.legend(fontsize=FONT_PT - 3, loc="upper right", ncols=2, framealpha=0.9)
    peak_ax.grid(True, linestyle=":", linewidth=0.6)


if __name__ == "__main__":
    main()
