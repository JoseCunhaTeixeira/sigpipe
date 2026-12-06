import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from sigpipe.dataio.plot_config import CM, DISP_DPI, HEIGHT_CM, SINGLE_COLUMN_CM
from sigpipe.objects.velocity_model import VelocityModel


def plot_velocity_models(
    velocity_models: dict[str, VelocityModel] | VelocityModel,
    *,
    show_spread: bool = False,
) -> Figure:
    """
    Plot one or more named Vs profiles (depth on the y-axis, inverted).

    velocity_models maps a label (e.g. "Best", "Median", "Ensemble") to the
    profile to draw with that label, or a single VelocityModel; with `show_spread`, each
    one's spread around it where it holds one.
    """
    if isinstance(velocity_models, VelocityModel):
        velocity_models = {"Model": velocity_models}

    fig, ax_v = plt.subplots(
        figsize=(SINGLE_COLUMN_CM * CM, HEIGHT_CM * CM),
        dpi=DISP_DPI,
    )

    max_depth = 0.0
    for label, velocity_model in velocity_models.items():
        depths = np.insert(np.asarray(velocity_model.depths, dtype=np.float32), 0, 0.0)
        max_depth = max(max_depth, float(depths[-1]))

        shear_velocities = np.append(
            velocity_model.shear_velocities, velocity_model.shear_velocities[-1]
        )

        # where="pre": each layer's own Vs spans its own depth range (depths[i]
        # to depths[i+1]); where="post" would draw the *next* layer's Vs there
        # instead, collapsing the first layer to a zero-length point at depth 0.
        (line,) = ax_v.step(shear_velocities, depths, where="pre", label=label, linewidth=1)
        color = line.get_color()

        stds = velocity_model.shear_velocity_stds
        if show_spread and stds is not None:
            stds = np.append(stds, stds[-1])
            for sign in (-1, 1):
                ax_v.step(
                    shear_velocities + sign * stds,
                    depths,
                    where="pre",
                    color=color,
                    linewidth=0.5,
                    linestyle="dotted",
                    label="_nolegend_",
                )

    ax_v.invert_yaxis()
    ax_v.set_ylim(max_depth, 0)
    ax_v.set_ylabel("Depth [m]")
    ax_v.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax_v.set_xlabel("$v_S$ [m/s]")
    fig.tight_layout()

    return fig
